"""Shared test helpers for streaming-admission fixtures.

This module intentionally exposes no production API beyond the documented
streaming-budget environment variable.  It collects the test-only seams used
by the reference workflow, format matrix and shared harness checks: slice-logged
lazy sources, a counting bounded export sink, a tiny local CPU model builder and
the environment budget override.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Any, Callable

import numpy as np

from panseg.core.streaming import (
    BUDGET_ENV_VAR,
    StreamingUnsupportedError,
    WorkingSet,
    host_memory_budget,
)
from panseg.io.adapters import (
    DestinationMetadata,
    FormatWriter,
    chunk_shape_bytes,
)
from tests.streaming.lazy_source import SliceLoggedSource, WholeArrayReadError


def low_budget_override(monkeypatch, budget_bytes: int) -> int:
    """Override the streaming host-memory budget for one test via the env var.

    Returns the integer budget value set. ``monkeypatch`` restores the
    environment after the test.
    """
    value = int(budget_bytes)
    if value < 0:
        raise ValueError("budget_bytes must be non-negative")
    monkeypatch.setenv(BUDGET_ENV_VAR, str(value))
    return value


class CountingBoundedWriterSink(FormatWriter):
    """Test-only streaming writer that records bounded aligned write groups.

    It implements the registered streaming writer contract without format
    encoding: metadata validation and fresh-destination refusal happen at
    construction, ``open`` creates a private staging file, ``write_region``
    validates chunk alignment and bounded block size while recording writes,
    ``commit`` atomically publishes the staging file, and ``abort`` removes
    unpublished staging.  Tests use it to inspect export orchestration
    publication, cleanup, alignment, bytes-in-flight bounds and injected
    failure/cancellation independent of a concrete storage format.
    """

    def __init__(
        self,
        *,
        path: Path | str,
        key: str | None = None,
        shape: tuple[int, ...] | list[int],
        dtype: np.dtype | str,
        voxel_size: Any = None,
        axis_order: str | None = None,
        t_spacing: float | None = None,
        t_spacing_unit: str = "s",
        semantic_type: str | None = None,
        image_type: str | None = None,
        label_name: str | None = None,
        format_extras: dict[str, Any] | None = None,
        task_name: str = "counting streaming writer",
        chunk_shape: tuple[int, ...] = (2, 2),
        fail_at_write: int | None = None,
        failure_exception: BaseException | None = None,
    ):
        self.path = Path(path)
        self.task_name = str(task_name)
        if self.path.exists() or self.path.is_symlink():
            raise StreamingUnsupportedError(
                task_name,
                f"streaming export requires a fresh destination; "
                f"'{self.path}' already exists",
            )
        self.key = key
        self.shape = tuple(int(size) for size in shape)
        self.dtype = np.dtype(dtype)
        if len(chunk_shape) != len(self.shape):
            raise ValueError(
                f"chunk_shape {tuple(chunk_shape)} does not match shape {self.shape}"
            )
        self.chunk_shape = tuple(
            max(1, min(int(size), int(chunk)))
            for size, chunk in zip(self.shape, chunk_shape)
        )
        self.destination = DestinationMetadata(
            path=self.path,
            key=key,
            shape=self.shape,
            dtype=self.dtype,
            voxel_size=voxel_size,
            axis_order=axis_order,
            t_spacing=t_spacing,
            t_spacing_unit=t_spacing_unit,
            semantic_type=semantic_type,
            image_type=image_type,
            label_name=label_name,
            format_extras=format_extras,
        )
        chunk_bytes = chunk_shape_bytes(self.chunk_shape, self.dtype)
        self._working_set = WorkingSet(
            unit_name="counting sink write block",
            decoded_input=chunk_bytes,
            output_buffers=chunk_bytes,
        )
        if self._working_set.total_bytes > host_memory_budget():
            raise StreamingUnsupportedError(
                task_name,
                f"counting sink write block needs "
                f"{self._working_set.total_bytes} bytes, which exceeds the "
                f"host memory budget of {host_memory_budget()} bytes",
            )
        self._chunk_bytes = chunk_bytes
        self._fail_at_write = fail_at_write
        self._failure_exception = failure_exception
        self._staging_path: Path | None = None
        self._created_dirs: list[Path] = []
        self._published = False
        self._aborted = False
        self._write_attempts = 0
        self._active_write_bytes = 0
        self.events: list[Any] = []
        self.writes: list[tuple[tuple[slice, ...], tuple[int, ...], str, int]] = []
        self.max_block_bytes = 0
        self.max_in_flight_bytes = 0
        self.target_existed_during_write: list[bool] = []
        self.staging_existed_during_write: list[bool] = []

    def working_set(self) -> WorkingSet:
        return self._working_set

    @property
    def published(self) -> bool:
        return self._published

    @property
    def aborted(self) -> bool:
        return self._aborted

    @property
    def staging_path(self) -> Path | None:
        return self._staging_path

    def open(self) -> None:
        if self._staging_path is not None or self._published:
            return
        if self.path.exists() or self.path.is_symlink():
            raise StreamingUnsupportedError(
                self.task_name,
                f"streaming export requires a fresh destination; "
                f"'{self.path}' already exists",
            )
        missing_dirs = []
        current = self.path.parent
        while not current.exists() and current != current.parent:
            missing_dirs.append(current)
            current = current.parent
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._created_dirs = missing_dirs
        while True:
            candidate = self.path.parent / (
                f".{self.path.name}.{secrets.token_hex(8)}.staging"
            )
            try:
                fd = os.open(candidate, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                continue
            os.close(fd)
            self._staging_path = candidate
            break
        self.events.append(("open", self._staging_path))

    def write_region(self, selection: tuple[slice, ...], block: np.ndarray) -> None:
        if self._staging_path is None:
            raise RuntimeError("Counting writer is not open")
        block = np.asarray(block)
        if not isinstance(selection, tuple) or len(selection) != len(self.shape):
            raise ValueError(
                f"Write selection {selection!r} does not match dataset ndim "
                f"{len(self.shape)}"
            )
        expected_shape = []
        for axis, (entry, extent, chunk) in enumerate(
            zip(selection, self.shape, self.chunk_shape)
        ):
            if not isinstance(entry, slice) or entry.step not in (None, 1):
                raise ValueError(
                    f"Write selection on axis {axis} must be a contiguous slice"
                )
            start, stop, _step = entry.indices(extent)
            if not (0 <= start < stop <= extent):
                raise ValueError(
                    f"Write selection on axis {axis} [{start}, {stop}) is "
                    f"outside dataset extent {extent}"
                )
            if start % chunk != 0:
                raise ValueError(
                    f"Write selection on axis {axis} starts at {start}, not "
                    f"aligned to chunk size {chunk}"
                )
            if stop - start > chunk:
                raise ValueError(
                    f"Write selection on axis {axis} spans {stop - start} "
                    f"elements, exceeding chunk size {chunk}"
                )
            expected_shape.append(stop - start)
        if tuple(block.shape) != tuple(expected_shape):
            raise ValueError(
                f"Write block shape {block.shape} does not match region "
                f"{selection} ({tuple(expected_shape)})"
            )
        if block.dtype != self.dtype:
            raise ValueError(
                f"Write block dtype {block.dtype} does not match writer dtype "
                f"{self.dtype}"
            )
        if block.nbytes > self._chunk_bytes:
            raise ValueError(
                f"Write block of {block.nbytes} bytes exceeds chunk bound "
                f"{self._chunk_bytes} bytes"
            )
        attempt = self._write_attempts
        self._write_attempts += 1
        self._active_write_bytes += int(block.nbytes)
        self.max_in_flight_bytes = max(
            self.max_in_flight_bytes, self._active_write_bytes
        )
        try:
            self.events.append(("write", selection))
            self.target_existed_during_write.append(self.path.exists())
            self.staging_existed_during_write.append(self._staging_path.exists())
            if self._fail_at_write is not None and attempt == self._fail_at_write:
                failure = self._failure_exception or RuntimeError(
                    "simulated counting sink write failure"
                )
                raise failure
            self.writes.append(
                (
                    selection,
                    tuple(int(v) for v in block.shape),
                    block.dtype.str,
                    int(block.nbytes),
                )
            )
            self.max_block_bytes = max(self.max_block_bytes, int(block.nbytes))
            with self._staging_path.open("r+b") as handle:
                handle.seek(0, os.SEEK_END)
                handle.write(b"\0")
            self.max_in_flight_bytes = max(self.max_in_flight_bytes, int(block.nbytes))
        finally:
            self._active_write_bytes -= int(block.nbytes)

    def commit(self) -> None:
        if self._published:
            return
        if self._staging_path is None:
            raise RuntimeError("Counting writer has not been opened")
        if self.path.exists() or self.path.is_symlink():
            self.abort()
            raise StreamingUnsupportedError(
                self.task_name,
                f"streaming export requires a fresh destination; "
                f"'{self.path}' already exists",
            )
        try:
            os.link(self._staging_path, self.path)
        except FileExistsError as error:
            self.abort()
            raise StreamingUnsupportedError(
                self.task_name,
                f"streaming export requires a fresh destination; "
                f"'{self.path}' already exists",
            ) from error
        self._published = True
        self.events.append(("commit",))
        self._unlink_staging()
        self._created_dirs = []

    def _unlink_staging(self) -> None:
        if self._staging_path is None:
            return
        try:
            self._staging_path.unlink()
        except FileNotFoundError:
            self._staging_path = None
        except OSError:
            return
        else:
            self._staging_path = None

    def abort(self) -> None:
        self._aborted = True
        self._unlink_staging()
        for directory in self._created_dirs:
            try:
                directory.rmdir()
            except OSError:
                pass
        self._created_dirs = []
        self.events.append(("abort",))


def counting_writer_factory(
    *,
    chunk_shape: tuple[int, ...],
    fail_at_write: int | None = None,
    failure_exception: BaseException | None = None,
) -> Callable[..., CountingBoundedWriterSink]:
    """Build a registered-writer factory with a fixed sink configuration."""
    sinks: list[CountingBoundedWriterSink] = []

    def factory(**kwargs: Any) -> CountingBoundedWriterSink:
        sink = CountingBoundedWriterSink(
            chunk_shape=chunk_shape,
            fail_at_write=fail_at_write,
            failure_exception=failure_exception,
            **kwargs,
        )
        sinks.append(sink)
        return sink

    factory.sinks = sinks  # type: ignore[attr-defined]
    return factory


class TinyCPUModel:
    """Paths and fixed manual patch plan of a tiny generated CPU native U-Net."""

    def __init__(
        self,
        config_path: Path,
        weights_path: Path,
        *,
        in_channels: int = 1,
        out_channels: int = 1,
        patch: tuple[int, int, int] = (2, 8, 8),
        patch_halo: tuple[int, int, int] = (1, 2, 2),
    ):
        self.config_path = Path(config_path)
        self.weights_path = Path(weights_path)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.patch = tuple(int(size) for size in patch)
        self.patch_halo = tuple(int(size) for size in patch_halo)


def build_tiny_cpu_model(
    directory: Path,
    *,
    in_channels: int = 1,
    out_channels: int = 1,
    f_maps: tuple[int, ...] = (4, 8),
    num_groups: int = 2,
    seed: int = 0,
    patch: tuple[int, int, int] = (2, 8, 8),
    patch_halo: tuple[int, int, int] = (1, 2, 2),
) -> TinyCPUModel:
    """Generate a tiny local CPU UNet3D config and state-dict fixture.

    No network access and no committed model binaries: the config and weights
    are written deterministically into ``directory`` under a fixed seed.
    """
    import torch
    import yaml

    from panseg.functionals.training.model import UNet3D

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model_config = {
        "name": "UNet3D",
        "in_channels": int(in_channels),
        "out_channels": int(out_channels),
        "final_sigmoid": True,
        "layer_order": "gcr",
        "f_maps": list(f_maps),
        "num_groups": int(num_groups),
        "num_levels": len(f_maps),
    }
    torch.manual_seed(int(seed))
    model = UNet3D(
        in_channels=in_channels,
        out_channels=out_channels,
        final_sigmoid=True,
        f_maps=list(f_maps),
        num_groups=num_groups,
        num_levels=len(f_maps),
        layer_order="gcr",
    )
    config_path = directory / "config_train.yml"
    config_path.write_text(yaml.safe_dump({"model": model_config}, sort_keys=True))
    weights_path = directory / "weights.pytorch"
    torch.save(model.state_dict(), weights_path)
    return TinyCPUModel(
        config_path,
        weights_path,
        in_channels=in_channels,
        out_channels=out_channels,
        patch=patch,
        patch_halo=patch_halo,
    )


__all__ = [
    "CountingBoundedWriterSink",
    "SliceLoggedSource",
    "TinyCPUModel",
    "WholeArrayReadError",
    "build_tiny_cpu_model",
    "counting_writer_factory",
    "low_budget_override",
]
