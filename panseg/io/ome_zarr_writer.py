"""Streaming OME-Zarr (NGFF 0.5) writer adapter.

The writer owns OME-Zarr chunk allocation, private store staging, metadata
encoding through the shared eager rules, and publication.  Shared export
orchestration in :mod:`panseg.core.image` supplies bounded, writer-chunk
aligned blocks for normalization and dtype conversion.

Publication is staged in a private sibling directory and only renamed into
place on :meth:`commit`; the destination must be fresh at construction, so
streaming mode never modifies an existing store even if its requested key is
unused.  Failures and cancellation discard the staged tree with :meth:`abort`.
"""

from __future__ import annotations

import ctypes
import errno
import os
import secrets
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import zarr

from panseg.io.adapters import (
    DEFAULT_CHUNK_TARGET_BYTES,
    DestinationMetadata,
    FormatWriter,
    chunk_shape_bytes,
    fit_chunk_shape,
    register_streaming_writer,
)
from panseg.io.ome_zarr_metadata import (
    OME_ZARR_STREAMING_VERSION,
    build_ome_zarr_image_metadata,
    build_ome_zarr_labels_metadata,
    normalize_ome_zarr_axis_order,
    ome_zarr_dimension_names,
    validate_ome_zarr_export_key,
    validate_ome_zarr_label_dtype,
)
from panseg.io.voxelsize import VoxelSize

if TYPE_CHECKING:
    from panseg.core.streaming import WorkingSet

_RENAME_NOREPLACE = 1
_AT_FDCWD = -100


def _rename_noreplace(source: Path, destination: Path) -> None:
    """Atomically rename ``source`` to ``destination`` without replacement.

    Linux ``renameat2(2)`` with ``RENAME_NOREPLACE`` fails when the
    destination exists in any form (file, directory, or symlink), closing the
    precheck/rename race of ``os.rename`` which would replace an empty
    directory or a symlink.  Platforms without this primitive fail closed
    instead of falling back to a replacing rename.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise OSError(
            errno.ENOSYS,
            "atomic no-replace rename requires renameat2(2)",
        )
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    ctypes.set_errno(0)
    result = renameat2(
        _AT_FDCWD,
        os.fsencode(source),
        _AT_FDCWD,
        os.fsencode(destination),
        _RENAME_NOREPLACE,
    )
    if result != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number), str(destination))


def _create_staging_directory(directory: Path, target_name: str) -> Path:
    """Atomically create an exclusive private staging directory."""
    while True:
        candidate = directory / f".{target_name}.{secrets.token_hex(8)}.staging"
        try:
            # mkdir is atomic and applies the process umask to the normal
            # directory mode, without changing process-wide umask state.
            os.mkdir(candidate)
        except FileExistsError:
            continue
        return candidate


def _fresh_destination_error(task_name: str, path: Path) -> Exception:
    from panseg.core.streaming import StreamingUnsupportedError

    return StreamingUnsupportedError(
        task_name,
        f"streaming export requires a fresh destination; '{path}' already exists",
    )


def _atomic_publish_unsupported_error(task_name: str, error: OSError) -> Exception:
    from panseg.core.streaming import StreamingUnsupportedError

    return StreamingUnsupportedError(
        task_name,
        "atomic no-replace publication is unsupported on this platform or "
        f"filesystem: {error}",
    )


class OmeZarrStreamingWriter(FormatWriter):
    """Streaming OME-Zarr 0.5 writer with private staged publication.

    Construction validates export metadata and the fresh destination without
    touching the filesystem.  ``open`` creates a private temporary store with
    a single-resolution ``s0`` array at the configured image or label group;
    ``write_region`` writes bounded blocks aligned to the zarr chunk grid;
    ``commit`` publishes the complete store atomically; ``abort`` removes any
    unpublished staging and is safe after a successful commit.
    """

    def __init__(
        self,
        path: Path | str,
        key: str | None,
        *,
        shape: Sequence[int],
        dtype: np.dtype | str,
        voxel_size: VoxelSize | None = None,
        axis_order: str | None = None,
        t_spacing: float | None = None,
        t_spacing_unit: str = "s",
        semantic_type: str | None = None,
        image_type: str | None = None,
        label_name: str | None = None,
        format_extras: Mapping[str, Any] | None = None,
        task_name: str = "OME-Zarr streaming writer",
        chunk_shape: Sequence[int] | None = None,
    ):
        from panseg.core.streaming import (
            StreamingUnsupportedError,
            WorkingSet,
            host_memory_budget,
        )

        self.path = Path(path)
        self.task_name = task_name
        if self.path.exists() or self.path.is_symlink():
            raise _fresh_destination_error(task_name, self.path)

        self.shape = tuple(int(size) for size in shape)
        self.dtype = np.dtype(dtype)
        if any(size <= 0 for size in self.shape):
            raise StreamingUnsupportedError(
                task_name,
                f"OME-Zarr dataset shape {self.shape} must have positive extents",
            )
        if self.dtype.kind not in "biufc":
            raise StreamingUnsupportedError(
                task_name,
                f"OME-Zarr export dtype {self.dtype} is not a numeric image dtype",
            )

        self.format_extras = dict(format_extras or {})
        self.label_name = (
            label_name
            if label_name is not None
            else self.format_extras.get("label_name")
        )
        if self.label_name is not None:
            self.label_name = str(self.label_name)
            if "label_name" not in self.format_extras:
                self.format_extras["label_name"] = self.label_name
        self.voxel_size = voxel_size
        self.axis_order = axis_order
        self.t_spacing = t_spacing
        self.t_spacing_unit = t_spacing_unit
        self.semantic_type = semantic_type
        self.image_type = image_type

        try:
            self.key = validate_ome_zarr_export_key(key)
            validate_ome_zarr_label_dtype(self.dtype, self.label_name)
            self._axes = normalize_ome_zarr_axis_order(axis_order, self.shape)
            if chunk_shape is not None and len(chunk_shape) != len(self.shape):
                raise ValueError(
                    f"chunk_shape {tuple(chunk_shape)} does not match dataset "
                    f"shape {self.shape}"
                )
        except ValueError as error:
            raise StreamingUnsupportedError(task_name, str(error)) from error

        self.destination = DestinationMetadata(
            path=self.path,
            key=self.key,
            shape=self.shape,
            dtype=self.dtype,
            voxel_size=voxel_size,
            axis_order=axis_order,
            t_spacing=t_spacing,
            t_spacing_unit=t_spacing_unit,
            semantic_type=semantic_type,
            image_type=image_type,
            label_name=self.label_name,
            format_extras=self.format_extras,
        )

        budget = host_memory_budget()
        target_bytes = max(1, min(max(budget // 2, 1), DEFAULT_CHUNK_TARGET_BYTES))
        initial_chunks = (
            tuple(max(1, (size + 1) // 2) for size in self.shape)
            if chunk_shape is None
            else tuple(max(1, int(size)) for size in chunk_shape)
        )
        self.chunk_shape = fit_chunk_shape(
            self.shape, initial_chunks, self.dtype, target_bytes
        )
        chunk_bytes = chunk_shape_bytes(self.chunk_shape, self.dtype)
        self._working_set = WorkingSet(
            unit_name="OME-Zarr write block",
            decoded_input=chunk_bytes,
            output_buffers=chunk_bytes,
        )
        if self._working_set.total_bytes > budget:
            raise StreamingUnsupportedError(
                task_name,
                f"OME-Zarr write block needs {self._working_set.total_bytes} "
                f"bytes (block shape {self.chunk_shape}), which exceeds the "
                f"host memory budget of {budget} bytes",
            )

        self._root_group: zarr.Group | None = None
        self._array: zarr.Array | None = None
        self._staging_path: Path | None = None
        self._created_dirs: list[Path] = []
        self._published = False

    def working_set(self) -> WorkingSet:
        return self._working_set

    @property
    def is_open(self) -> bool:
        return self._array is not None

    @property
    def is_published(self) -> bool:
        return self._published

    @property
    def staging_path(self) -> Path | None:
        return self._staging_path

    def open(self) -> None:
        if self._array is not None:
            return
        if self._published:
            raise RuntimeError("Streaming writer has already published its output")

        missing_dirs = []
        current = self.path.parent
        while not current.exists() and current != current.parent:
            missing_dirs.append(current)
            current = current.parent
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._created_dirs = missing_dirs
        try:
            self._staging_path = _create_staging_directory(
                self.path.parent, self.path.name
            )
            root = zarr.open_group(
                store=str(self._staging_path), mode="w", zarr_format=3
            )
            self._root_group = root
            image_group = root
            assert self.key is not None
            for part in self.key.split("/"):
                image_group = image_group.require_group(part)

            if self.label_name is not None:
                labels_group = image_group.require_group("labels")
                labels_group.attrs.update(
                    build_ome_zarr_labels_metadata(
                        [self.label_name], version=OME_ZARR_STREAMING_VERSION
                    )
                )
                target_group = labels_group.require_group(self.label_name)
            else:
                target_group = image_group

            array = target_group.create_array(
                name="s0",
                shape=self.shape,
                dtype=self.dtype,
                chunks=self.chunk_shape,
                dimension_names=ome_zarr_dimension_names(
                    self._axes, version=OME_ZARR_STREAMING_VERSION
                ),
            )
            self._array = array
            target_group.attrs.update(
                build_ome_zarr_image_metadata(
                    self._axes,
                    self.shape,
                    self.voxel_size,
                    self.t_spacing,
                    self.t_spacing_unit,
                    label_name=self.label_name,
                    version=OME_ZARR_STREAMING_VERSION,
                )
            )
        except BaseException:
            self.abort()
            raise

    def write_region(self, selection: tuple[slice, ...], block: np.ndarray) -> None:
        if self._array is None:
            raise RuntimeError("Streaming writer is not open")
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
        expected = tuple(expected_shape)
        if block.shape != expected:
            raise ValueError(
                f"Write block shape {block.shape} does not match region "
                f"{selection} ({expected})"
            )
        if block.dtype != self.dtype:
            raise ValueError(
                f"Write block dtype {block.dtype} does not match writer dtype "
                f"{self.dtype}"
            )
        self._array[selection] = block

    def commit(self) -> None:
        if self._published:
            return
        if self._root_group is None or self._staging_path is None:
            raise RuntimeError("Streaming writer has not been opened")
        if self.path.exists() or self.path.is_symlink():
            self.abort()
            raise _fresh_destination_error(self.task_name, self.path)

        staging_path = self._staging_path
        self._array = None
        self._root_group = None
        try:
            _rename_noreplace(staging_path, self.path)
        except OSError as error:
            self.abort()
            if error.errno in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR):
                raise _fresh_destination_error(self.task_name, self.path) from error
            raise _atomic_publish_unsupported_error(self.task_name, error) from error
        self._published = True
        self._staging_path = None
        self._created_dirs = []

    def abort(self) -> None:
        self._array = None
        self._root_group = None
        if self._staging_path is not None:
            try:
                shutil.rmtree(self._staging_path)
            except FileNotFoundError:
                self._staging_path = None
            except OSError:
                # Keep the path tracked so a later abort can retry cleanup.
                pass
            else:
                self._staging_path = None
        for directory in self._created_dirs:
            try:
                directory.rmdir()
            except OSError:
                pass
        self._created_dirs = []


# Intuitive shorter alias for registries/tests.
OmeZarrWriter = OmeZarrStreamingWriter

register_streaming_writer("ome.zarr", OmeZarrStreamingWriter, formats=("ome.zarr",))
