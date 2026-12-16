"""Lazy, bounded-memory stacked 2D watershed for streaming workflows.

The eager stacked path in :mod:`panseg.functionals.segmentation.segmentation`
computes all planes in parallel and keeps the full-volume output in memory.
This module keeps the existing 2D distance-transform watershed kernel and its
stacked semantics, but exposes one lazy Dask chunk per ``XY`` plane. The graph
is a chain of bounded plane computations performed in increasing ``Z`` order:

* a task-private seekable staged store is created lazily on the first plane
  request (ticket-16 task-specific staged intermediate: no generic spill layer
  exists, and only streaming stacked watershed output uses it). Each computed
  plane is written to its own file under a private temporary directory, so
  disk use grows with consumed planes and there is never an upfront
  full-volume file allocation or full-volume in-memory output/scratch;
* each plane is read from the source one at a time, processed by
  ``distance_transform_watershed``, offset by the sum of all prior planes'
  returned maximum IDs (matching eager ``stacked_watershed`` exactly, including
  mask-only offset application and per-plane ``min_size`` filtering), and
  written to the staged store before the next plane starts;
* planes are published as lazy output blocks that read only their own plane
  from the staged store. Repeated bounded requests are therefore seekable store
  reads and never recompute upstream watershed work.

The working unit is one ``XY`` plane plus the transform scratch, plus the
maximal source chunk footprint materialized when a plane read intersects a
coarse chunk (including a chunk spanning ``Z``). It is checked through the
shared admission contract before graph construction, before any source read or
staged allocation, before each plane's kernel call, and before serving an
already-staged plane copy.

The staged store is owned by a :class:`ResourceOwner` and kept alive by a
:class:`ResourceLease` attached to the lazy graph runtime (non-serialized).
The lease is released explicitly through the result image's runtime-resource
API/context, on failure/cancellation, or when the lazy graph is garbage
collected after its dependents finish.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

import dask
import dask.array as da
import numpy as np
from elf.segmentation.watershed import distance_transform_watershed

from panseg.core.image import PanSegImage, _source_dropped_chunk_spans
from panseg.core.lifetime import ResourceOwner
from panseg.core.streaming import (
    StreamingUnsupportedError,
    WorkingSet,
    check_working_set,
    execution_mode,
    is_streaming,
)
from panseg.functionals.dataprocessing.dataprocessing import (
    compute_normalization_bounds,
    normalize_01_with_bounds,
)
from panseg.functionals.segmentation.segmentation import _WS_BYTES_PER_VOXEL
from panseg.functionals.segmentation.utils import planar_pixel_pitch

TASK_NAME = "dt_watershed_task"
SUPPORTED_SPATIAL_LAYOUTS = frozenset({"YX", "ZYX"})


def _source_chunk_metadata(raw: Any, layout: str) -> tuple[int, int]:
    """Metadata-only maximal source footprint of one plane read and dtype bytes.

    Dask slicing materializes every chunk intersecting the selected plane.
    Coarse chunks along ``Z`` (and ``T`` when inspecting a full timeseries
    image at dispatch) are therefore read in full, so the footprint is the
    product of the largest ``T``/``Z`` chunk spans and the full ``XY`` plane.
    A timepoint view sliced from a timeseries drops its ``T`` axis but keeps
    the runtime-only dropped-axis chunk spans, which are multiplied in here so
    frame admission still accounts the full spanning source chunk.
    NumPy inputs are converted to lazy data with one bounded plane per chunk.
    No pixels are read.
    """
    axes = str(layout).upper()
    dtype_bytes = int(np.dtype(raw.dtype).itemsize)
    if isinstance(raw, da.Array):
        if raw.ndim != len(axes):
            raise ValueError(
                f"source shape {tuple(raw.shape)} has {raw.ndim} dimensions but "
                f"layout {layout!r} needs {len(axes)}"
            )
        span = 1
        for axis_index, axis in enumerate(axes):
            if axis in ("T", "Z"):
                axis_chunks = raw.chunks[axis_index]
                if axis_chunks:
                    span *= int(max(axis_chunks))
        for dropped_span in _source_dropped_chunk_spans(raw):
            if dropped_span > 0:
                span *= dropped_span
        plane_voxels = int(raw.shape[axes.index("Y")]) * int(raw.shape[axes.index("X")])
        return span * plane_voxels, dtype_bytes
    shape = tuple(int(extent) for extent in raw.shape)
    if len(shape) != len(axes):
        raise ValueError(
            f"source shape {shape} has {len(shape)} dimensions but layout "
            f"{layout!r} needs {len(axes)}"
        )
    plane_voxels = shape[axes.index("Y")] * shape[axes.index("X")]
    return plane_voxels, dtype_bytes


def stacked_watershed_streaming_working_set(
    plane_shape: tuple[int, int],
    input_dtype: Any,
    *,
    source_chunk: tuple[int, int] | None = None,
) -> WorkingSet:
    """Declared host working unit of one streaming stacked watershed plane.

    Only the ``XY`` plane shape, input dtype and source chunk metadata enter
    the estimate, so growing ``Z`` or the timepoint count adds planes/timepoints
    without increasing the admitted working unit when chunks are plane-aligned.
    ``source_chunk`` is ``(max_chunk_plane_voxels, source_dtype_bytes)`` from
    metadata; it accounts for whole intersecting chunks materialized by a plane
    read (for example a chunk spanning several ``Z`` planes). The estimate
    covers the decoded input plane, that maximal source chunk footprint, the
    existing conservative per-voxel watershed scratch, and one uint64 output
    plane buffer.
    """
    y_extent, x_extent = (int(plane_shape[0]), int(plane_shape[1]))
    if y_extent <= 0 or x_extent <= 0:
        raise ValueError(f"plane shape must be positive, got {plane_shape!r}")
    plane_voxels = y_extent * x_extent
    input_bytes = max(1, int(np.dtype(input_dtype).itemsize))
    if source_chunk is None:
        source_chunk_voxels, source_dtype_bytes = plane_voxels, input_bytes
    else:
        source_chunk_voxels, source_dtype_bytes = (
            int(source_chunk[0]),
            int(source_chunk[1]),
        )
        if source_chunk_voxels < 0 or source_dtype_bytes < 0:
            raise ValueError("source chunk metadata must be non-negative")
    return WorkingSet(
        unit_name="one XY stacked watershed plane",
        decoded_input=plane_voxels * input_bytes
        + source_chunk_voxels * source_dtype_bytes,
        task_scratch=plane_voxels * _WS_BYTES_PER_VOXEL,
        output_buffers=plane_voxels * int(np.dtype(np.uint64).itemsize),
    )


def check_dt_watershed_streaming(kwargs: Mapping[str, Any]) -> WorkingSet:
    """Metadata-only streaming capability check for ``dt_watershed_task``.

    Validate layout, mode flags, and pixel pitch without reading pixels, then
    return the one-plane working unit including the maximal source chunk
    footprint. A 2D input ignores both ``stacked`` and ``blockwise`` and runs
    its single plane. For 3D inputs blockwise is refused and only
    slice-by-slice stacked mode is accepted. Time series are accepted when
    their spatial projection is ``YX`` or ``ZYX``; the timepoint wrapper and
    bounded executor run each timepoint independently.
    """
    image = kwargs.get("image")
    if not isinstance(image, PanSegImage):
        raise StreamingUnsupportedError(TASK_NAME, "missing image input")
    if image.is_multichannel:
        raise StreamingUnsupportedError(
            TASK_NAME,
            f"multichannel images are not supported (layout "
            f"{image.image_layout.value!r})",
        )
    spatial_layout = image.image_layout.spatial_axes
    if spatial_layout not in SUPPORTED_SPATIAL_LAYOUTS:
        raise StreamingUnsupportedError(
            TASK_NAME,
            f"unsupported spatial image layout {spatial_layout!r}; supported "
            f"layouts are: {', '.join(sorted(SUPPORTED_SPATIAL_LAYOUTS))}",
        )
    is_2d = spatial_layout == "YX"
    if not is_2d:
        if bool(kwargs.get("blockwise", False)):
            raise StreamingUnsupportedError(
                TASK_NAME,
                "blockwise=True is not supported in streaming mode; streaming "
                "stacked watershed processes one XY plane at a time (use "
                "stacked=True, or eager mode for 3D blockwise watershed)",
            )
        if not bool(kwargs.get("stacked", False)):
            raise StreamingUnsupportedError(
                TASK_NAME,
                "streaming mode supports only stacked slice-by-slice watershed "
                "for 3D inputs; set stacked=True (whole-volume and blockwise "
                "3D watershed are not streamed)",
            )
    try:
        planar_pixel_pitch(kwargs.get("pixel_pitch"))
    except (TypeError, ValueError) as error:
        raise StreamingUnsupportedError(TASK_NAME, str(error)) from error
    source_chunk = _source_chunk_metadata(image.lazy_data, image.image_layout.value)
    return stacked_watershed_streaming_working_set(
        (int(image.shape[-2]), int(image.shape[-1])),
        image.dtype,
        source_chunk=source_chunk,
    )


class _LazyVolume:
    """Plain wrapper preventing Dask from traversing the source as an argument."""

    def __init__(self, array: da.Array):
        self.array = array


class _StagedPlaneStore:
    """Task-private per-plane staged store for one streaming timepoint.

    This is the ticket-16 task-specific staged intermediate exception: no
    generic spill layer exists; streaming stacked watershed output (including
    the composite aio watershed stage reused by streaming GASP) is staged.
    Each consumed plane is written to its own file in a private directory
    created lazily on the first write, so disk use grows exactly with produced
    planes and no full-volume file/memmap is allocated upfront.
    """

    def __init__(self, plane_shape: tuple[int, int], n_planes: int):
        self._plane_shape = (int(plane_shape[0]), int(plane_shape[1]))
        self._n_planes = int(n_planes)
        self._directory: Path | None = None
        self._written = 0
        self._closed = False

    @property
    def directory(self) -> Path | None:
        return self._directory

    @property
    def written_planes(self) -> int:
        return self._written

    def _ensure_directory(self) -> Path:
        if self._closed:
            raise RuntimeError("staged stacked watershed store is closed")
        if self._directory is None:
            self._directory = Path(
                tempfile.mkdtemp(prefix=".panseg-stacked-watershed-")
            )
        return self._directory

    def _plane_path(self, index: int) -> Path:
        if self._directory is None:
            raise RuntimeError("staged stacked watershed store has no data")
        return self._directory / f"plane-{index:08d}.bin"

    def write_plane(self, index: int, labels: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError("staged stacked watershed store is closed")
        if index != self._written or index >= self._n_planes:
            raise RuntimeError(
                f"staged plane {index} out of order (expected {self._written})"
            )
        array = np.ascontiguousarray(labels, dtype=np.uint64)
        if array.shape != self._plane_shape:
            raise ValueError(
                f"staged plane shape {array.shape} does not match {self._plane_shape}"
            )
        directory = self._ensure_directory()
        target = self._plane_path(index)
        temporary = directory / f".plane-{index:08d}.tmp"
        try:
            with open(temporary, "wb") as handle:
                handle.write(array.tobytes())
            os.replace(temporary, target)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
        self._written = index + 1

    def read_plane(self, index: int) -> np.ndarray:
        if self._closed:
            raise RuntimeError("staged stacked watershed store is closed")
        if index < 0 or index >= self._written:
            raise RuntimeError(
                f"staged plane {index} is not available (staged up to {self._written})"
            )
        values = np.fromfile(self._plane_path(index), dtype=np.uint64)
        expected = self._plane_shape[0] * self._plane_shape[1]
        if values.size != expected:
            raise RuntimeError(
                f"staged plane {index} has {values.size} values, expected {expected}"
            )
        return values.reshape(self._plane_shape)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        directory = self._directory
        self._directory = None
        self._written = 0
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)


def _close_store_holder(holder: list[_StagedPlaneStore | None]) -> None:
    store = holder[0]
    holder[0] = None
    if store is not None:
        store.close()


class _StackedWatershedState:
    """Sequential plane producer and seekable staged store for one timepoint.

    A plain class (not a dataclass) keeps Dask collection traversal from
    descending into the wrapped lazy source. Plane requests share a lock and
    advance the run up to the requested plane in increasing Z order, so each
    plane is computed and written once; subsequent requests read the staged
    store. Lifetime is owned through a ``ResourceOwner``/``ResourceLease``
    attached to the lazy graph runtime: explicit ``release()``/context and the
    lease GC fallback both close the store, and failures/cancellation close it
    immediately.
    """

    def __init__(
        self,
        source: da.Array,
        *,
        plane_shape: tuple[int, int],
        n_planes: int,
        layout: str,
        kernel_kwargs: dict[str, Any],
        is_nuclei_image: bool,
        normalize_01: bool,
        working_set: WorkingSet,
        streaming_enabled: bool,
        task_name: str,
    ):
        self._source = _LazyVolume(source)
        self._plane_shape = plane_shape
        self._n_planes = int(n_planes)
        self._is_2d = layout == "YX"
        self._kernel_kwargs = kernel_kwargs
        self._is_nuclei_image = bool(is_nuclei_image)
        self._normalize_01 = bool(normalize_01)
        self._working_set = working_set
        self._streaming_enabled = bool(streaming_enabled)
        self._task_name = task_name
        self._lock = threading.RLock()
        self._ready_planes = 0
        self._offset = 0
        self._nuclei_bounds: tuple[Any, Any] | None = None
        self._failed: BaseException | None = None
        store_holder: list[_StagedPlaneStore | None] = [None]
        self._store_holder = store_holder
        owner = ResourceOwner(lambda holder=store_holder: _close_store_holder(holder))
        self._lease = owner.retain()
        # The graph runtime lease is the only claim; explicit release or GC of
        # the lazy graph closes the staged store.
        owner.release()

    def __dask_tokenize__(self):
        return ("panseg-stacked-watershed-state", id(self))

    def _refuse_serialization(self):
        raise TypeError(
            "streaming stacked watershed state owns runtime-only staged "
            "resources (staged-store lease and lock) and cannot be pickled or "
            "deep-copied; release runtime resources and rebuild the result"
        )

    def __getstate__(self):
        self._refuse_serialization()

    def __reduce__(self):
        self._refuse_serialization()

    def __reduce_ex__(self, protocol):
        self._refuse_serialization()

    @property
    def _store(self) -> _StagedPlaneStore | None:
        return self._store_holder[0]

    def release(self) -> None:
        """Explicitly release the staged store (idempotent, thread-safe)."""
        with self._lock:
            self._lease.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def _check_budget(self, context: str) -> None:
        if self._streaming_enabled:
            with execution_mode(True):
                check_working_set(self._task_name, self._working_set, context=context)

    def _read_source_plane(self, plane_index: int) -> np.ndarray:
        array = self._source.array
        if self._is_2d:
            selection = array
        else:
            selection = array[plane_index]
        return np.asarray(selection.compute(scheduler="single-threaded"))

    def _compute_nuclei_bounds(self) -> tuple[Any, Any]:
        if self._nuclei_bounds is None:
            # First pass over the source: one bounded chunk reduction before
            # any plane is read for processing, cached for every plane.
            self._nuclei_bounds = compute_normalization_bounds(
                self._source.array, scheduler="single-threaded"
            )
        return self._nuclei_bounds

    def _compute_plane(self, plane_index: int) -> np.ndarray:
        if self._is_nuclei_image:
            raw_plane = self._read_source_plane(plane_index)
            if self._normalize_01:
                if self._nuclei_bounds is None:
                    raise RuntimeError(
                        "nuclei normalization bounds must be computed before "
                        "reading planes"
                    )
                min_value, max_value = self._nuclei_bounds
                normalized = normalize_01_with_bounds(raw_plane, min_value, max_value)
                boundary_plane = 1.0 - normalized
            else:
                boundary_plane = 1.0 - raw_plane
            mask = boundary_plane < self._kernel_kwargs["threshold"]
            plane_input = boundary_plane.astype("float32", copy=False)
        else:
            plane_input = self._read_source_plane(plane_index).astype(
                "float32", copy=False
            )
            mask = None

        labels, max_id = distance_transform_watershed(
            plane_input,
            mask=mask,
            **self._kernel_kwargs,
        )
        offset = np.uint64(self._offset)
        if mask is None:
            labels = labels + offset
        else:
            labels[mask] += offset
        self._offset += int(max_id)
        return labels

    def _ensure_locked(self, plane_index: int) -> None:
        if self._failed is not None:
            raise self._failed
        if self._lease.is_released:
            raise RuntimeError("staged stacked watershed state has been released")
        if plane_index < self._ready_planes:
            return
        if plane_index >= self._n_planes:
            raise IndexError(
                f"plane index {plane_index} is out of range for "
                f"{self._n_planes} plane(s)"
            )
        try:
            self._check_budget("before stacked watershed staged allocation and reads")
            if self._is_nuclei_image and self._normalize_01:
                # Bounds are computed once before plane 0 is read, so plane 0
                # is not read before the bounds pass and never read twice for
                # the reduction.
                self._compute_nuclei_bounds()
            store = self._store
            if store is None:
                store = _StagedPlaneStore(self._plane_shape, self._n_planes)
                self._store_holder[0] = store
            for index in range(self._ready_planes, plane_index + 1):
                self._check_budget(
                    f"before reading and computing stacked watershed plane {index}"
                )
                labels = self._compute_plane(index)
                store.write_plane(index, labels)
                self._ready_planes = index + 1
        except BaseException as error:
            self._failed = error
            self._lease.release()
            raise

    def read_plane(self, plane_index: int) -> np.ndarray:
        with self._lock:
            if self._failed is not None:
                raise self._failed
            if self._lease.is_released:
                raise RuntimeError("staged stacked watershed state has been released")
            if not 0 <= plane_index < self._n_planes:
                raise IndexError(
                    f"plane index {plane_index} is out of range for "
                    f"{self._n_planes} plane(s)"
                )
            # Always recheck admission before serving a staged copy, even when
            # the plane is already ready.
            self._check_budget(
                f"before serving staged stacked watershed plane {plane_index}"
            )
            self._ensure_locked(plane_index)
            store = self._store
            if store is None:
                raise RuntimeError("staged stacked watershed store is unavailable")
            return np.array(store.read_plane(plane_index), dtype=np.uint64, copy=True)


def _read_staged_plane_task(state: _StackedWatershedState, plane_index: int):
    return state.read_plane(plane_index)


def stacked_watershed_streaming(
    raw: Any,
    *,
    layout: str,
    threshold: float = 0.5,
    sigma_seeds: float = 1.0,
    sigma_weights: float = 2.0,
    min_size: int = 100,
    alpha: float = 1.0,
    pixel_pitch: tuple[int, ...] | None = None,
    apply_nonmax_suppression: bool = False,
    is_nuclei_image: bool = False,
    normalize_01: bool = True,
    task_name: str = TASK_NAME,
    streaming_enabled: bool | None = None,
) -> da.Array:
    """Return a lazy ``YX`` or ``ZYX`` stacked watershed Dask array.

    ``raw`` is the lazy source for one spatial frame (one timepoint when
    called through the timepoint wrapper). The output has one chunk per XY
    plane, matching eager stacked watershed labels byte-for-byte, and is
    materialized plane-by-plane in increasing Z into a private staged store on
    first consumption. The returned lazy array carries a non-serialized
    runtime resource handle whose explicit release/context (also exposed by
    the derived image) or GC cleans the staged intermediate.
    """
    layout = str(layout).upper()
    if layout not in SUPPORTED_SPATIAL_LAYOUTS:
        raise StreamingUnsupportedError(
            task_name,
            f"unsupported spatial image layout {layout!r}; supported layouts "
            f"are: {', '.join(sorted(SUPPORTED_SPATIAL_LAYOUTS))}",
        )
    if int(raw.ndim) != len(layout):
        raise StreamingUnsupportedError(
            task_name,
            f"input shape {tuple(raw.shape)} has {raw.ndim} dimensions but "
            f"layout {layout!r} needs {len(layout)}",
        )
    plane_shape = (int(raw.shape[-2]), int(raw.shape[-1]))
    try:
        planar_pitch = planar_pixel_pitch(pixel_pitch)
    except (TypeError, ValueError) as error:
        raise StreamingUnsupportedError(task_name, str(error)) from error
    source_chunk = _source_chunk_metadata(raw, layout)
    working_set = stacked_watershed_streaming_working_set(
        plane_shape, raw.dtype, source_chunk=source_chunk
    )
    if streaming_enabled is None:
        streaming_enabled = is_streaming()
    if streaming_enabled:
        with execution_mode(True):
            check_working_set(
                task_name,
                working_set,
                context="before streaming stacked watershed graph construction",
            )

    if isinstance(raw, da.Array):
        lazy_raw = raw
    else:
        array = np.asarray(raw)
        chunks = plane_shape if layout == "YX" else (1, plane_shape[0], plane_shape[1])
        lazy_raw = da.from_array(array, chunks=chunks)

    n_planes = 1 if layout == "YX" else int(lazy_raw.shape[0])
    kernel_kwargs = {
        "threshold": threshold,
        "sigma_seeds": sigma_seeds,
        "sigma_weights": sigma_weights,
        "min_size": min_size,
        "alpha": alpha,
        "pixel_pitch": planar_pitch,
        "apply_nonmax_suppression": apply_nonmax_suppression,
    }
    state = _StackedWatershedState(
        lazy_raw,
        plane_shape=plane_shape,
        n_planes=n_planes,
        layout=layout,
        kernel_kwargs=kernel_kwargs,
        is_nuclei_image=is_nuclei_image,
        normalize_01=normalize_01,
        working_set=working_set,
        streaming_enabled=streaming_enabled,
        task_name=task_name,
    )
    if layout == "YX":
        delayed_plane = dask.delayed(_read_staged_plane_task, pure=False)(state, 0)
        result = da.from_delayed(delayed_plane, shape=plane_shape, dtype=np.uint64)
    else:
        planes = [
            da.from_delayed(
                dask.delayed(_read_staged_plane_task, pure=False)(state, index),
                shape=plane_shape,
                dtype=np.uint64,
            )
            for index in range(n_planes)
        ]
        result = da.stack(planes, axis=0)
    result._panseg_runtime_resources = [state]
    return result


__all__ = [
    "SUPPORTED_SPATIAL_LAYOUTS",
    "TASK_NAME",
    "check_dt_watershed_streaming",
    "stacked_watershed_streaming",
    "stacked_watershed_streaming_working_set",
]
