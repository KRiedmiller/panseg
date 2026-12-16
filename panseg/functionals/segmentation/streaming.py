"""Lazy, bounded-memory stacked 2D watershed for streaming workflows.

The eager stacked path in :mod:`panseg.functionals.segmentation.segmentation`
computes all planes in parallel and keeps the full-volume output in memory.
This module keeps the existing 2D distance-transform watershed kernel and its
stacked semantics, but exposes one lazy Dask chunk per ``XY`` plane. The graph
is a chain of bounded plane computations performed in increasing ``Z`` order:

* a task-private seekable staged store (a disk-backed memmap, never a
  full-volume in-memory array) is created lazily on the first plane request;
* each plane is read from the source one at a time, processed by
  ``distance_transform_watershed``, offset by the sum of all prior planes'
  returned maximum IDs (matching eager ``stacked_watershed`` exactly, including
  mask-only offset application and per-plane ``min_size`` filtering), and
  written to the staged store before the next plane starts;
* planes are published as lazy output blocks that read only their own plane
  from the staged store. Repeated bounded requests are therefore seekable store
  reads and never recompute upstream watershed work.

The working unit is one ``XY`` plane plus the transform scratch and is checked
through the shared admission contract before graph construction, before any
source read or staged allocation, and again before each plane's kernel call.
"""

from __future__ import annotations

import os
import tempfile
import threading
import weakref
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import dask
import dask.array as da
import numpy as np
from elf.segmentation.watershed import distance_transform_watershed

from panseg.core.image import PanSegImage
from panseg.core.streaming import (
    StreamingUnsupportedError,
    WorkingSet,
    check_working_set,
    execution_mode,
    is_streaming,
)
from panseg.functionals.segmentation.segmentation import _WS_BYTES_PER_VOXEL
from panseg.functionals.segmentation.utils import planar_pixel_pitch

TASK_NAME = "dt_watershed_task"
SUPPORTED_SPATIAL_LAYOUTS = frozenset({"YX", "ZYX"})


def stacked_watershed_streaming_working_set(
    plane_shape: tuple[int, int],
    input_dtype: Any,
) -> WorkingSet:
    """Declared host working unit of one streaming stacked watershed plane.

    Only the ``XY`` plane shape and input dtype enter the estimate, so growing
    ``Z`` or the timepoint count adds planes/timepoints without increasing the
    admitted working unit. The estimate covers decoded input for one plane, the
    existing conservative per-voxel watershed scratch, and one uint64 output
    plane buffer.
    """
    y_extent, x_extent = (int(plane_shape[0]), int(plane_shape[1]))
    if y_extent <= 0 or x_extent <= 0:
        raise ValueError(f"plane shape must be positive, got {plane_shape!r}")
    plane_voxels = y_extent * x_extent
    input_bytes = max(1, int(np.dtype(input_dtype).itemsize))
    return WorkingSet(
        unit_name="one XY stacked watershed plane",
        decoded_input=plane_voxels * input_bytes,
        task_scratch=plane_voxels * _WS_BYTES_PER_VOXEL,
        output_buffers=plane_voxels * int(np.dtype(np.uint64).itemsize),
    )


def check_dt_watershed_streaming(kwargs: Mapping[str, Any]) -> WorkingSet:
    """Metadata-only streaming capability check for ``dt_watershed_task``.

    Validate layout, mode flags, and pixel pitch without reading pixels, then
    return the one-plane working unit. A 2D input ignores both ``stacked`` and
    ``blockwise`` and runs its single plane. For 3D inputs blockwise is refused
    and only slice-by-slice stacked mode is accepted. Time series are accepted
    when their spatial projection is ``YX`` or ``ZYX``; the timepoint wrapper and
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
    return stacked_watershed_streaming_working_set(
        (int(image.shape[-2]), int(image.shape[-1])),
        image.dtype,
    )


class _LazyVolume:
    """Plain wrapper preventing Dask from traversing the source as an argument."""

    def __init__(self, array: da.Array):
        self.array = array


def _cleanup_temp_holder(holder: list[Any]) -> None:
    """Close and unlink a staged store without referencing the owning state."""
    path, store = holder
    holder[0] = None
    holder[1] = None
    if store is not None:
        mmap = getattr(store, "_mmap", None)
        if mmap is not None:
            try:
                mmap.close()
            except Exception:
                pass
    if path is not None:
        try:
            os.unlink(path)
        except OSError:
            pass


class _StackedWatershedState:
    """Sequential plane producer and seekable staged store for one timepoint.

    A plain class (not a dataclass) keeps Dask collection traversal from
    descending into the wrapped lazy source. Plane requests share a lock and
    advance the run up to the requested plane in increasing Z order, so each
    plane is computed and written once; subsequent requests read the staged
    store. The staged store is removed when the state is released, or
    immediately on a failure before any plane is published.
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
        self._lock = threading.Lock()
        self._ready_planes = 0
        self._offset = 0
        self._nuclei_bounds: tuple[Any, Any] | None = None
        self._failed: BaseException | None = None
        self._holder: list[Any] = [None, None]
        self._finalizer = weakref.finalize(self, _cleanup_temp_holder, self._holder)

    def __dask_tokenize__(self):
        return ("panseg-stacked-watershed-state", id(self))

    def _check_budget(self, context: str) -> None:
        if self._streaming_enabled:
            with execution_mode(True):
                check_working_set(self._task_name, self._working_set, context=context)

    def _create_store(self) -> None:
        self._check_budget("before stacked watershed staged allocation and reads")
        descriptor, path = tempfile.mkstemp(
            prefix=".panseg-stacked-watershed-", suffix=".memmap"
        )
        os.close(descriptor)
        self._holder[0] = path
        store = np.memmap(
            Path(path),
            dtype=np.uint64,
            mode="w+",
            shape=(self._n_planes, *self._plane_shape),
        )
        self._holder[1] = store

    def _read_source_plane(self, plane_index: int) -> np.ndarray:
        array = self._source.array
        if self._is_2d:
            selection = array
        else:
            selection = array[plane_index]
        return np.asarray(selection.compute(scheduler="single-threaded"))

    def _compute_nuclei_bounds(self) -> tuple[Any, Any]:
        if self._nuclei_bounds is None:
            array = self._source.array
            computed = dask.compute(
                array.min(), array.max(), scheduler="single-threaded"
            )
            self._nuclei_bounds = (computed[0], computed[1])
        return self._nuclei_bounds

    def _compute_plane(self, plane_index: int) -> np.ndarray:
        if self._is_nuclei_image:
            raw_plane = self._read_source_plane(plane_index)
            if self._normalize_01:
                min_value, max_value = self._compute_nuclei_bounds()
                denominator = np.asarray(
                    max_value - min_value + 1e-12, dtype=np.float32
                )
                normalized = (raw_plane - min_value) / denominator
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
        if plane_index < self._ready_planes:
            return
        if plane_index >= self._n_planes:
            raise IndexError(
                f"plane index {plane_index} is out of range for "
                f"{self._n_planes} plane(s)"
            )
        try:
            if self._holder[1] is None:
                self._create_store()
            store = self._holder[1]
            if store is None:
                raise RuntimeError("staged stacked watershed store is unavailable")
            for index in range(self._ready_planes, plane_index + 1):
                self._check_budget(
                    f"before reading and computing stacked watershed plane {index}"
                )
                labels = self._compute_plane(index)
                store[index] = labels
                store.flush()
                self._ready_planes = index + 1
        except BaseException as error:
            self._failed = error
            _cleanup_temp_holder(self._holder)
            raise

    def read_plane(self, plane_index: int) -> np.ndarray:
        with self._lock:
            self._ensure_locked(plane_index)
            store = self._holder[1]
            if store is None:
                raise RuntimeError("staged stacked watershed store is unavailable")
            return np.array(store[plane_index], dtype=np.uint64, copy=True)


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
    first consumption.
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
    working_set = stacked_watershed_streaming_working_set(plane_shape, raw.dtype)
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
        return da.from_delayed(delayed_plane, shape=plane_shape, dtype=np.uint64)
    planes = [
        da.from_delayed(
            dask.delayed(_read_staged_plane_task, pure=False)(state, index),
            shape=plane_shape,
            dtype=np.uint64,
        )
        for index in range(n_planes)
    ]
    return da.stack(planes, axis=0)


__all__ = [
    "SUPPORTED_SPATIAL_LAYOUTS",
    "TASK_NAME",
    "check_dt_watershed_streaming",
    "stacked_watershed_streaming",
    "stacked_watershed_streaming_working_set",
]
