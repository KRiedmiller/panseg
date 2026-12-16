"""Streaming composite all-in-one watershed plus GASP segmentation.

The composite task reuses the bounded streaming stacked-watershed path and the
streaming GASP path.  For each timepoint the streaming watershed plane stream is
served from its task-private seekable per-plane temporary store; streaming GASP
reads its superpixel RAG and projection from that store, and the store is
deleted after the timepoint solve succeeds or fails.  No separate graph solver
or full-volume materialization is introduced.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from typing import Any

import numpy as np

from panseg.core.streaming import (
    StreamingUnsupportedError,
    WorkingSet,
    is_streaming,
)
from panseg.functionals.segmentation.gasp_streaming import (
    _source_block_decode_bytes,
    _validate_materialized_source,
    _validate_plane_chunk_alignment,
    gasp_graph_working_set,
    streaming_gasp,
)
from panseg.functionals.segmentation.streaming import (
    _source_chunk_metadata,
    stacked_watershed_streaming,
    stacked_watershed_streaming_working_set,
)
from panseg.functionals.segmentation.utils import planar_pixel_pitch

TASK_NAME = "aio_watershed_task"
SUPPORTED_SPATIAL_LAYOUTS = frozenset({"YX", "ZYX"})


class _CompositeSuperpixelState:
    """Runtime-only cleanup owner for the composite watershed superpixel store.

    The streaming watershed lazy result owns a task-private incremental
    per-plane staged store created only when its first plane is computed.  The
    composite keeps that upstream runtime resource alive for the streaming GASP
    solve and releases it explicitly after the solve on both success and
    failure, deleting the task-private superpixel store.
    """

    def __init__(self, watershed_result: Any, *, task_name: str):
        self._task_name = str(task_name)
        self._lock = threading.RLock()
        self._result = watershed_result
        self._resources = list(
            getattr(watershed_result, "_panseg_runtime_resources", ())
        )
        self._released = False

    def __dask_tokenize__(self):
        return ("panseg-aio-superpixel-state", id(self))

    def _refuse_serialization(self):
        raise TypeError(
            "streaming aio superpixel state owns runtime-only temporary "
            "staging and cannot be pickled or deep-copied"
        )

    def __getstate__(self):
        self._refuse_serialization()

    def __reduce__(self):
        self._refuse_serialization()

    def __reduce_ex__(self, protocol):
        self._refuse_serialization()

    @property
    def is_released(self) -> bool:
        with self._lock:
            return self._released

    def release(self) -> None:
        """Delete the task-private superpixel store (idempotent, thread-safe)."""
        with self._lock:
            if self._released:
                return
            self._released = True
            resources = list(self._resources)
            self._resources = []
            self._result = None
        for resource in resources:
            release = getattr(resource, "release", None)
            if callable(release):
                try:
                    release()
                except Exception:
                    pass


def streaming_aio_watershed_gasp(
    boundary_array: Any,
    *,
    layout: str,
    image_dtype: Any,
    normalize_01: bool,
    is_nuclei_image: bool,
    threshold: float = 0.5,
    sigma_seeds: float = 1.0,
    sigma_weights: float = 2.0,
    min_size: int = 100,
    alpha: float = 1.0,
    pixel_pitch: tuple[int, ...] | None = None,
    apply_nonmax_suppression: bool = False,
    beta: float = 0.6,
    post_minsize: int | None = None,
    task_name: str = TASK_NAME,
    streaming_enabled: bool | None = None,
    timepoint_context: Any = None,
    watershed_fn: Any = None,
    gasp_fn: Any = None,
) -> Any:
    """Stream a composite stacked-watershed plus GASP segmentation.

    Returns a lazy per-plane Dask array matching the eager
    ``aio_watershed_task(mode="gasp")`` result metadata.  The watershed stage
    reuses :func:`stacked_watershed_streaming`, its plane stream stays in the
    task-private seekable temporary store owned by the streaming watershed
    path, and the GASP stage reuses :func:`streaming_gasp` on that staged
    superpixel array with the original boundary map.  The private store is
    released after the timepoint solve on success and failure.
    """
    if streaming_enabled is None:
        streaming_enabled = is_streaming()
    layout = str(layout).upper()
    if layout not in SUPPORTED_SPATIAL_LAYOUTS:
        raise StreamingUnsupportedError(
            task_name,
            f"unsupported spatial image layout {layout!r}; supported layouts "
            f"are: {', '.join(sorted(SUPPORTED_SPATIAL_LAYOUTS))}",
        )
    if hasattr(boundary_array, "shape"):
        out_shape = tuple(int(size) for size in boundary_array.shape)
    else:  # pragma: no cover - defensive for malformed inputs
        raise StreamingUnsupportedError(task_name, "missing input image data")
    if len(out_shape) != len(layout):
        raise StreamingUnsupportedError(
            task_name,
            f"input shape {out_shape} has {len(out_shape)} dimensions but "
            f"layout {layout!r} needs {len(layout)}",
        )
    if not (0.0 <= float(beta) <= 1.0):
        raise StreamingUnsupportedError(
            task_name,
            f"beta must be in [0, 1], got {beta!r}",
        )
    if post_minsize is None:
        post_minsize = int(min_size)
    if not isinstance(post_minsize, (int, np.integer)) or isinstance(
        post_minsize, bool
    ):
        raise StreamingUnsupportedError(
            task_name,
            f"post_minsize must be an integer, got {post_minsize!r}",
        )
    if int(post_minsize) < 0:
        raise StreamingUnsupportedError(
            task_name,
            f"post_minsize must be non-negative, got {post_minsize!r}",
        )
    if not isinstance(min_size, (int, np.integer)) or isinstance(min_size, bool):
        raise StreamingUnsupportedError(
            task_name,
            f"min_size must be an integer, got {min_size!r}",
        )
    if int(min_size) < 0:
        raise StreamingUnsupportedError(
            task_name,
            f"min_size must be non-negative, got {min_size!r}",
        )
    try:
        planar_pixel_pitch(pixel_pitch)
    except (TypeError, ValueError) as error:
        raise StreamingUnsupportedError(task_name, str(error)) from error
    post_minsize = int(post_minsize)
    watershed_fn = watershed_fn or stacked_watershed_streaming
    watershed_result = watershed_fn(
        boundary_array,
        layout=layout,
        threshold=threshold,
        sigma_seeds=sigma_seeds,
        sigma_weights=sigma_weights,
        min_size=int(min_size),
        alpha=alpha,
        pixel_pitch=pixel_pitch,
        apply_nonmax_suppression=apply_nonmax_suppression,
        is_nuclei_image=bool(is_nuclei_image),
        normalize_01=bool(normalize_01),
        task_name=task_name,
        streaming_enabled=streaming_enabled,
    )
    out_ndim = len(out_shape)
    plane_shape = (int(out_shape[-2]), int(out_shape[-1]))
    # Describe the staged superpixel stream's physical per-plane granularity so
    # GASP's node budget accounts the store plane and admission checks remain
    # conservative.
    watershed_result._panseg_seekable_source = "panseg-aio-superpixel-store"
    watershed_result._panseg_source_block_shape = (
        plane_shape if out_ndim == 2 else (1, plane_shape[0], plane_shape[1])
    )
    state = _CompositeSuperpixelState(watershed_result, task_name=task_name)
    try:
        return (gasp_fn or streaming_gasp)(
            boundary_array,
            watershed_result,
            beta=beta,
            post_minsize=post_minsize,
            task_name=task_name,
            streaming_enabled=streaming_enabled,
            timepoint_context=timepoint_context,
            cleanup_state=state,
        )
    except BaseException:
        state.release()
        raise


def check_aio_watershed_streaming(kwargs: Mapping[str, Any]) -> WorkingSet:
    """Metadata-only streaming capability check for ``aio_watershed_task``.

    Validates the mode, layout, stacked watershed flags, pixel pitch, beta,
    materialized/plane-aligned boundary source and minimum graph bounds
    without reading pixels.  Returns the larger of the watershed plane working
    unit and the GASP graph lower-bound working unit (stages run sequentially,
    so admitting the larger unit admits both stage refusals).
    """
    task_name = TASK_NAME
    image = kwargs.get("image")
    mode = kwargs.get("mode", "gasp")
    beta = kwargs.get("beta", 0.6)
    min_size = kwargs.get("min_size", 100)
    if mode != "gasp":
        raise StreamingUnsupportedError(
            task_name,
            f"streaming aio watershed supports only mode='gasp' for the "
            f"bounded composite path, got {mode!r}; other agglomeration modes "
            "have no bounded streaming implementation and are never fallen "
            "back to eager",
        )
    if image is None:
        raise StreamingUnsupportedError(
            task_name, "aio watershed requires an input image"
        )
    if getattr(image, "is_multichannel", False):
        raise StreamingUnsupportedError(
            task_name,
            "multichannel images are not supported for aio watershed",
        )
    layout = getattr(image, "image_layout", None)
    layout_value = (
        str(getattr(layout, "value", layout)).upper() if layout is not None else None
    )
    spatial = getattr(layout, "spatial_axes", None)
    if spatial is None:
        spatial = (
            layout_value.replace("T", "").replace("C", "")
            if layout_value is not None
            else None
        )
    if spatial not in SUPPORTED_SPATIAL_LAYOUTS:
        raise StreamingUnsupportedError(
            task_name,
            f"streaming aio watershed supports only YX and ZYX spatial "
            f"layouts, got {spatial!r}",
        )
    is_2d = spatial == "YX"
    if not is_2d:
        if bool(kwargs.get("blockwise", False)):
            raise StreamingUnsupportedError(
                task_name,
                "blockwise=True is not supported in streaming mode; streaming "
                "aio watershed processes one XY plane at a time (use "
                "stacked=True, or eager mode for 3D blockwise watershed)",
            )
        if not bool(kwargs.get("stacked", False)):
            raise StreamingUnsupportedError(
                task_name,
                "streaming mode supports only stacked slice-by-slice watershed "
                "for 3D aio input; set stacked=True (whole-volume and blockwise "
                "3D watershed are not streamed)",
            )
    try:
        planar_pixel_pitch(kwargs.get("pixel_pitch"))
    except (TypeError, ValueError) as error:
        raise StreamingUnsupportedError(task_name, str(error)) from error
    if not isinstance(min_size, (int, np.integer)) or isinstance(min_size, bool):
        raise StreamingUnsupportedError(
            task_name, f"min_size must be an integer, got {min_size!r}"
        )
    if int(min_size) < 0:
        raise StreamingUnsupportedError(
            task_name, f"min_size must be non-negative, got {min_size!r}"
        )
    if not (0.0 <= float(beta) <= 1.0):
        raise StreamingUnsupportedError(
            task_name, f"beta must be in [0, 1], got {beta!r}"
        )
    source_array = getattr(image, "lazy_data", image)
    _validate_materialized_source(source_array, "boundary probability map", task_name)
    _validate_plane_chunk_alignment(
        source_array,
        "boundary probability map",
        task_name,
        layout=layout_value,
    )
    plane_shape = (int(image.shape[-2]), int(image.shape[-1]))
    plane_voxels = int(plane_shape[0]) * int(plane_shape[1])
    try:
        source_chunk = _source_chunk_metadata(source_array, str(layout_value))
    except ValueError as error:
        raise StreamingUnsupportedError(task_name, str(error)) from error
    watershed_ws = stacked_watershed_streaming_working_set(
        plane_shape,
        image.dtype,
        source_chunk=source_chunk,
    )
    decoded_source_bytes = _source_block_decode_bytes(source_array)
    store_plane_bytes = plane_voxels * int(np.dtype(np.uint64).itemsize)
    lower_bound = gasp_graph_working_set(
        1,
        0,
        collect_bboxes=int(min_size) > 0,
        plane_shape=plane_shape,
    )
    gasp_ws = WorkingSet(
        unit_name=(
            "streaming aio GASP superpixel graph lower bound (one superpixel "
            f"node, one {plane_shape[0]}x{plane_shape[1]} plane scratch, the "
            "task-private superpixel plane and decoded boundary storage blocks)"
        ),
        decoded_input=decoded_source_bytes + store_plane_bytes,
        task_scratch=lower_bound.total_bytes,
    )
    chosen = (
        gasp_ws if gasp_ws.total_bytes >= watershed_ws.total_bytes else watershed_ws
    )
    return WorkingSet(
        unit_name=(
            "streaming aio watershed plus GASP composite working unit "
            f"(worst sequential stage: {chosen.unit_name})"
        ),
        decoded_input=chosen.decoded_input,
        halos=chosen.halos,
        rechunking=chosen.rechunking,
        task_scratch=chosen.task_scratch,
        output_buffers=chosen.output_buffers,
        browsing_cache=chosen.browsing_cache,
        displayed_data=chosen.displayed_data,
    )


__all__ = [
    "TASK_NAME",
    "check_aio_watershed_streaming",
    "streaming_aio_watershed_gasp",
]
