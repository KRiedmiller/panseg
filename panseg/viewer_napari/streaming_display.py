"""Guarded napari display for lazy streaming images.

This module is PanSeg's private adapter for the pinned napari 0.10 slicing
implementation.  Stock napari ``Image`` and ``Labels`` layers are constructed
hidden with explicit contrast limits (so construction computes no pixels), a
per-layer guard is installed on the slice-request seam, and only then is the
layer added to the viewer and shown.  The guard wraps the callable slice request
created by ``ScalarFieldSlicingState._make_slice_request_internal``, the single
seam used by both napari's synchronous ``_set_view_slice`` path and its
asynchronous ``_make_slice_request`` path.  Viewer event callbacks are not used
as the guard.

Every request is admitted metadata-only before its slice request runs.  The
admission working set covers the relevant storage decode unit, the Dask graph
chunks needed for the requested view, the materialized pre-projection slice and
projected display buffer, and a reserved share of napari's existing byte-bounded
Dask cache.  A denied request returns napari's empty slice response with
the refusal reason attached to the layer help/guard state, so no pixels are
read and the layer can navigate back to an admitted view.

PanSeg's Open and Export paths use this guarded publishing path in streaming
mode.  Native napari loading, saving, menus, plugins and direct
``viewer.add_image``/``add_labels`` calls remain outside the streaming display
contract and are intentionally not intercepted or disabled.
"""

from __future__ import annotations

import copy
import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import dask.array as da
import numpy as np
from napari.layers import Labels

from panseg.core.image import PanSegImage
from panseg.core.runtime_resources import RuntimeResources
from panseg.core.streaming import (
    StreamingUnsupportedError,
    WorkingSet,
    check_working_set,
    host_memory_budget,
    max_chunk_bytes,
    streaming_mode,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from napari.components import Dims
    from napari.layers import Layer

DISPLAY_TASK_NAME = "napari_streaming_display"
logger = logging.getLogger(__name__)

# Streaming Labels are displayed read-only: lazily backed label edits cannot be
# persisted to their store, so napari's supported ``editable=False`` flag is
# enforced and the editing entry points are rejected before any pixel is read.
READ_ONLY_LABELS_REASON = (
    "Streaming Labels are read-only: edits cannot be persisted to the lazy "
    "backing store. Use an eager Labels layer to edit or proofread."
)

# Napari's Dask browser cache is reused, never duplicated.  Cap it to at most a
# quarter of the current execution budget so the rest remains available for
# decoded input and displayed arrays that overlap with cached blocks.
_CACHE_BUDGET_FRACTION = 0.25


class ReadOnlyStreamingLayerError(RuntimeError):
    """Raised when an edit is attempted on a read-only streaming Labels layer."""


class _ReadOnlyLabelsArray(da.Array):
    """Dask array view that rejects in-place label item assignment."""

    def __setitem__(self, key, value):
        raise ReadOnlyStreamingLayerError(READ_ONLY_LABELS_REASON)


def _make_readonly_labels_data(data: Any) -> Any:
    """Wrap lazy Labels data so raw ``layer.data[...] = ...`` cannot edit it."""
    if not isinstance(data, da.Array) or isinstance(data, _ReadOnlyLabelsArray):
        return data
    readonly = _ReadOnlyLabelsArray(
        data.dask,
        data.name,
        data.chunks,
        data.dtype,
        meta=data._meta,
        shape=data.shape,
    )
    for name, value in getattr(data, "__dict__", {}).items():
        if name.startswith("_panseg_"):
            setattr(readonly, name, value)
    return readonly


class _ReadOnlyStreamingLabels(Labels):
    """Napari ``Labels`` subclass that rejects data replacement.

    Napari's stock ``Labels.data`` property and ``ScalarFieldBase`` data setter
    replace ``layer._data`` wholesale and call ``_reset_editable``, which would
    drop both the read-only array wrapper and napari's read-only flag.  A
    subclass keeps stock ``Labels`` behavior (selection, export, tasks,
    isinstance checks) while intercepting whole-array replacement on the
    layer itself, including direct ``layer._data = ...`` assignment.

    The class is defined at module scope so its qualified name is importable
    (for example by layer dispatch/clone consumers) and reports ``"labels"``
    as its layer type instead of the private subclass name.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__["_panseg_streaming_readonly"] = True
        self.editable = False

    @property
    def _type_string(self) -> str:
        return "labels"

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, value) -> None:
        if self.__dict__.get("_panseg_streaming_readonly", False):
            raise ReadOnlyStreamingLayerError(READ_ONLY_LABELS_REASON)
        Labels.data.fset(self, value)

    def _ensure_int_labels(self, data):
        ensured = Labels._ensure_int_labels(self, data)
        if isinstance(ensured, da.Array):
            return _make_readonly_labels_data(ensured)
        if isinstance(ensured, list):
            return [_make_readonly_labels_data(level) for level in ensured]
        return ensured

    def __setattr__(self, name, value) -> None:
        if name in ("_data", "_data_raw") and self.__dict__.get(
            "_panseg_streaming_readonly", False
        ):
            raise ReadOnlyStreamingLayerError(READ_ONLY_LABELS_REASON)
        super().__setattr__(name, value)

    def __copy__(self):
        data, meta, _layer_type = self.as_layer_data_tuple()
        copy_meta = dict(meta)
        # Construct hidden: Labels initialization refreshes the layer, and a
        # visible Dask-backed copy would eagerly request/read pixels.  The
        # original layer reports its visibility through ``meta``; the copy is
        # a detached read-only clone and stays hidden until explicitly shown.
        copy_meta["visible"] = False
        clone = type(self)(copy.copy(data), **copy_meta)
        clone.__dict__["_panseg_streaming_readonly"] = True
        clone.editable = False
        return clone


def _readonly_labels_class() -> type:
    """Return the napari ``Labels`` subclass that rejects data replacement."""
    return _ReadOnlyStreamingLabels


@dataclass(frozen=True)
class ViewEstimate:
    """Metadata-only description of one napari slice request."""

    slices: tuple[slice | int, ...]
    pre_projection_shape: tuple[int, ...]
    projected_shape: tuple[int, ...]
    kind: str
    working_set: WorkingSet


@dataclass(frozen=True)
class ViewDecision:
    """Admission outcome recorded on a guarded layer for presentation/tests."""

    admitted: bool
    reason: str | None
    estimate: ViewEstimate | None
    ndisplay: int


@dataclass(frozen=True)
class GuardedLayer:
    """A stock hidden layer with its display guard installed, not yet shown."""

    layer: Layer
    guard: _StreamingDisplayGuard


def _cache_bytes_for_budget() -> int:
    """Keep napari's existing Dask cache within its share of the host budget.

    Uses napari's global ``resize_dask_cache``/``_DASK_CACHE``; no PanSeg cache
    is created.  The cache is only ever shrunk here, so an already smaller
    user-configured cache stays smaller.
    """
    from napari.utils import resize_dask_cache
    from napari.utils._dask_utils import _DASK_CACHE

    budget = host_memory_budget()
    target = max(0, int(budget * _CACHE_BUDGET_FRACTION))
    current = int(_DASK_CACHE.cache.available_bytes)
    # ``1`` is napari's sentinel for an as-yet unregistered cache.
    if current == 1 or current > target:
        resize_dask_cache(nbytes=target)
    return int(_DASK_CACHE.cache.available_bytes)


def _layout_letters(layout: Any) -> str:
    value = getattr(layout, "value", layout)
    return str(value).strip().upper()


def _normalize_slice_entry(entry: slice | int, extent: int) -> tuple[slice | int, int]:
    if isinstance(entry, slice):
        start, stop, step = entry.indices(extent)
        length = len(range(start, stop, step))
        return slice(start, stop, step), max(0, length)
    if isinstance(entry, (int, np.integer)):
        value = int(entry)
        if value < 0:
            value += extent
        if not 0 <= value < extent:
            return slice(0, 0), 0
        return value, 1
    raise TypeError(f"unsupported slice entry {entry!r}")


def _intersecting_chunk_bytes(
    data: Any,
    slices: Sequence[slice | int],
    shape: tuple[int, ...],
    itemsize: int,
) -> int:
    """Sum full Dask chunk bytes for every chunk intersecting the request.

    The Cartesian product over axes factorizes, so the total is the product of
    the selected full chunk extents per axis times the item size.  This is
    metadata-only: it inspects chunk metadata and never reads pixels.
    """
    chunks = getattr(data, "chunks", None)
    if not isinstance(chunks, tuple) or not all(
        isinstance(axis, tuple) for axis in chunks
    ):
        return 0
    selected_extents: list[int] = []
    for axis_chunks, entry, extent in zip(chunks, slices, shape, strict=False):
        normalized, length = _normalize_slice_entry(entry, extent)
        if length == 0:
            return 0
        if isinstance(normalized, slice):
            start, stop = normalized.start, normalized.stop
        else:
            start, stop = normalized, normalized + 1
        if start >= stop:
            return 0
        offset = 0
        selected_axis = 0
        for chunk_length in axis_chunks:
            try:
                chunk_size = int(chunk_length)
            except (TypeError, ValueError):
                raise ValueError(
                    "chunk metadata contains unknown or non-integer chunk sizes"
                ) from None
            chunk_start = offset
            chunk_stop = offset + chunk_size
            if chunk_size > 0 and chunk_start < stop and chunk_stop > start:
                selected_axis += chunk_size
            offset = chunk_stop
        if selected_axis == 0:
            return 0
        selected_extents.append(selected_axis)
    if not selected_extents:
        return 0
    return int(np.prod(selected_extents, dtype=np.int64)) * int(itemsize)


def _projection_itemsize(dtype: np.dtype, projection_mode: Any) -> int:
    mode = str(getattr(projection_mode, "value", projection_mode)).lower()
    if mode in ("sum", "mean") and dtype.kind in "biu":
        return max(int(dtype.itemsize), np.dtype(np.int64).itemsize)
    if mode == "none":
        return int(dtype.itemsize)
    return max(int(dtype.itemsize), np.dtype(np.float32).itemsize)


class _GuardedSliceRequest:
    """Callable adapter around the pinned napari scalar-field slice request.

    The wrapper owns its own shared lease from the moment the request is
    created until the request finishes, is cancelled, or is garbage collected.
    A request queued by napari's async slicer therefore keeps the layer's
    runtime resources alive even if the layer is retired or replaced before
    the request starts.
    """

    def __init__(
        self,
        request: Any,
        guard: _StreamingDisplayGuard,
    ):
        self._request = request
        self._guard = guard
        self.id = getattr(request, "id", -1)
        self._resource_lock = threading.Lock()
        self._resources: RuntimeResources | None = guard.retain_request_resources()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._request, name)

    @property
    def request(self) -> Any:
        return self._request

    def release_resources(self) -> None:
        """Drop this request's shared lease on the guard's runtime resources."""
        with self._resource_lock:
            resources = self._resources
            self._resources = None
        if resources is not None:
            resources.release()

    def cancel(self) -> None:
        """Cancel this request and release its runtime resource lease."""
        self.release_resources()

    def __call__(self):
        try:
            return self._guard.handle_request(self._request)
        finally:
            self.release_resources()

    def __del__(self) -> None:
        try:
            self.release_resources()
        except Exception:  # noqa: BLE001
            return


class _StreamingDisplayGuard:
    """Per-layer admission guard installed on the napari slice-request seam."""

    def __init__(
        self,
        *,
        layer: Layer,
        layout_letters: str,
        runtime_resources: RuntimeResources,
        storage_decode_bytes: int,
        is_label: bool,
    ):
        self.layer = layer
        self.layout_letters = layout_letters
        self.runtime_resources = runtime_resources
        self.storage_decode_bytes = int(storage_decode_bytes or 0)
        self.is_label = bool(is_label)
        self.readonly_reason: str | None = None
        self._original_reset_editable: Any = None
        self._original_on_editable_changed: Any = None
        self._syncing_readonly_help = False
        self.blocked_reason: str | None = None
        self.last_decision: ViewDecision | None = None
        self.decisions: list[ViewDecision] = []
        self._help_before_block: str | None = None
        self._help_blocked = False
        self._installed_seam: Any = None
        self._original_make_slice_request_internal: Any = None
        self._original_update_slice_response: Any = None
        self._original_reset_contrast_limits: Any = None
        self._original_reset_contrast_limits_range: Any = None
        self._original_calc_data_range: Any = None
        self._contrast_init_pending = False
        self._initial_contrast_limits: tuple[float, float] | None = None
        self._last_admitted_raw: np.ndarray | None = None
        self._pending_updates: dict[int, ViewDecision] = {}
        self._installed = False
        self._admitted_count = 0
        self._denied_count = 0
        self._request_lock = threading.RLock()
        self._active_requests = 0
        self._retired = False
        self._resources_released = False

    @property
    def installed(self) -> bool:
        with self._request_lock:
            return self._installed

    @property
    def admitted_count(self) -> int:
        with self._request_lock:
            return self._admitted_count

    @property
    def denied_count(self) -> int:
        with self._request_lock:
            return self._denied_count

    def install(self) -> None:
        """Install the guard on the layer's slice-request and update seams."""
        with self._request_lock:
            if self._installed:
                return
        state = getattr(self.layer, "_slicing_state", None)
        original = getattr(state, "_make_slice_request_internal", None)
        if state is None or not callable(original):
            raise RuntimeError(
                "napari 0.10 scalar-field slice-request seam "
                "'_slicing_state._make_slice_request_internal' is unavailable; "
                "streaming display requires the pinned napari version"
            )
        self._installed_seam = state
        self._original_make_slice_request_internal = original

        def _make_guarded_request(*args, **kwargs):
            request = original(*args, **kwargs)
            return _GuardedSliceRequest(request, self)

        _make_guarded_request._panseg_display_guard = self  # type: ignore[attr-defined]
        state._make_slice_request_internal = _make_guarded_request

        # The response-update seam runs on the main thread for both sync
        # slicing and napari's async slicer (its ready event is marshalled to
        # the Qt main thread before _update_slice_response is called).  Apply
        # layer presentation and contrast-state transitions here instead of
        # mutating layer/UI state from the slicing worker thread.
        original_update = state._update_slice_response
        self._original_update_slice_response = original_update

        def _guarded_update_slice_response(response):
            self._apply_slice_response(response, original_update)

        state._update_slice_response = _guarded_update_slice_response

        if not self.is_label:
            original_reset = self.layer.reset_contrast_limits
            original_reset_range = self.layer.reset_contrast_limits_range
            original_calc = self.layer._calc_data_range
            self._original_reset_contrast_limits = original_reset
            self._original_reset_contrast_limits_range = original_reset_range
            self._original_calc_data_range = original_calc
            self.layer.reset_contrast_limits = self._guarded_reset_contrast_limits
            self.layer.reset_contrast_limits_range = (
                self._guarded_reset_contrast_limits_range
            )
            self.layer._calc_data_range = self._guarded_calc_data_range
        else:
            self._install_readonly_label_guards()

        self.layer._panseg_streaming_display = self
        self.layer._panseg_runtime_resources = self.runtime_resources
        self.layer._panseg_storage_decode_bytes = self.storage_decode_bytes
        self.layer._panseg_streaming_layout = self.layout_letters

        # Mirror napari's safe hidden-Dask contrast initialization: never read
        # the image in the constructor, initialize from the first admitted
        # displayed slice instead.
        if not self.is_label:
            dtype = np.dtype(getattr(self.layer.data, "dtype", np.float32))
            self._contrast_init_pending = dtype != np.dtype(np.uint8)
            self.layer._should_calc_clims = self._contrast_init_pending
            try:
                limits = tuple(float(value) for value in self.layer.contrast_limits)
                if len(limits) == 2:
                    self._initial_contrast_limits = (limits[0], limits[1])
            except Exception:  # noqa: BLE001
                self._initial_contrast_limits = None
        with self._request_lock:
            self._installed = True

    def _install_readonly_label_guards(self) -> None:
        """Publish a streaming Labels layer read-only and block edits locally.

        ``layer.editable = False`` is napari's supported read-only mechanism.
        Napari's ``data`` setter calls ``_reset_editable`` (which would turn
        the layer editable again), and the Labels editing entry points do not
        themselves consult ``editable``.  The local guard therefore keeps the
        layer non-editable across data/slice updates and rejects paint/fill/
        history edits before they can read pixels from the lazy source.
        """
        from napari.layers.labels._labels_constants import Mode

        layer = self.layer
        self._original_reset_editable = layer._reset_editable
        self._original_on_editable_changed = layer._on_editable_changed

        def _readonly_on_editable_changed():
            # Force the supported read-only flag even if code assigned
            # ``layer.editable = True`` or napari reset editability.
            layer._editable = False
            self._original_on_editable_changed()
            try:
                layer.mode = Mode.PAN_ZOOM
            except Exception:  # noqa: BLE001
                logger.debug("Could not reset read-only label mode", exc_info=True)

        def _readonly_reset_editable():
            # ScalarFieldBase.data.fset always calls _reset_editable after a
            # data assignment; keep streaming Labels read-only, including a
            # denied-view placeholder or replacement data.
            layer._editable = False
            layer.editable = False

        layer._on_editable_changed = _readonly_on_editable_changed
        layer._reset_editable = _readonly_reset_editable

        def _reject_edit(method_name: str):
            def _guarded_edit(*_args, **_kwargs):
                return self.reject_readonly_edit(f"the {method_name} operation")

            return _guarded_edit

        for method_name in (
            "_apply_mask_to_data",
            "_paint_region_with_mask",
            "data_setitem",
            "fill",
            "paint",
            "paint_polygon",
            "redo",
            "undo",
        ):
            if hasattr(layer, method_name):
                setattr(layer, method_name, _reject_edit(method_name))

        layer.editable = False
        layer._editable = False
        try:
            layer.mode = Mode.PAN_ZOOM
        except Exception:  # noqa: BLE001
            logger.debug("Could not set read-only label mode", exc_info=True)
        self.layer._panseg_streaming_readonly = True
        # Napari updates a layer's help text from the active UI mode; keep the
        # read-only notice authoritative for streaming Labels.
        try:
            self.layer.events.help.connect(self._on_help_changed)
        except Exception:  # noqa: BLE001
            logger.debug("Could not connect read-only help guard", exc_info=True)
        self.note_readonly_attempt()

    def _effective_readonly_help(self) -> str:
        with self._request_lock:
            blocked = self.blocked_reason
            readonly = self.readonly_reason or READ_ONLY_LABELS_REASON
        if blocked:
            return f"Streaming display blocked: {blocked} | {readonly}"
        return readonly

    @staticmethod
    def _is_main_thread() -> bool:
        return threading.current_thread() is threading.main_thread()

    def _sync_readonly_help(self) -> None:
        if not self.is_label or self._syncing_readonly_help:
            return
        # Layer/UI presentation belongs to the main thread: the response-update
        # seam applies it for both sync and async slicing.  A worker-thread
        # caller must never assign ``layer.help`` off the main thread.
        if not self._is_main_thread():
            return
        target = self._effective_readonly_help()
        try:
            if self.layer.help != target:
                self._syncing_readonly_help = True
                try:
                    self.layer.help = target
                finally:
                    self._syncing_readonly_help = False
        except Exception:  # noqa: BLE001
            logger.debug("Could not set read-only layer help", exc_info=True)

    def _on_help_changed(self, *_args) -> None:
        if self.is_label and not self._syncing_readonly_help:
            self._sync_readonly_help()

    def note_readonly_attempt(self, action: str | None = None) -> str:
        """Record and present why a streaming Labels edit/proofread is refused."""
        if action:
            reason = (
                f"Streaming Labels are read-only: {action} is disabled because "
                "edits cannot be persisted to the lazy backing store. Use an "
                "eager Labels layer to edit or proofread."
            )
        else:
            reason = READ_ONLY_LABELS_REASON
        with self._request_lock:
            self.readonly_reason = reason
        if self._is_main_thread():
            self._sync_readonly_help()
            try:
                self.layer.status = reason
            except Exception:  # noqa: BLE001
                logger.debug("Could not set read-only layer status", exc_info=True)
        return reason

    def reject_readonly_edit(self, action: str = "edit") -> None:
        """Reject a read-only streaming Labels edit with a clear reason."""
        reason = self.note_readonly_attempt(action)
        raise ReadOnlyStreamingLayerError(reason)

    def enforce_readonly(self) -> None:
        """Keep a streaming Labels layer non-editable without reading pixels."""
        if not self.is_label:
            return
        if getattr(self.layer, "editable", True):
            try:
                self.layer.editable = False
            except Exception:  # noqa: BLE001
                logger.debug("Could not enforce read-only labels", exc_info=True)
        if getattr(self.layer, "_editable", False):
            try:
                self.layer._editable = False
            except Exception:  # noqa: BLE001
                logger.debug("Could not enforce read-only labels flag", exc_info=True)
        self._sync_readonly_help()

    def _validate_axes(self, request: Any) -> None:
        letters = self.layout_letters
        displayed = [int(axis) for axis in request.slice_input.displayed]
        ndisplay = int(request.slice_input.ndisplay)
        if not letters:
            return
        if len(letters) != len(getattr(self.layer.data, "shape", ())):
            raise StreamingUnsupportedError(
                DISPLAY_TASK_NAME,
                f"layer layout {letters!r} does not match data shape "
                f"{tuple(getattr(self.layer.data, 'shape', ()))}",
            )
        for axis_index in displayed:
            if not 0 <= axis_index < len(letters):
                continue
            axis = letters[axis_index]
            if axis == "T":
                detail = (
                    "is not treated as a spatial 3D volume"
                    if ndisplay >= 3
                    else "must be displayed through time navigation"
                )
                raise StreamingUnsupportedError(
                    DISPLAY_TASK_NAME,
                    f"time axis T remains a slider axis and {detail} "
                    f"(layout {letters})",
                )
            if axis == "C":
                raise StreamingUnsupportedError(
                    DISPLAY_TASK_NAME,
                    f"channel axis C is not a spatial display dimension "
                    f"(layout {letters})",
                )

    def _request_slices(
        self, request: Any, shape: tuple[int, ...]
    ) -> tuple[list[Any], tuple[slice | int, ...]]:
        projection = str(
            getattr(request.projection_mode, "value", request.projection_mode)
        ).lower()
        if projection == "none":
            raw_slices = request._point_to_slices(request.data_slice.point)
        else:
            raw_slices = request._data_slice_to_slices(
                request.data_slice, request.slice_input.displayed
            )
        normalized_entries: list[Any] = []
        lengths: list[int] = []
        for entry, extent in zip(raw_slices, shape, strict=False):
            normalized, length = _normalize_slice_entry(entry, extent)
            normalized_entries.append(normalized)
            lengths.append(length)
        # Any missing trailing axes are full slices.
        for extent in shape[len(normalized_entries) :]:
            normalized_entries.append(slice(0, extent, 1))
            lengths.append(int(extent))
        return lengths, tuple(normalized_entries)

    def estimate_request(self, request: Any) -> ViewEstimate:
        """Metadata-only requested-view estimate and working-set calculation."""
        self._validate_axes(request)
        data = self.layer.data
        shape = tuple(int(size) for size in getattr(data, "shape", ()))
        if len(shape) == 0:
            raise StreamingUnsupportedError(
                DISPLAY_TASK_NAME, "cannot display a scalar streaming array"
            )
        dtype = np.dtype(getattr(data, "dtype", np.float32))
        itemsize = int(dtype.itemsize)
        lengths, slices = self._request_slices(request, shape)

        # Multichannel images keep C as a non-projected slider axis.  A slab
        # or projection that would combine channels through napari's default
        # mean/max projection is refused metadata-only before any read.
        if "C" in self.layout_letters:
            channel_axis = self.layout_letters.index("C")
            projection = str(
                getattr(request.projection_mode, "value", request.projection_mode)
            ).lower()
            if projection != "none" and lengths[channel_axis] > 1:
                raise StreamingUnsupportedError(
                    DISPLAY_TASK_NAME,
                    f"channel axis C must stay a single non-projected slider "
                    f"slice; projecting across C is not supported (layout "
                    f"{self.layout_letters})",
                )

        displayed = [int(axis) for axis in request.slice_input.displayed]
        ndisplay = int(request.slice_input.ndisplay)
        pre_shape = tuple(int(length) for length in lengths)
        projected_shape = tuple(
            pre_shape[axis] if axis in displayed else 1
            for axis in range(len(pre_shape))
        )

        non_displayed = [
            axis for axis in range(len(pre_shape)) if axis not in displayed
        ]
        if any(pre_shape[axis] > 1 for axis in non_displayed):
            kind = "slab"
        elif ndisplay >= 3 and len(displayed) >= 3:
            kind = "volume"
        else:
            kind = "plane"

        raw_bytes = int(np.prod(pre_shape, dtype=np.int64)) * itemsize
        displayed_voxels = (
            int(
                np.prod(
                    [pre_shape[axis] for axis in displayed if axis < len(pre_shape)],
                    dtype=np.int64,
                )
            )
            if displayed
            else 1
        )
        projection_itemsize = _projection_itemsize(dtype, request.projection_mode)
        projected_bytes = displayed_voxels * projection_itemsize
        # raw_bytes is the materialized pre-projection slice; projected_bytes
        # covers the projected/display view produced from it (for labels this
        # is the colormap-cast view array).
        displayed_data = raw_bytes + projected_bytes

        try:
            current_chunk_bytes = int(max_chunk_bytes(data))
        except (TypeError, ValueError) as error:
            raise StreamingUnsupportedError(
                DISPLAY_TASK_NAME,
                f"cannot estimate storage decode working set: {error}",
            ) from error
        decoded_input = max(current_chunk_bytes, self.storage_decode_bytes)
        try:
            graph_dependency_bytes = _intersecting_chunk_bytes(
                data, slices, shape, itemsize
            )
        except (TypeError, ValueError) as error:
            raise StreamingUnsupportedError(
                DISPLAY_TASK_NAME,
                f"cannot estimate graph dependency working set: {error}",
            ) from error
        cache_bytes = _cache_bytes_for_budget()
        working_set = WorkingSet(
            unit_name=f"{kind} view",
            decoded_input=decoded_input,
            rechunking=graph_dependency_bytes,
            displayed_data=int(displayed_data),
            browsing_cache=cache_bytes,
        )
        return ViewEstimate(
            slices=slices,
            pre_projection_shape=pre_shape,
            projected_shape=projected_shape,
            kind=kind,
            working_set=working_set,
        )

    def _context_for(self, estimate: ViewEstimate) -> str:
        shape = "x".join(str(size) for size in estimate.pre_projection_shape)
        return f"{estimate.kind} view {shape} of layer '{self.layer.name}'"

    def _enforce_admission(self, working_set: WorkingSet, context: str) -> None:
        # The guarded layer carries the streaming guarantee even when the
        # caller's context (for example a Qt callback on the main thread) is
        # not inside an explicit streaming context.
        with streaming_mode(True):
            check_working_set(
                DISPLAY_TASK_NAME,
                working_set,
                context=context,
            )

    def retain_request_resources(self) -> RuntimeResources:
        """Return a shared lease collection for one slice request's lifetime."""
        with self._request_lock:
            if self._resources_released:
                return RuntimeResources()
            return self.runtime_resources.copy()

    def admit_request(self, request: Any) -> ViewDecision:
        request_id = getattr(request, "id", None)
        try:
            estimate = self.estimate_request(request)
            self._enforce_admission(
                estimate.working_set,
                self._context_for(estimate),
            )
        except StreamingUnsupportedError as error:
            reason = error.reason or str(error)
            decision = ViewDecision(
                admitted=False,
                reason=reason,
                estimate=None,
                ndisplay=int(request.slice_input.ndisplay),
            )
            self._record_denied(decision, request_id)
            return decision
        decision = ViewDecision(
            admitted=True,
            reason=None,
            estimate=estimate,
            ndisplay=int(request.slice_input.ndisplay),
        )
        self._record_admitted(decision, request_id)
        return decision

    def _record_denied(
        self, decision: ViewDecision, request_id: int | None = None
    ) -> None:
        with self._request_lock:
            self._denied_count += 1
            self.blocked_reason = decision.reason
            self.last_decision = decision
            self.decisions.append(decision)
            if request_id is not None:
                self._pending_updates[request_id] = decision
        # Presentation (combined blocked/read-only help) is applied on the
        # main-thread response-update seam, never from request admission.

    def _record_admitted(
        self, decision: ViewDecision, request_id: int | None = None
    ) -> None:
        with self._request_lock:
            self._admitted_count += 1
            if self.blocked_reason is not None:
                self.blocked_reason = None
            self.last_decision = decision
            self.decisions.append(decision)
            if request_id is not None:
                self._pending_updates[request_id] = decision
        # Presentation is applied on the main-thread response-update seam.

    def _blank_response(self, request: Any) -> Any:
        from napari.layers._scalar_field._slice import _ScalarFieldSliceResponse

        return _ScalarFieldSliceResponse.make_empty(
            slice_input=request.slice_input,
            rgb=bool(getattr(request, "rgb", False)),
            request_id=getattr(request, "id", None),
            dtype=request.dtype,
        )

    @staticmethod
    def _response_is_valid(response: Any) -> bool:
        if response is None or bool(getattr(response, "empty", False)):
            return False
        image = getattr(response, "image", None)
        raw = getattr(image, "raw", None)
        if raw is None:
            return False
        try:
            shape = tuple(int(size) for size in np.shape(raw))
        except Exception:  # noqa: BLE001
            return False
        return bool(shape) and all(size > 0 for size in shape)

    def _current_slice_is_blank(self) -> bool:
        with self._request_lock:
            blocked = self.blocked_reason is not None
        if blocked:
            return True
        response = getattr(self.layer, "_slice", None)
        return bool(getattr(response, "empty", False))

    def _last_admitted_contrast_range(self) -> tuple[float, float] | None:
        with self._request_lock:
            raw = self._last_admitted_raw
        if raw is None:
            return None
        from napari.layers.utils.layer_utils import calc_data_range

        try:
            limits = calc_data_range(
                raw,
                rgb=bool(getattr(self.layer, "rgb", False)),
                dtype=self.layer.dtype,
            )
        except Exception:  # noqa: BLE001
            return None
        return (float(limits[0]), float(limits[1]))

    def _guarded_reset_contrast_limits(self, mode: str | None = None):
        resolved_mode = mode or getattr(self.layer, "_auto_contrast_source", "slice")
        if resolved_mode == "data" or self._current_slice_is_blank():
            limits = self._last_admitted_contrast_range()
            if limits is None:
                # No valid admitted slice yet: never compute from the blank
                # placeholder or materialize the whole lazy image.
                return
            self.layer.contrast_limits = limits
            return
        return self._original_reset_contrast_limits(mode)

    def _guarded_reset_contrast_limits_range(self, mode: str | None = None):
        from napari.utils._dtype import normalize_dtype

        dtype = np.dtype(getattr(self.layer, "dtype", np.float32))
        if np.issubdtype(normalize_dtype(dtype), np.integer):
            return self._original_reset_contrast_limits_range(mode)
        resolved_mode = mode or getattr(self.layer, "_auto_contrast_source", "slice")
        if resolved_mode == "data" or self._current_slice_is_blank():
            limits = self._last_admitted_contrast_range()
            if limits is None:
                return
            self.layer.contrast_limits_range = limits
            return
        return self._original_reset_contrast_limits_range(mode)

    def _guarded_calc_data_range(self, mode: str = "data"):
        if mode == "data" or self._current_slice_is_blank():
            limits = self._last_admitted_contrast_range()
            if limits is not None:
                return limits
            try:
                return tuple(float(value) for value in self.layer.contrast_limits)
            except Exception:  # noqa: BLE001
                return (0.0, 0.0)
        return self._original_calc_data_range(mode)

    def _call_update_slice_response(
        self, response: Any, original_update: Any, *, suppress_auto_contrast: bool
    ) -> None:
        try:
            if suppress_auto_contrast and not self.is_label:
                previous = getattr(self.layer, "_auto_contrast", False)
                self.layer._auto_contrast = False
                try:
                    original_update(response)
                finally:
                    self.layer._auto_contrast = previous
                return
            original_update(response)
        finally:
            # A blocked blank view or an admitted response must never flip a
            # streaming Labels layer back to writable.
            if self.is_label:
                self.enforce_readonly()

    def _apply_slice_response(self, response: Any, original_update: Any) -> None:
        request_id = getattr(response, "request_id", None)
        with self._request_lock:
            decision = self._pending_updates.pop(request_id, None)
        if decision is None:
            self._call_update_slice_response(
                response,
                original_update,
                suppress_auto_contrast=False,
            )
            return
        valid_response = self._response_is_valid(response)
        if not decision.admitted:
            if self.is_label:
                self._sync_readonly_help()
            else:
                with self._request_lock:
                    if not self._help_blocked:
                        self._help_before_block = getattr(self.layer, "help", "")
                        self._help_blocked = True
                try:
                    self.layer.help = f"Streaming display blocked: {decision.reason}"
                except Exception:
                    logger.debug("Could not set blocked layer help", exc_info=True)
            if not self.is_label and self._contrast_init_pending:
                self.layer._should_calc_clims = False
            self._call_update_slice_response(
                response,
                original_update,
                suppress_auto_contrast=not valid_response,
            )
            return
        if self.is_label:
            self._sync_readonly_help()
        else:
            with self._request_lock:
                was_blocked = self._help_blocked
                previous_help = self._help_before_block
                self._help_blocked = False
                self._help_before_block = None
            if was_blocked:
                try:
                    self.layer.help = previous_help if previous_help is not None else ""
                except Exception:
                    logger.debug("Could not restore layer help", exc_info=True)
        if not self.is_label:
            with self._request_lock:
                pending = self._contrast_init_pending
            if pending:
                current_limits = tuple(
                    float(value) for value in self.layer.contrast_limits
                )
                if (
                    self._initial_contrast_limits is not None
                    and current_limits != self._initial_contrast_limits
                ):
                    # The user set contrast manually before the first admitted
                    # slice: preserve those controls instead of overwriting.
                    with self._request_lock:
                        self._contrast_init_pending = False
                    self.layer._should_calc_clims = False
                elif valid_response:
                    self.layer._should_calc_clims = True
                else:
                    # Never initialize or reset contrast from an empty /
                    # out-of-bounds placeholder response.
                    self.layer._should_calc_clims = False
            else:
                self.layer._should_calc_clims = False
        try:
            self._call_update_slice_response(
                response,
                original_update,
                suppress_auto_contrast=not valid_response,
            )
        finally:
            if not self.is_label:
                if valid_response:
                    raw = getattr(getattr(response, "image", None), "raw", None)
                    with self._request_lock:
                        self._last_admitted_raw = raw
                        self._contrast_init_pending = False
                self.layer._should_calc_clims = False

    def handle_request(self, request: Any) -> Any:
        request_id = getattr(request, "id", None)
        with self._runtime_resources_lease():
            decision = self.admit_request(request)
            if not decision.admitted:
                return self._blank_response(request)
            try:
                return request()
            except BaseException:
                with self._request_lock:
                    if request_id is not None:
                        self._pending_updates.pop(request_id, None)
                raise

    @contextmanager
    def _runtime_resources_lease(self):
        with self._request_lock:
            self._active_requests += 1
        try:
            with self.runtime_resources.copy() as lease:
                yield lease
        finally:
            release_resources = False
            with self._request_lock:
                self._active_requests -= 1
                if (
                    self._retired
                    and self._active_requests == 0
                    and not self._resources_released
                ):
                    self._resources_released = True
                    release_resources = True
            if release_resources:
                self.runtime_resources.release()

    def retire(self) -> None:
        """Drop the layer's own display lease after it leaves the viewer.

        In-flight requests hold their own shared handles and queued requests
        retain a shared lease from creation through call/cancel/GC, so retiring
        the removed layer never closes a backing resource that still has
        dependents or outstanding reads; it only stops the removed layer itself
        from pinning the resource indefinitely (for example while Qt still
        retains the removed layer object).
        """
        release_resources = False
        with self._request_lock:
            self._retired = True
            if self._active_requests == 0 and not self._resources_released:
                self._resources_released = True
                release_resources = True
        if release_resources:
            self.runtime_resources.release()

    def preflight_dims(self, dims: Dims) -> ViewDecision:
        """Validate one dims view metadata-only during layer preparation."""
        state = self.layer._slicing_state
        request = state._make_slice_request(dims)
        if isinstance(request, _GuardedSliceRequest):
            guarded_request = request
            request = guarded_request.request
            guarded_request.release_resources()
        try:
            estimate = self.estimate_request(request)
            self._enforce_admission(
                estimate.working_set,
                self._context_for(estimate),
            )
            return ViewDecision(
                admitted=True,
                reason=None,
                estimate=estimate,
                ndisplay=int(request.slice_input.ndisplay),
            )
        except StreamingUnsupportedError as error:
            return ViewDecision(
                admitted=False,
                reason=error.reason or str(error),
                estimate=None,
                ndisplay=int(request.slice_input.ndisplay),
            )


def _initial_contrast_limits(dtype: np.dtype) -> tuple[float, float]:
    from napari.utils._dtype import get_dtype_limits, normalize_dtype

    normalized = normalize_dtype(dtype)
    if np.issubdtype(normalized, np.integer):
        limits = get_dtype_limits(normalized)
        return (float(limits[0]), float(limits[1]))
    return (0.0, 1.0)


def prepare_guarded_layer(
    image: PanSegImage,
    *,
    initial_dims: Dims | None = None,
) -> GuardedLayer:
    """Construct a hidden stock layer and install its local guard.

    Preparation reads no pixels: the layer is hidden, Image contrast limits are
    explicit, and the guard is installed at the pinned slice-request seam
    before the layer is added or shown.  A preparation failure leaves the
    previous viewer layer untouched for the caller.
    """
    from napari.layers import Image

    if not isinstance(image, PanSegImage):
        raise TypeError(
            f"prepare_guarded_layer expects a PanSegImage, got {type(image)}"
        )
    if not image.is_lazy:
        raise ValueError(
            "guarded streaming display requires a lazy (Dask-backed) image; "
            "eager layer display is unchanged"
        )
    layout_letters = image.image_layout.value
    data, layer_meta, layer_type = image.to_napari_layer_tuple()
    meta = dict(layer_meta)
    meta["visible"] = False
    dtype = np.dtype(getattr(data, "dtype", np.float32))
    if layer_type == "image":
        meta.setdefault("contrast_limits", _initial_contrast_limits(dtype))
        # Match ViewerModel.add_image defaults used by the eager bridge.
        meta.setdefault("projection_mode", "mean")
        meta.setdefault("blending", "translucent_no_depth")
        # PanSeg images are single-resolution scalar arrays, never RGB(A).
        meta.setdefault("rgb", False)
    # Configure napari's existing Dask cache within the current budget before
    # Layer.__init__ installs configure_dask on the Dask array.
    _cache_bytes_for_budget()
    if layer_type == "image":
        layer = Image(data, **meta)
    elif layer_type == "labels":
        layer = _readonly_labels_class()(_make_readonly_labels_data(data), **meta)
    else:
        raise ValueError(f"unsupported PanSeg layer type {layer_type!r}")
    resources = image.retain_runtime_resources()
    try:
        guard = _StreamingDisplayGuard(
            layer=layer,
            layout_letters=layout_letters,
            runtime_resources=resources,
            storage_decode_bytes=image.storage_decode_bytes,
            is_label=layer_type == "labels",
        )
        guard.install()
        if (
            initial_dims is not None
            and getattr(initial_dims, "ndim", None) == layer.ndim
        ):
            # Metadata-only validation of the current view (including denied views).
            guard.preflight_dims(initial_dims)
    except BaseException:
        resources.release()
        raise
    return GuardedLayer(layer=layer, guard=guard)


def publish_guarded_layer(
    viewer: Any,
    image: PanSegImage,
    *,
    replace: bool = False,
    initial_dims: Dims | None = None,
) -> Layer:
    """Prepare, validate, then add and show a guarded stock layer."""
    dims = viewer.dims if initial_dims is None else initial_dims
    prepared = prepare_guarded_layer(image, initial_dims=dims)
    layer = prepared.layer
    old_layer = None
    old_guard = None
    if replace and layer.name in viewer.layers:
        old_layer = viewer.layers[layer.name]
        old_guard = display_guard(old_layer)
    removed_old = False
    try:
        if old_layer is not None:
            # Removal is not permission to retire the old backing resources:
            # any dependent image/task and in-flight read keep their own
            # runtime leases.  The removed layer's own display lease is
            # retired below.
            viewer.layers.remove(old_layer)
            removed_old = True
        viewer.add_layer(layer)
    except BaseException:
        # Release the newly prepared layer's retained resources and restore
        # any old layer removed for replacement.
        prepared.guard.retire()
        try:
            if layer in viewer.layers:
                viewer.layers.remove(layer)
        except Exception:
            logger.debug("Could not remove failed new layer", exc_info=True)
        if removed_old and old_layer is not None:
            try:
                viewer.add_layer(old_layer)
                old_layer.visible = True
            except Exception:
                logger.debug("Could not restore old layer after failure", exc_info=True)
        raise
    if old_guard is not None:
        old_guard.retire()
    # The guard was installed before adding; showing now triggers the guarded
    # first slice request (or a blocked blank view with a reason).
    layer.visible = True
    return layer


def display_guard(layer: Any) -> _StreamingDisplayGuard | None:
    """Return the installed streaming display guard for ``layer``, if any."""
    guard = getattr(layer, "_panseg_streaming_display", None)
    if isinstance(guard, _StreamingDisplayGuard):
        return guard
    return None


def is_guarded_streaming_layer(layer: Any) -> bool:
    """True when ``layer`` is a layer published through the streaming guard."""
    return display_guard(layer) is not None


def is_readonly_streaming_layer(layer: Any) -> bool:
    """True when ``layer`` is a read-only streaming Labels layer."""
    guard = display_guard(layer)
    if guard is not None and guard.is_label:
        return True
    return bool(getattr(layer, "_panseg_streaming_readonly", False))


def blocked_reason(layer: Any) -> str | None:
    """Reason of the currently blocked view, or None when admitted."""
    guard = display_guard(layer)
    return guard.blocked_reason if guard is not None else None


def is_view_blocked(layer: Any) -> bool:
    """True when the layer currently displays a denied blank view."""
    return blocked_reason(layer) is not None


def last_view_decision(layer: Any) -> ViewDecision | None:
    """Last recorded view admission decision for a guarded layer."""
    guard = display_guard(layer)
    return guard.last_decision if guard is not None else None


def estimate_view_working_set(layer: Any, dims: Dims) -> WorkingSet:
    """Metadata-only working set for the view requested by ``dims``."""
    guard = display_guard(layer)
    if guard is None:
        raise ValueError("layer is not a guarded streaming display layer")
    state = layer._slicing_state
    request = state._make_slice_request(dims)
    if isinstance(request, _GuardedSliceRequest):
        guarded_request = request
        request = guarded_request.request
        guarded_request.release_resources()
    return guard.estimate_request(request).working_set


__all__ = [
    "DISPLAY_TASK_NAME",
    "READ_ONLY_LABELS_REASON",
    "GuardedLayer",
    "ReadOnlyStreamingLayerError",
    "ViewDecision",
    "ViewEstimate",
    "blocked_reason",
    "display_guard",
    "estimate_view_working_set",
    "is_guarded_streaming_layer",
    "is_readonly_streaming_layer",
    "is_view_blocked",
    "last_view_decision",
    "prepare_guarded_layer",
    "publish_guarded_layer",
]
