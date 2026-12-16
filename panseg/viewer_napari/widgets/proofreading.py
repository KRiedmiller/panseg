import threading
import weakref
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import h5py
import napari
import numpy as np
from magicgui import magic_factory
from magicgui.widgets import Container, Label, SpinBox
from napari.layers import Image, Labels
from napari.qt.threading import thread_worker
from napari.utils import CyclicLabelColormap
from pydantic import BaseModel, Field

from panseg import logger
from panseg.core.image import ImageLayout, ImageProperties, PanSegImage, SemanticType
from panseg.functionals.proofreading.split_merge_tools import split_merge_from_seeds
from panseg.functionals.proofreading.utils import get_bboxes
from panseg.io import H5_EXTENSIONS
from panseg.viewer_napari import log
from panseg.viewer_napari.widgets.utils import Help_text, div, get_layers

DEFAULT_KEY_BINDING_PROOFREAD = "n"
DEFAULT_KEY_BINDING_CLEAN = "j"
SCRIBBLES_LAYER_NAME = "Scribbles"
CORRECTED_CELLS_LAYER_NAME = "Correct Labels"
MAX_UNDO_ACTIONS = 10

_T = TypeVar("_T")


class ProofreadingSessionInvalidatedError(ValueError):
    """Raised when a session targets a removed or replaced segmentation layer."""


def _is_streaming_readonly_layer(layer: Any) -> bool:
    from panseg.viewer_napari.streaming_display import is_readonly_streaming_layer

    return is_readonly_streaming_layer(layer)


_STREAMING_LABELS_PROOFREAD_REASON = (
    "Streaming Labels are read-only and cannot be proofread. "
    "Select an eager Labels layer instead."
)

correct_cells_cmap = CyclicLabelColormap(
    colors=[
        (0.76388469, 0.02003777, 0.61156412, 1.0),
        (0.76388469, 0.02003777, 0.61156412, 1.0),
    ],
    name=CORRECTED_CELLS_LAYER_NAME,
)


class ProofreadingState(BaseModel):
    """Model for storing proofreading state."""

    active: bool = False
    current_seg_layer_name: str | None = None
    timepoint: int | None = None
    corrected_cells: set = Field(default_factory=set)
    bboxes: dict[int, list[list[int]]] | None = None
    seg_properties: ImageProperties | None = None
    history_undo: deque = deque(maxlen=MAX_UNDO_ACTIONS)
    history_redo: deque = deque(maxlen=MAX_UNDO_ACTIONS)


@dataclass()
class ProofreadingData:
    """Model for storing proofreading data."""

    segmentation: np.ndarray
    corrected_cells: set
    corrected_cells_mask: np.ndarray
    bboxes: dict[int, list[list[int]]]


@dataclass()
class _RestoredStatePresentation:
    """Viewer presentation work deferred until after the state lock is released.

    The captured session generation, state identity and exact helper layer
    objects let presentation detect that a reset/replacement happened after
    the locked restore: a stale presentation skips instead of mutating the
    replacement session's canvases.
    """

    generation: int
    state: ProofreadingState
    layer: Any
    scale: tuple[float, ...]
    corrected_data: np.ndarray
    corrected_layer: Any | None
    corrected_layer_name: str
    corrected_scale: tuple[float, ...]
    corrected_units: tuple[str | None, ...]
    scribbles_data: np.ndarray
    scribbles_layer: Any | None
    scribbles_layer_name: str
    scribbles_scale: tuple[float, ...]
    scribbles_units: tuple[str | None, ...]


@dataclass(frozen=True)
class ProofreadingSessionToken:
    """Snapshot of the session binding captured when a worker is spawned.

    A worker may finish after the user replaced the segmentation layer and
    started a new proofreading session on the replacement.  The generation
    plus the exact bound layer/image identity lets apply-time validation reject
    the old worker's result without touching the new session.
    """

    generation: int
    layer_name: str | None
    image_id: str | None
    layer_ref: weakref.ReferenceType | None


class ProofreadingHandler:
    """Handler for managing segmentation proofreading and corrections.

    This class handles the state of the segmentation, corrected cells, scribbles,
    and bounding boxes, while allowing for interactions such as undoing changes.
    """

    def __init__(self):
        """Initializes the ProofreadingHandler with an inactive state."""
        # Session state, layer bindings, bboxes and undo/redo history are
        # shared between the main/UI thread and proofreading worker threads.
        # Validation and every state mutation that depends on it are applied
        # under this reentrant lock so a stale worker cannot race a reset or
        # replacement session setup.
        self._state_lock = threading.RLock()
        self._state = ProofreadingState()
        self._scale = None
        self._units = None
        # Identity of the bound segmentation layer: the image UUID in the
        # layer metadata plus a weak reference to the actual live layer object
        # (so a same-name replacement with even the same UUID is stale).
        self._seg_image_id: str | None = None
        self._seg_layer_ref: weakref.ReferenceType | None = None
        self._viewer_ref: weakref.ReferenceType | None = None
        self._listener_callback: Any = None
        self._invalidation_reason: str | None = None
        self._session_generation = 0

    @staticmethod
    def _unwrap_layer(layer: Any) -> Any:
        return getattr(layer, "__wrapped__", layer)

    @staticmethod
    def _layer_identity(layer: Any) -> str | None:
        metadata = getattr(layer, "metadata", None)
        if metadata is None:
            return None
        try:
            value = metadata.get("id")
        except Exception:  # noqa: BLE001
            return None
        return None if value is None else str(value)

    def _has_identity_binding(self) -> bool:
        return self._seg_image_id is not None or self._seg_layer_ref is not None

    def _invalidate_session(self, reason: str) -> None:
        with self._state_lock:
            if self._state.active:
                self._state.active = False
            self._invalidation_reason = reason

    @property
    def invalidation_reason(self) -> str | None:
        """Why the active session was invalidated, if it was."""
        with self._state_lock:
            return self._invalidation_reason

    @property
    def active(self) -> bool:
        """Returns the proofreading status.

        An active session is also validated against the live segmentation
        layer, so removing or replacing the layer invalidates it even before
        the next explicit read or write.
        """
        with self._state_lock:
            if not self._state.active:
                return False
            if self._has_identity_binding():
                reason = self._session_stale_reason()
                if reason is not None:
                    self._invalidate_session(reason)
                    return False
            return True

    def _layer_stale_reason(self, layer: Any) -> str | None:
        with self._state_lock:
            name = self._state.current_seg_layer_name or getattr(layer, "name", "?")
            expected_id = self._seg_image_id
            actual_id = self._layer_identity(layer)
            identity_mismatch = expected_id is not None and actual_id != expected_id
            layer_mismatch = False
            if self._seg_layer_ref is not None:
                ref_layer = self._seg_layer_ref()
                layer_mismatch = ref_layer is None or self._unwrap_layer(
                    layer
                ) is not self._unwrap_layer(ref_layer)
        if _is_streaming_readonly_layer(layer):
            if identity_mismatch or layer_mismatch:
                return (
                    f"Proofreading session is stale: segmentation layer "
                    f"'{name}' was replaced by a read-only streaming Labels "
                    "layer; the old session cannot read or write the replacement"
                )
            return (
                f"Streaming Labels layer '{name}' is read-only and cannot be "
                "proofread; use an eager Labels layer"
            )
        if identity_mismatch:
            return (
                f"Proofreading session is stale: segmentation layer '{name}' "
                f"was replaced (expected image id {expected_id}, found "
                f"{actual_id}); the old session cannot read or write the "
                "replacement layer"
            )
        if layer_mismatch:
            return (
                f"Proofreading session is stale: segmentation layer '{name}' "
                "was replaced by a different layer; the old session cannot "
                "read or write the replacement layer"
            )
        return None

    def _session_stale_reason(self) -> str | None:
        with self._state_lock:
            name = self._state.current_seg_layer_name
            if name is None:
                return None
            viewer = napari.current_viewer()
            if viewer is None:
                return None
            if name not in viewer.layers:
                return (
                    f"Proofreading session is stale: segmentation layer '{name}' "
                    "is no longer in the viewer"
                )
            return self._layer_stale_reason(viewer.layers[name])

    def _bind_layer_reference(self, layer: Any) -> None:
        with self._state_lock:
            unwrapped = self._unwrap_layer(layer)
            try:
                self._seg_layer_ref = weakref.ref(unwrapped)
            except TypeError:
                self._seg_layer_ref = None

    def _on_layer_removed(self, event: Any) -> None:
        with self._state_lock:
            removed = getattr(event, "value", None)
            removed_layers = (
                list(removed) if isinstance(removed, (list, tuple)) else [removed]
            )
            bound = None
            if self._seg_layer_ref is not None:
                bound = self._seg_layer_ref()
            for removed_layer in removed_layers:
                if removed_layer is None:
                    continue
                if bound is not None:
                    matches = self._unwrap_layer(removed_layer) is self._unwrap_layer(
                        bound
                    )
                else:
                    matches = (
                        self._seg_image_id is not None
                        and self._layer_identity(removed_layer) == self._seg_image_id
                    )
                if matches and self._state.active:
                    name = self._state.current_seg_layer_name
                    self._invalidate_session(
                        f"Proofreading session is stale: segmentation layer "
                        f"'{name}' was removed or replaced"
                    )
                    return

    def _connect_layer_listener(self, viewer: Any) -> None:
        with self._state_lock:
            if self._viewer_ref is not None:
                return
            try:
                events = viewer.layers.events
                callback = self._on_layer_removed
                events.removed.connect(callback)
                try:
                    self._viewer_ref = weakref.ref(self._unwrap_layer(viewer))
                except TypeError:
                    self._viewer_ref = lambda: viewer  # type: ignore[assignment]
                self._listener_callback = callback
            except Exception:  # noqa: BLE001
                self._viewer_ref = None
                self._listener_callback = None

    def _clear_session_binding(self) -> None:
        with self._state_lock:
            viewer = self._viewer_ref() if self._viewer_ref is not None else None
            callback = self._listener_callback
            if viewer is not None and callback is not None:
                try:
                    viewer.layers.events.removed.disconnect(callback)
                except Exception:  # noqa: BLE001
                    pass
            self._viewer_ref = None
            self._listener_callback = None
            self._seg_image_id = None
            self._seg_layer_ref = None

    def _bind_session_layer(self, segmentation: PanSegImage) -> None:
        with self._state_lock:
            self._seg_image_id = str(segmentation.id)
            viewer = napari.current_viewer()
            if viewer is None:
                return
            try:
                layer = viewer.layers[segmentation.name]
            except (KeyError, ValueError):
                return
            if self._layer_identity(layer) != self._seg_image_id:
                return
            self._bind_layer_reference(layer)
            self._connect_layer_listener(viewer)

    def _require_valid_seg_layer(self) -> Any:
        stale_reason: str | None = None
        readonly_layer: Any = None
        with self._state_lock:
            viewer = napari.current_viewer()
            if viewer is None:
                raise RuntimeError("No viewer found")
            name = self.seg_layer_name
            if name not in viewer.layers:
                if not self._has_identity_binding():
                    raise ValueError(f"Layer {name} not found in viewer")
                stale_reason = self._session_stale_reason() or (
                    f"Proofreading session is stale: segmentation layer "
                    f"'{name}' is no longer in the viewer"
                )
                self._invalidate_session(stale_reason)
            else:
                layer = viewer.layers[name]
                reason = self._layer_stale_reason(layer)
                if reason is None:
                    if self._has_identity_binding() and self._seg_layer_ref is None:
                        self._bind_layer_reference(layer)
                        self._connect_layer_listener(viewer)
                    return layer
                self._invalidate_session(reason)
                stale_reason = reason
                if not self._has_identity_binding():
                    readonly_layer = layer
        # Logging and read-only status presentation happen after releasing the
        # state lock so callbacks cannot re-enter it.
        assert stale_reason is not None
        log(stale_reason, thread="Proofreading tool", level="error")
        if readonly_layer is not None and _is_streaming_readonly_layer(readonly_layer):
            from panseg.viewer_napari.streaming_display import display_guard

            guard = display_guard(readonly_layer)
            if guard is not None:
                guard.note_readonly_attempt("Proofreading")
        raise ProofreadingSessionInvalidatedError(stale_reason)

    def session_token(self) -> ProofreadingSessionToken:
        """Capture the current session's generation and exact layer binding."""
        with self._state_lock:
            if not self._state.active:
                reason = self._invalidation_reason or (
                    "Proofreading session is stale: proofreading is not active"
                )
                raise ProofreadingSessionInvalidatedError(reason)
            name = self._state.current_seg_layer_name
            # Fully bound sessions validate the live layer before launching work.
            # Legacy/mock handler states without a viewer or identity binding keep
            # the generation check as their token.
            if self._has_identity_binding() and name is not None:
                layer = self._require_valid_seg_layer()
                if self._seg_layer_ref is None:
                    self._bind_layer_reference(layer)
            return ProofreadingSessionToken(
                generation=self._session_generation,
                layer_name=name,
                image_id=self._seg_image_id,
                layer_ref=self._seg_layer_ref,
            )

    def _check_token_binding_locked(self, token: ProofreadingSessionToken) -> Any:
        """Check token generation/binding; caller holds the state lock."""
        if self._session_generation != token.generation:
            raise ProofreadingSessionInvalidatedError(
                "Proofreading session is stale: the session that launched this "
                "operation was reset or replaced; its result cannot be applied"
            )
        if not self._state.active:
            reason = self._invalidation_reason or (
                "Proofreading session is stale: the session that launched this "
                "operation is no longer active"
            )
            raise ProofreadingSessionInvalidatedError(reason)
        if (
            token.layer_name is not None
            and token.layer_name != self._state.current_seg_layer_name
        ):
            raise ProofreadingSessionInvalidatedError(
                "Proofreading session is stale: the target segmentation layer "
                "name changed while the operation was running"
            )
        if token.image_id != self._seg_image_id:
            raise ProofreadingSessionInvalidatedError(
                "Proofreading session is stale: the segmentation layer identity "
                "changed while the operation was running"
            )
        if (
            token.layer_ref is None
            and self._seg_layer_ref is None
            and not self._has_identity_binding()
        ):
            # Legacy/mock handler state with no bound layer identity.
            return None
        token_layer = token.layer_ref() if token.layer_ref is not None else None
        bound_layer = self._seg_layer_ref() if self._seg_layer_ref is not None else None
        if (
            token_layer is None
            or bound_layer is None
            or self._unwrap_layer(token_layer) is not self._unwrap_layer(bound_layer)
        ):
            raise ProofreadingSessionInvalidatedError(
                "Proofreading session is stale: the segmentation layer object "
                "changed while the operation was running"
            )
        return token_layer

    def _validate_session_token_locked(self, token: ProofreadingSessionToken) -> Any:
        """Validate ``token`` against the bound session; caller holds the lock."""
        token_layer = self._check_token_binding_locked(token)
        if token_layer is None:
            return None
        layer = self._require_valid_seg_layer()
        if self._unwrap_layer(layer) is not self._unwrap_layer(token_layer):
            raise ProofreadingSessionInvalidatedError(
                "Proofreading session is stale: the live segmentation layer is "
                "not the one the operation was launched for"
            )
        return layer

    def _require_matching_session_token(self, token: ProofreadingSessionToken) -> Any:
        """Validate that ``token`` still names the active bound session layer."""
        with self._state_lock:
            token_layer = self._check_token_binding_locked(token)
        if token_layer is None:
            return None
        # Resolve and validate the live layer outside the token check. The
        # live-layer helper takes the state lock only around its validation
        # and binding work, releasing it before logging or read-only status
        # presentation. Recheck the binding under the lock afterwards so a
        # reset/replacement in between is still rejected.
        layer = self._require_valid_seg_layer()
        with self._state_lock:
            token_layer = self._check_token_binding_locked(token)
            if token_layer is not None and self._unwrap_layer(
                layer
            ) is not self._unwrap_layer(token_layer):
                raise ProofreadingSessionInvalidatedError(
                    "Proofreading session is stale: the live segmentation layer "
                    "is not the one the operation was launched for"
                )
        return layer

    @property
    def is_timeseries(self) -> bool:
        """True if the session is bound to one timepoint of a timeseries."""
        with self._state_lock:
            return self._state.timepoint is not None

    @property
    def timepoint(self) -> int:
        """Returns the timepoint the session is bound to."""
        with self._state_lock:
            if self._state.timepoint is None:
                raise ValueError(
                    "Session is not bound to a timepoint: not a timeseries segmentation"
                )
            return self._state.timepoint

    @property
    def n_timepoints(self) -> int:
        """Returns the number of timepoints of the segmentation layer."""
        with self._state_lock:
            if not self.is_timeseries:
                raise ValueError("Not a timeseries segmentation")
            return int(self._require_valid_seg_layer().data.shape[0])

    @property
    def scribbles_layer_name(self) -> str:
        """Returns the name of the scribbles canvas, tracking the session timepoint."""
        if self.is_timeseries:
            return f"{SCRIBBLES_LAYER_NAME} (t={self.timepoint})"
        return SCRIBBLES_LAYER_NAME

    @property
    def corrected_layer_name(self) -> str:
        """Returns the name of the corrected cells canvas, tracking the session timepoint."""
        if self.is_timeseries:
            return f"{CORRECTED_CELLS_LAYER_NAME} (t={self.timepoint})"
        return CORRECTED_CELLS_LAYER_NAME

    @property
    def helper_scale(self) -> tuple[float, ...]:
        """Returns the scale of the slice-sized helper layers.

        The helper layers carry no time dimension: their scale is the
        segmentation scale without the time entry.
        """
        return self._without_time(self.scale)

    @property
    def scale(self) -> tuple[float, ...]:
        """Returns the current scale of the segmentation."""
        with self._state_lock:
            if self._scale is None:
                raise ValueError("Scale not found")
            return self._scale

    @property
    def helper_units(self) -> tuple[str | None, ...]:
        """Returns the units of the slice-sized helper layers.

        The helper layers carry no time dimension: their units are the
        segmentation units without the time entry. The T axis is dropped and
        a channel axis, if present, stays unitless.
        """
        return self._without_time(self.units)

    def _without_time(self, values: tuple[_T, ...]) -> tuple[_T, ...]:
        """Drops the leading time entry of a segmentation per-axis property."""
        if self.is_timeseries:
            return values[1:]
        return values

    @property
    def units(self) -> tuple[str | None, ...]:
        """Returns the units of the segmentation axes."""
        with self._state_lock:
            if self._units is None:
                raise ValueError("Units not found")
            return self._units

    @property
    def seg_layer_name(self) -> str:
        """Returns the current segmentation layer name."""
        with self._state_lock:
            if self._state.current_seg_layer_name is None:
                raise ValueError("Segmentation layer not found")
            return self._state.current_seg_layer_name

    @property
    def seg_properties(self) -> ImageProperties:
        """Returns the properties of the current segmentation."""

        with self._state_lock:
            if self._state.seg_properties is None:
                raise ValueError("Segmentation properties not found")
            return self._state.seg_properties

    @property
    def segmentation(self) -> np.ndarray:
        """Returns the current segmentation data.

        For timeseries segmentations the session world is the slice: this is
        the layer data at the session timepoint.
        """
        with self._state_lock:
            if self._state.current_seg_layer_name is None:
                # return None
                raise ValueError("Segmentation layer not found")
            data = self.get_layer_data(self._state.current_seg_layer_name)
            if self._state.timepoint is not None:
                return data[self._state.timepoint]
            return data

    @property
    def scribbles(self) -> np.ndarray:
        """Returns the current scribbles."""
        return self.get_layer_data(self.scribbles_layer_name)

    def get_layer_data(self, layer_name: str) -> np.ndarray:
        """Returns the data of a layer in the viewer.

        Reads of the session's segmentation layer are identity-checked against
        the live layer so a stale session cannot read or edit a same-name
        replacement.

        Args:
            layer_name (str): The name of the layer to get the data from.

        Returns:
            np.ndarray: The data of the layer.
        """
        with self._state_lock:
            viewer = napari.current_viewer()
            if viewer is None:
                raise RuntimeError("No viewer found")
            if layer_name not in viewer.layers:
                if (
                    layer_name == self._state.current_seg_layer_name
                    and self._has_identity_binding()
                ):
                    reason = self._session_stale_reason() or (
                        f"Proofreading session is stale: segmentation layer "
                        f"'{layer_name}' is no longer in the viewer"
                    )
                    self._invalidate_session(reason)
                    log(reason, thread="Proofreading tool", level="error")
                    raise ProofreadingSessionInvalidatedError(reason)
                raise ValueError(f"Layer {layer_name} not found in viewer")
            layer = viewer.layers[layer_name]
            if layer_name == self._state.current_seg_layer_name:
                reason = self._layer_stale_reason(layer)
                if reason is not None:
                    self._invalidate_session(reason)
                    log(reason, thread="Proofreading tool", level="error")
                    raise ProofreadingSessionInvalidatedError(reason)
                if self._has_identity_binding() and self._seg_layer_ref is None:
                    self._bind_layer_reference(layer)
                    self._connect_layer_listener(viewer)
            return layer.data

    def reset_scribbles(self) -> None:
        """Resets the scribble data to an empty state."""
        with self._state_lock:
            if not self.active:
                log(
                    "Proofreading widget not initialized. Run the proofreading widget tool once first",
                    thread="Reset Scribbles",
                )
                return
            data = np.zeros_like(self.segmentation)
            layer_name = self.scribbles_layer_name
            scale = self.helper_scale
            units = self.helper_units
        self.update_layer(
            data,
            layer_name,
            scale=scale,
            units=units,
        )

    @property
    def corrected_cells(self) -> set:
        """Returns the set of corrected cells."""
        with self._state_lock:
            return self._state.corrected_cells

    @property
    def corrected_cells_mask(self) -> np.ndarray:
        """Returns the mask for corrected cells."""
        return self.get_layer_data(self.corrected_layer_name)

    def reset_corrected(self) -> None:
        """Resets the corrected cells mask to an empty state."""
        with self._state_lock:
            if not self.active:
                log(
                    "Proofreading widget not initialized. Run the proofreading widget tool once first",
                    thread="Reset Corrected Cells Mask",
                )
                return
            self._state.corrected_cells = set()
            data = np.zeros_like(self.segmentation)
            layer_name = self.corrected_layer_name
            scale = self.helper_scale
            units = self.helper_units
        self.update_layer(
            data,
            layer_name,
            scale=scale,
            units=units,
            colormap=correct_cells_cmap,
            opacity=1,
        )

    @property
    def bboxes(self) -> dict[int, list[list[int]]]:
        """Returns the bounding boxes (bboxes) for the segmentation."""
        with self._state_lock:
            if self._state.bboxes is not None:
                return self._state.bboxes
        self.reset_bboxes()

        with self._state_lock:
            assert self._state.bboxes is not None
            return self._state.bboxes

    def reset_bboxes(self) -> None:
        """Resets the bounding boxes (bboxes) for the segmentation."""
        with self._state_lock:
            if not self.active:
                log(
                    "Proofreading widget not initialized. "
                    "Run the proofreading widget tool once first",
                    thread="Reset Bboxes",
                )
                raise ValueError(
                    "Proofreading widget not initialized. "
                    "Run the proofreading widget tool once first"
                )
            state = self._state
            generation = self._session_generation
            segmentation = self.segmentation
        bboxes = get_bboxes(segmentation, slack=(0, 0, 0))
        with self._state_lock:
            if self._state is state and self._session_generation == generation:
                state.bboxes = bboxes

    @property
    def max_label(self) -> int:
        """Returns the maximum label value in the segmentation."""
        segmentation = self.segmentation
        return segmentation.max()

    def reset(self) -> None:
        """Resets the proofreading handler to its initial state."""
        with self._state_lock:
            self._session_generation += 1
            self._clear_session_binding()
            self._invalidation_reason = None
            self._state = ProofreadingState()

    def setup(self, segmentation: PanSegImage, timepoint: int | None = None):
        """Initializes the proofreading handler with a new segmentation.

        Args:
            segmentation (PanSegImage): The segmentation image to set up.
            timepoint (int | None): The timepoint to bind the session to.
                Must be given for timeseries segmentations; None for still
                images.

        Raises:
            ValueError: If the segmentation is a timeseries and no timepoint
                is given, or if it is lazy/streaming (read-only) Labels.
        """
        if segmentation.is_lazy:
            log(
                _STREAMING_LABELS_PROOFREAD_REASON,
                thread="Proofreading tool",
                level="error",
            )
            raise ValueError(_STREAMING_LABELS_PROOFREAD_REASON)
        if timepoint is None and segmentation.is_timeseries:
            raise ValueError(
                "Time series segmentation: the proofreading session must be "
                "bound to a timepoint"
            )
        self.reset()
        with self._state_lock:
            self._scale = segmentation.scale
            self._units = segmentation.units
            self._state = ProofreadingState(
                active=True,
                current_seg_layer_name=segmentation.name,
                seg_properties=segmentation.properties,
                timepoint=timepoint,
            )
            self._bind_session_layer(segmentation)
        # Derived state computation reads the eager segmentation; keep the
        # session lock free while it runs.  The new generation already makes
        # any old worker token stale, and no new worker starts before setup
        # returns.
        self._remove_stale_helper_layers()
        self.reset_bboxes()
        self.reset_corrected()
        self.reset_scribbles()

    def _remove_stale_helper_layers(self) -> None:
        """Removes helper canvases left over by a previous session.

        Re-initialization may switch between a timeseries and a still
        segmentation: the old canvases (named for another session or layout)
        would otherwise linger unused in the viewer. The canvases of the
        current session are kept.
        """
        viewer = napari.current_viewer()
        if viewer is None:
            return
        for prefix in (SCRIBBLES_LAYER_NAME, CORRECTED_CELLS_LAYER_NAME):
            for layer in list(viewer.layers):
                if layer.name.startswith(prefix) and layer.name not in (
                    self.scribbles_layer_name,
                    self.corrected_layer_name,
                ):
                    viewer.layers.remove(layer)

    def rebind(self, timepoint: int) -> None:
        """Re-binds an active timeseries session to another timepoint.

        Re-binding is not re-initialization: the scribbles and corrected
        cells canvases persist with their content (they are only renamed to
        track the new timepoint), while the slice-scoped derived state
        (bboxes, corrected-cells set, undo/redo history) is recomputed for
        the new timepoint. The corrected-cells set is re-derived from the
        persisted corrected cells canvas.

        Args:
            timepoint (int): The timepoint to re-bind the session to.
        """
        with self._state_lock:
            if not self.active:
                raise ValueError(
                    "Proofreading widget not initialized. Run the proofreading widget tool once first"
                )
            if not self.is_timeseries:
                raise ValueError(
                    "The session is not bound to a timeseries segmentation"
                )
            if not 0 <= timepoint < self.n_timepoints:
                raise ValueError(
                    f"Timepoint {timepoint} is out of range: "
                    f"the segmentation has {self.n_timepoints} timepoints"
                )

            old_scribbles_name = self.scribbles_layer_name
            old_corrected_name = self.corrected_layer_name
            self._state.timepoint = timepoint
            state = self._state
            generation = self._session_generation
            new_scribbles_name = self.scribbles_layer_name
            new_corrected_name = self.corrected_layer_name

        viewer = napari.current_viewer()
        if viewer is not None:
            # The canvases persist across timepoint changes: rename, don't clear.
            if old_scribbles_name in viewer.layers:
                viewer.layers[old_scribbles_name].name = new_scribbles_name
            if old_corrected_name in viewer.layers:
                viewer.layers[old_corrected_name].name = new_corrected_name

        self.reset_bboxes()
        corrected_cells = self._corrected_cells_from_mask()
        with self._state_lock:
            if self._state is state and self._session_generation == generation:
                state.corrected_cells = corrected_cells
                state.history_undo.clear()
                state.history_redo.clear()

    def _corrected_cells_from_mask(self) -> set:
        """Derives the corrected-cells set from the persisted corrected cells canvas."""
        with self._state_lock:
            mask = self.corrected_cells_mask
            segmentation = self.segmentation
        return {
            int(cell_id)
            for cell_id in np.unique(segmentation[mask != 0])
            if cell_id != 0
        }

    ## Undo/Redo actions
    def _capture_state(self) -> ProofreadingData:
        """Captures the current state of the handler."""
        with self._state_lock:
            return ProofreadingData(
                segmentation=self.segmentation.copy(),
                corrected_cells=self.corrected_cells.copy(),
                corrected_cells_mask=self.corrected_cells_mask.copy(),
                bboxes=self.bboxes.copy(),
            )

    def save_to_history(self) -> None:
        """Saves the current state to the undo history and clears the redo history."""
        with self._state_lock:
            self._state.history_undo.append(self._capture_state())
            self._state.history_redo.clear()  # Clear the redo stack when new actions are made

    def begin_proofreading_action(
        self, session_token: ProofreadingSessionToken | None = None
    ) -> bool:
        """Validate the session and push the undo snapshot atomically.

        Returns ``False`` when no scribbles are marked, otherwise records the
        undo snapshot and clears the redo history under the session lock.  A
        worker whose session was replaced or reset cannot append to the new
        session's history or clear its redo stack.
        """
        if session_token is not None:
            # Early validation outside the outer critical section also lets a
            # paused worker be interleaved with main-thread replacement in
            # tests.  The token is validated again under the lock before any
            # state mutation below.
            self._require_matching_session_token(session_token)
        with self._state_lock:
            if session_token is not None:
                self._validate_session_token_locked(session_token)
            # Accepted tradeoff: validation, the scribble emptiness check, the
            # full-state history snapshot and the redo clear all run under one
            # held lock. On large volumes scribbles.sum() and _capture_state()'s
            # array copies can briefly block the main/UI thread while this
            # worker holds the lock; keeping them together ensures a paused or
            # stale worker cannot append to or clear a replacement session's
            # history between validation and commit.
            if self.scribbles.sum() == 0:
                return False
            self.save_to_history()
            return True

    def _restore_state(self, state: ProofreadingData) -> None:
        """Restores a given state.

        Validation, segmentation/helper writes and handler state updates are
        committed atomically under the session lock; viewer presentation is
        applied after releasing the lock.
        """
        with self._state_lock:
            presentation = self._restore_state_locked(state)
        self._present_restored_state(presentation)

    def _live_helper_layer_locked(self, layer_name: str) -> Any | None:
        """Resolve a helper layer by name; caller holds the session state lock."""
        viewer = napari.current_viewer()
        if viewer is None:
            return None
        try:
            if layer_name not in viewer.layers:
                return None
            return viewer.layers[layer_name]
        except (KeyError, ValueError):
            return None

    def _restore_state_locked(
        self, state: ProofreadingData
    ) -> _RestoredStatePresentation:
        """Restore state and data writes; caller holds the session state lock."""
        layer = self._write_segmentation_locked(state.segmentation)
        scale = self.scale
        corrected_layer_name = self.corrected_layer_name
        scribbles_layer_name = self.scribbles_layer_name
        helper_scale = self.helper_scale
        helper_units = self.helper_units
        presentation = _RestoredStatePresentation(
            generation=self._session_generation,
            state=self._state,
            layer=layer,
            scale=scale,
            corrected_data=state.corrected_cells_mask,
            corrected_layer=self._live_helper_layer_locked(corrected_layer_name),
            corrected_layer_name=corrected_layer_name,
            corrected_scale=helper_scale,
            corrected_units=helper_units,
            scribbles_data=np.zeros_like(state.segmentation),
            scribbles_layer=self._live_helper_layer_locked(scribbles_layer_name),
            scribbles_layer_name=scribbles_layer_name,
            scribbles_scale=helper_scale,
            scribbles_units=helper_units,
        )
        self._state.corrected_cells = state.corrected_cells
        self._state.bboxes = state.bboxes
        return presentation

    def _presentation_is_current_locked(
        self, presentation: _RestoredStatePresentation
    ) -> bool:
        """Whether ``presentation`` still belongs to the live session; lock held."""
        return (
            self._session_generation == presentation.generation
            and self._state is presentation.state
            and self.corrected_layer_name == presentation.corrected_layer_name
            and self.scribbles_layer_name == presentation.scribbles_layer_name
        )

    def _apply_restored_helper_layer_locked(
        self,
        layer: Any | None,
        data: np.ndarray,
        layer_name: str,
        scale: tuple[float, ...],
        units: tuple[str | None, ...],
    ) -> Any | None:
        """Apply restored helper canvas data; caller holds the session state lock.

        Only the helper layer captured for the still-current session is
        written. If that layer no longer exists (for example it was removed
        while the session stayed active), the fallback recreates it under the
        same lock after the caller verified the session identity.
        """
        viewer = napari.current_viewer()
        if viewer is not None and layer is not None:
            try:
                live = viewer.layers[layer_name]
            except (KeyError, ValueError):
                live = None
            if live is layer:
                layer.data = data
                layer.scale = scale  # type: ignore
                return layer
        self.update_layer(data, layer_name, scale=scale, units=units)
        if viewer is None:
            return None
        try:
            return viewer.layers[layer_name]
        except (KeyError, ValueError):
            return None

    def _present_restored_state(self, presentation: _RestoredStatePresentation) -> None:
        """Apply viewer/Qt presentation for a restored state outside the lock.

        Data mutations are re-validated against the captured session identity
        and helper layer objects under the lock, so a presentation from a
        reset/replaced session skips instead of touching the new session's
        canvases. Layer refresh/Qt presentation runs after releasing the lock.
        """
        layers_to_refresh: list[Any] = []
        with self._state_lock:
            if not self._presentation_is_current_locked(presentation):
                return
            presentation.layer.scale = presentation.scale  # type: ignore
            layers_to_refresh.append(presentation.layer)
            corrected_layer = self._apply_restored_helper_layer_locked(
                presentation.corrected_layer,
                presentation.corrected_data,
                presentation.corrected_layer_name,
                presentation.corrected_scale,
                presentation.corrected_units,
            )
            if corrected_layer is not None:
                layers_to_refresh.append(corrected_layer)
            scribbles_layer = self._apply_restored_helper_layer_locked(
                presentation.scribbles_layer,
                presentation.scribbles_data,
                presentation.scribbles_layer_name,
                presentation.scribbles_scale,
                presentation.scribbles_units,
            )
            if scribbles_layer is not None:
                layers_to_refresh.append(scribbles_layer)
        for layer in layers_to_refresh:
            layer.refresh()

    def _write_segmentation_locked(self, data: np.ndarray) -> Any:
        """Write segmentation data to the validated live layer.

        Caller must hold the session state lock, keeping validation and the
        data write in the same critical section so a stale session cannot
        write a replacement layer.
        """
        layer = self._require_valid_seg_layer()
        if self._state.timepoint is not None:
            layer.data[self._state.timepoint] = data
        else:
            layer.data = data
        return layer

    def _write_segmentation(self, data: np.ndarray) -> None:
        """Writes segmentation data back to the segmentation layer.

        The write is identity-checked against the live layer at apply time so
        a stale or pending proofreading session cannot edit a replacement.

        The data is one ZYX/YX slice for timeseries sessions (written into the
        session timepoint, leaving the other timepoints untouched) and the
        full array for still images.

        Args:
            data (np.ndarray): The segmentation data to write.
        """
        with self._state_lock:
            layer = self._write_segmentation_locked(data)
            scale = self.scale
        # Presentation refresh/synchronization belongs outside the session
        # state lock.
        layer.scale = scale  # type: ignore
        layer.refresh()

    def _perform_undo_redo(self, action_name: str):
        """Generalized function to handle undo and redo actions.

        The history stacks are resolved from the live state while holding the
        session lock, so a reset/replacement between ``undo()``/``redo()``
        invocation and the locked critical section cannot pop old deques and
        restore their snapshot into the replacement session.
        """
        with self._state_lock:
            if action_name == "undo":
                history_pop = self._state.history_undo
                history_append = self._state.history_redo
            elif action_name == "redo":
                history_pop = self._state.history_redo
                history_append = self._state.history_undo
            else:
                raise ValueError(f"Unknown undo/redo action: {action_name}")
            if not history_pop:
                presentation = None
            else:
                current_state = self._capture_state()
                last_state = history_pop.pop()
                history_append.append(current_state)
                presentation = self._restore_state_locked(last_state)
        if presentation is None:
            log(
                f"No more actions to {action_name}.",
                thread=action_name.capitalize(),
            )
            return
        # Viewer/Qt presentation belongs outside the session state lock.
        self._present_restored_state(presentation)
        log(f"{action_name.capitalize()} completed", thread=action_name.capitalize())

    def undo(self):
        """Restores the previous state from the history stack."""
        self._perform_undo_redo("undo")

    def redo(self):
        """Restores the next state from the redo history."""
        self._perform_undo_redo("redo")

    def save_state_to_disk(
        self, filepath: Path, raw: Image | None, pmap: Image | None = None
    ):
        """Saves the current state to disk as an HDF5 file."""

        if filepath.suffix.lower() not in H5_EXTENSIONS:
            log(
                f"Invalid file extension: {filepath.suffix}. Please use a valid HDF5 file extensions: {H5_EXTENSIONS}",
                thread="Save State",
            )
            return

        segmentation_layer = self._require_valid_seg_layer()
        assert isinstance(segmentation_layer, Labels)
        ps_segmentation = PanSegImage.from_napari_layer(segmentation_layer)
        ps_segmentation.to_h5(filepath, key="label", mode="w")

        mask_layer = self.corrected_cells_mask

        with h5py.File(filepath, "a") as f:
            f.create_dataset(name="mask", data=mask_layer)
            f["mask"].attrs["corrected_cells"] = list(self.corrected_cells)
            if self.is_timeseries:
                f["mask"].attrs["timepoint"] = self.timepoint

        for name, image in [("raw", raw), ("pmap", pmap)]:
            if image is not None:
                ps_image = PanSegImage.from_napari_layer(image)
                ps_image.to_h5(filepath, key=name)

        log(f"State saved to {filepath}", thread="Save State")

    def load_state_from_disk(self, filepath: Path):
        """Loads a saved state from disk."""

        if not filepath.exists():
            log(f"File not found: {filepath}", thread="Load State")
            raise ValueError(f"File not found! {filepath}")

        viewer = napari.current_viewer()
        if viewer is None:
            raise ValueError("No napari viewer found")
        ps_segmentation = PanSegImage.from_h5(filepath, key="label")

        with h5py.File(filepath, "r") as f:
            if "mask" not in f:
                log("Corrected cells mask not found in file", thread="Load State")
                corrected_cells = set()
                if ps_segmentation.is_timeseries:
                    # Legacy file without a timepoint attribute: fall back
                    # to the displayed timepoint (or the first one) and a
                    # slice-sized empty mask. Canonical layouts put T first.
                    n_timepoints = ps_segmentation._data.shape[0]
                    if len(viewer.dims.current_step) >= 4:
                        fallback_timepoint = int(viewer.dims.current_step[0])
                    else:
                        fallback_timepoint = 0
                    timepoint = min(fallback_timepoint, n_timepoints - 1)
                    mask = np.zeros_like(ps_segmentation._data[timepoint])
                else:
                    mask = np.zeros_like(ps_segmentation._data)
                    timepoint = None
            else:
                corrected_cells = set(f["mask"].attrs["corrected_cells"])  # type: ignore
                mask: np.ndarray = f["mask"][...]  # type: ignore
                timepoint: int | None = f["mask"].attrs.get("timepoint", None)  # type: ignore

            for name in ["raw", "pmap"]:
                if name in f:
                    ps_image = PanSegImage.from_h5(filepath, key=name)
                    if ps_image.name not in [layer.name for layer in viewer.layers]:
                        ps_image_layer_tuple = ps_image.to_napari_layer_tuple()
                        viewer._add_layer_from_data(*ps_image_layer_tuple)
                    else:
                        log(
                            f"Layer {ps_image.name} already exists in viewer",
                            thread="Load State",
                        )

        # Create the segmentation layer
        if ps_segmentation.name in [layer.name for layer in viewer.layers]:
            viewer.layers.remove(ps_segmentation.name)  # pyright: ignore

        ps_image_layer_tuple = ps_segmentation.to_napari_layer_tuple()
        viewer._add_layer_from_data(*ps_image_layer_tuple)
        self.setup(ps_segmentation, timepoint=timepoint)

        self.update_layer(
            mask,
            self.corrected_layer_name,
            scale=self.helper_scale,
            units=self.helper_units,
            colormap=correct_cells_cmap,
            opacity=1,
        )
        with self._state_lock:
            self._state.corrected_cells = corrected_cells
        log(f"State loaded from {filepath}", thread="Load State")

    def _toggle_corrected_cell(self, cell_id: int):
        """Adds or removes the cell from the corrected set.

        Args:
            cell_id (int): The ID of the cell to toggle.
        """
        with self._state_lock:
            if cell_id in self._state.corrected_cells:
                self._state.corrected_cells.remove(cell_id)
            else:
                self._state.corrected_cells.add(cell_id)

    def _update_masks(self, cell_id: int):
        """Updates the corrected cells mask with the toggled cell.

        Args:
            cell_id (int): The ID of the cell to update.
        """
        id_mask = self.segmentation == cell_id

        corrected_mask = self.get_layer_data(self.corrected_layer_name)
        corrected_mask[id_mask] += 1
        corrected_mask[id_mask] %= 2
        self.update_layer(
            corrected_mask,
            self.corrected_layer_name,
            scale=self.helper_scale,
            units=self.helper_units,
        )

    def toggle_corrected_cell(self, cell_id: int):
        """Toggles a cell as corrected or not.

        Args:
            cell_id (int): The ID of the cell to toggle.
        """
        self._toggle_corrected_cell(cell_id)
        self._update_masks(cell_id)

    def update_layer(
        self,
        data: np.ndarray,
        layer_name: str,
        scale: tuple[float, ...],
        units: tuple[str | None, ...],
        **kwargs,
    ) -> None:
        """Updates a layer in the viewer with new data.

        Args:
            data: The new data to update the layer with.
            layer_name: The name of the layer to update.
            scale: scale of this layer
            units: units of this layer, used when the layer is created.
                Required: a layer without the segmentation units would
                collapse the viewer's shared units.
            kwargs: will be passed to `viewer.add_labels`.
                E.g. colormap, opacity, ..
        """
        viewer = napari.current_viewer()
        if viewer is None:
            raise RuntimeError("No viewer found")
        if layer_name in viewer.layers:
            viewer.layers[layer_name].data = data
            viewer.layers[layer_name].scale = scale  # type: ignore
            viewer.layers[layer_name].refresh()

        else:
            viewer.add_labels(data, name=layer_name, scale=scale, units=units, **kwargs)

    def update_after_proofreading(
        self,
        seg_slice: np.ndarray,
        region_slice: tuple[slice, ...],
        bbox: dict[int, list[list[int]]],
        session_token: ProofreadingSessionToken | None = None,
    ):
        """Updates the viewer after proofreading is completed.

        When ``session_token`` is supplied (as workers do), the exact session
        generation and bound layer object/id captured at worker spawn are
        validated before any state or pixel mutation.  A pending worker from a
        replaced session therefore cannot write into a new session's same-name
        replacement layer.  Without a token, the current layer binding is
        still identity-checked as before.

        For timeseries sessions only the session timepoint is written: every
        other timepoint of the layer is left byte-identical. The session
        timepoint is read at write-back time, which is safe because the
        widget refuses Timepoint changes while a worker is running.

        Args:
            seg_slice (np.ndarray): The segmentation slice to update.
            region_slice (tuple[slice, ...]): The region slice to update in the viewer.
            bbox (dict): The bounding box to update.
            session_token (ProofreadingSessionToken | None): Session binding
                captured when the worker was launched.
        """
        if session_token is not None:
            # Early validation outside the outer critical section.  It is
            # repeated under the session lock below so replacement/reset
            # interleaving between this check and the state/pixel mutation is
            # still rejected atomically.
            self._require_matching_session_token(session_token)
        with self._state_lock:
            if session_token is not None:
                layer = self._validate_session_token_locked(session_token)
                if layer is None:
                    # Legacy/mock handler state with no bound layer identity:
                    # resolve the live layer through the normal no-token check
                    # so the write-back still has a concrete layer.
                    layer = self._require_valid_seg_layer()
                self.bboxes.update(bbox)
            elif self._has_identity_binding():
                # Reject a stale pending write before even updating session
                # state.
                layer = self._require_valid_seg_layer()
                self.bboxes.update(bbox)
            else:
                # Legacy/uninitialized handler state (kept compatible with
                # tests that mock the handler state without a bound image
                # identity).
                self.bboxes.update(bbox)
                layer = self._require_valid_seg_layer()
            if self._state.timepoint is not None:
                index = (self._state.timepoint, *region_slice)
            else:
                index = region_slice
            layer.data[index] = seg_slice
        layer.refresh()


class Proofreading_Tab:
    def __init__(self):
        # Never assign this directly outside _set_busy: the flag doubles as
        # the Timepoint field's enabled state (see _set_busy).
        self.busy = False

        # Initialize the handler
        self.handler = ProofreadingHandler()

        # @@@@@ Layer selector @@@@@
        self.widget_layer_select = self.factory_layer_select()
        self.widget_layer_select.self.bind(self)

        # @@@@@ Proofreading widgets @@@@@
        self.widget_proofreading_initialisation = (
            self.factory_proofreading_initialisation()
        )
        self.widget_proofreading_initialisation.self.bind(self)

        self.widget_split_and_merge_from_scribbles = (
            self.factory_split_and_merge_from_scribbles()
        )
        self.widget_split_and_merge_from_scribbles.self.bind(self)

        self.widget_filter_segmentation = self.factory_filter_segmentation()
        self.widget_filter_segmentation.self.bind(self)

        self.widget_undo = self.factory_undo()
        self.widget_undo.self.bind(self)

        self.widget_redo = self.factory_redo()
        self.widget_redo.self.bind(self)

        self.widget_save_state = self.factory_save_state()
        self.widget_save_state.self.bind(self)

        self.widget_clean_scribble = self.factory_clean_scribble()
        self.widget_clean_scribble.self.bind(self)

        # @@@@@ Help Text @@@@@
        help_text = "<strong>Proofreading:</strong> Correct segmentation by interactively merging/splitting labels."
        self.help_text_container = Help_text()
        self.tab_help = self.help_text_container.get_doc_container(
            help_text,
            sub_url="chapters/panseg_interactive_napari/proofreading/",
        )

        # @@@@@ UI Elements @@@@@
        self.widget_label_split_merge = self.help_text_container.get_doc_container(
            text="<strong>INSTRUCTIONS:</strong><br>Mark labels by drawing onto the `Scribbles` layer"
            " in different colors.<br>Labels marked with <strong>the same color</strong>"
            " will be merged<br>Labels marked with <strong>different colors</strong> will be split.",
        )

        # The int input is the timepoint selector for timeseries segmentations:
        # moving it re-binds the session and moves the T slider (one-way).
        self.widget_timepoint_select = SpinBox(
            value=0,
            min=0,
            max=0,
            name="timepoint",
            label="Timepoint",
            tooltip="Proofreading is applied to the timepoint selected here only.\n"
            "The Scribbles and Correct Labels canvases persist across timepoint switches:\n"
            "marks from a processed timepoint are applied to the next one if you run\n"
            "Split/Merge before cleaning them. Use 'Clean scribbles' after switching timepoints.",
        )
        self.widget_timepoint_select.changed.connect(self._on_timepoint_changed)
        self.widget_timepoint_container = Container(
            widgets=[self.widget_timepoint_select], labels=True
        )

        self.widget_label_extraction = Label(
            value="Double click in move mode to select labels.\n"
            "Selected labels will be extracted to a new layer.",
        )

        self.widget_save_div = div("Save proofreading")

        # @@@@@ Container Setup @@@@@
        self.container = Container(
            widgets=[
                self.tab_help,
                self.widget_label_split_merge,
                self.widget_proofreading_initialisation,
                self.widget_timepoint_container,
                self.widget_split_and_merge_from_scribbles,
                self.widget_clean_scribble,
                self.widget_label_extraction,
                self.widget_filter_segmentation,
                self.widget_undo,
                self.widget_redo,
                self.widget_save_div,
                self.widget_save_state,
            ],
            labels=False,
        )

        # Hide all widgets initially
        self._hide_all_widgets()

        # Connect signals
        self.widget_proofreading_initialisation.mode.changed.connect(
            self._on_mode_changed
        )

    def _session_widgets(self) -> list:
        """Returns the widgets shown for every active proofreading session."""
        return [
            self.widget_label_split_merge,
            self.widget_split_and_merge_from_scribbles,
            self.widget_clean_scribble,
            self.widget_label_extraction,
            self.widget_filter_segmentation,
            self.widget_undo,
            self.widget_redo,
            self.widget_save_div,
            self.widget_save_state,
        ]

    def _timeseries_widgets(self) -> list:
        """Returns the widgets shown only for timeseries sessions."""
        return [self.widget_timepoint_container]

    def _hide_all_widgets(self):
        """Hide all widgets initially."""
        for widget in [*self._session_widgets(), *self._timeseries_widgets()]:
            widget.hide()

    def _show_all_widgets(self):
        """Show all widgets."""
        for widget in self._session_widgets():
            widget.show()

    def get_container(self):
        """Return the container widget."""
        return self.container

    @magic_factory(
        call_button=False,
        layer={
            "label": "Layer",
            "tooltip": "Select a layer to operate on.",
        },
    )
    def factory_layer_select(self, layer: Image):
        pass

    @magic_factory(
        call_button="Initialize Proofreading",
        mode={
            "label": "Mode",
            "choices": ["New", "Load from file"],
            "widget_type": "RadioButtons",
            "orientation": "horizontal",
        },
        segmentation={
            "label": "Segmentation",
            "tooltip": "The segmentation layer to proofread",
        },
        filepath={
            "label": "Resume from file",
            "mode": "r",
            "filter": "*.h5",
            "tooltip": "Load a previous proofreading state from a h5 file",
        },
        are_you_sure={"label": "I understand this resets everything", "visible": False},
    )
    def factory_proofreading_initialisation(
        self,
        mode: str = "New",
        segmentation: Labels | None = None,
        filepath: Path | None = None,
        are_you_sure: bool = False,
    ) -> None:
        """Initializes the proofreading widget.

        Args:
            segmentation (Labels): The segmentation layer.
            state (Path | None): Path to a previous state file (optional).
        """
        if mode == "New":
            if segmentation is None:
                log(
                    "No segmentation layer selected",
                    thread="Proofreading tool",
                    level="error",
                )
                return
            self._initialize_from_layer(segmentation, are_you_sure=are_you_sure)
        elif mode == "Load from file":
            if filepath is None:
                log("No state file selected", thread="Proofreading tool", level="error")
                return
            self._initialize_from_file(filepath, are_you_sure=are_you_sure)
            self.widget_save_state.filepath.value = filepath
        else:
            raise ValueError("Unknown mode")

        self._setup_proofreading_keybindings()

    def _initialize_from_layer(
        self, segmentation: Labels, are_you_sure: bool = False
    ) -> None:
        if segmentation.name.startswith(
            SCRIBBLES_LAYER_NAME
        ) or segmentation.name.startswith(
            CORRECTED_CELLS_LAYER_NAME
        ):  # Avoid re-initializing with proofreading helper layers
            log(
                "Scribble or corrected cells layer is not intended to be proofread, choose a segmentation",
                thread="Proofreading tool",
                level="error",
            )
            return

        if _is_streaming_readonly_layer(segmentation):
            from panseg.viewer_napari.streaming_display import display_guard

            guard = display_guard(segmentation)
            if guard is not None:
                guard.note_readonly_attempt("Proofreading")
            log(
                _STREAMING_LABELS_PROOFREAD_REASON,
                thread="Proofreading tool",
                level="error",
            )
            return

        if self.handler.active and not are_you_sure:
            log(
                "Proofreading is already initialized. Are you sure you want to reset everything?",
                thread="Proofreading tool",
                level="warning",
            )
            self.widget_proofreading_initialisation.are_you_sure.show()
            self.widget_proofreading_initialisation.call_button.text = (
                "I understand, please re-initialise!!"  # type: ignore
            )
            return

        ps_segmentation = PanSegImage.from_napari_layer(segmentation)
        if ps_segmentation.is_lazy:
            log(
                _STREAMING_LABELS_PROOFREAD_REASON,
                thread="Proofreading tool",
                level="error",
            )
            return
        timepoint = None
        if ps_segmentation.is_timeseries:
            # The int input defaults to the T slider position at initialisation.
            timepoint = self._displayed_timepoint()
            if timepoint is None or timepoint >= ps_segmentation.shape[0]:
                timepoint = 0
        self.handler.setup(ps_segmentation, timepoint=timepoint)

        # Hide help text
        self.tab_help.hide()
        self.widget_proofreading_initialisation.are_you_sure.value = False
        self.widget_proofreading_initialisation.are_you_sure.hide()
        self.widget_proofreading_initialisation.call_button.text = (
            "Re-initialize Proofreading"  # type: ignore
        )
        self._show_all_widgets()
        self._update_timepoint_widgets()
        log("Proofreading initialized", thread="Proofreading tool")

        # Update layer choices
        viewer = napari.current_viewer()
        if viewer is not None:
            # Avoid re-initializing with proofreading helper layers and
            # exclude read-only streaming Labels from proofreading.
            self.widget_proofreading_initialisation.segmentation.choices = [
                layer
                for layer in viewer.layers
                if not layer.name.startswith(SCRIBBLES_LAYER_NAME)
                and not layer.name.startswith(CORRECTED_CELLS_LAYER_NAME)
                and not _is_streaming_readonly_layer(layer)
            ]

    def _initialize_from_file(self, file: Path, are_you_sure: bool = False) -> None:
        if self.handler.active and not are_you_sure:
            log(
                "Proofreading is already initialized. Are you sure you want to reset everything?",
                thread="Proofreading tool",
                level="warning",
            )
            self.widget_proofreading_initialisation.are_you_sure.show()
            self.widget_proofreading_initialisation.call_button.text = (
                "I understand, please re-initialise!!"  # type: ignore
            )
            return

        self.handler.load_state_from_disk(file)

        # Hide help text
        self.tab_help.hide()
        self.widget_proofreading_initialisation.are_you_sure.value = False
        self.widget_proofreading_initialisation.are_you_sure.hide()
        self.widget_proofreading_initialisation.call_button.text = (
            "Re-initialize Proofreading"  # type: ignore
        )
        self._show_all_widgets()
        self._update_timepoint_widgets()
        log("Proofreading initialized", thread="Proofreading tool")

    def _displayed_timepoint(self, viewer: napari.Viewer | None = None) -> int | None:
        """Returns the timepoint currently displayed by the viewer's T slider."""
        if viewer is None:
            viewer = napari.current_viewer()
        if viewer is None:
            return None
        return int(viewer.dims.current_step[0])

    def _ensure_matching_timepoint(self, action: str) -> bool:
        """Returns True when the operation may run at the displayed timepoint.

        In a timeseries session the T slider may show a different timepoint
        than the session is bound to (the selector moves the slider one-way
        only). Applying the operation then would silently target the wrong
        cell, so it is refused with a log hint.
        """
        if not self.handler.is_timeseries:
            return True
        displayed = self._displayed_timepoint()
        if displayed == self.handler.timepoint:
            return True
        log(
            f"The displayed timepoint ({displayed}) does not match the session "
            f"timepoint ({self.handler.timepoint}). {action} was not applied: "
            f"set the Timepoint field to {displayed} or move the time slider back "
            f"to {self.handler.timepoint}.",
            thread="Proofreading tool",
            level="error",
        )
        return False

    def _update_timepoint_widgets(self) -> None:
        """Shows and binds the timepoint selector for timeseries sessions, hides it otherwise."""
        if self.handler.is_timeseries:
            self.widget_timepoint_select.max = self.handler.n_timepoints - 1
            self.widget_timepoint_select.value = self.handler.timepoint
            self.widget_timepoint_container.show()
            viewer = napari.current_viewer()
            if viewer is not None:
                viewer.dims.set_current_step(0, self.handler.timepoint)
        else:
            self.widget_timepoint_container.hide()

    def _set_busy(self, busy: bool) -> None:
        """Sets the busy flag and with it the availability of the Timepoint field.

        While a proofreading worker runs, the Timepoint field is disabled: a
        mid-flight re-bind would re-target the worker's write-back to another
        timepoint's slice.

        Args:
            busy (bool): True while a worker is running, False otherwise.
        """
        self.busy = busy
        self.widget_timepoint_select.enabled = not busy

    def _on_timepoint_changed(self, timepoint: int) -> None:
        """Re-binds the session to the selected timepoint and moves the T slider.

        The int input — not the T slider — is the timepoint selector: the
        slider follows the input (one-way).

        While a split/merge or label-extraction worker runs, the change is
        refused: the in-flight worker computes its result from the session's
        current timepoint and writes it back there when it completes, so
        re-binding now would land the result in the wrong timepoint's slice
        and discard the undo snapshot the worker pushed.

        Args:
            timepoint (int): The selected timepoint.
        """
        if not self.handler.active or not self.handler.is_timeseries:
            return
        if timepoint == self.handler.timepoint:
            return
        if self.busy:
            log(
                f"The proofreading tool is busy. The timepoint change to "
                f"{timepoint} was not applied: wait for the running worker to "
                f"finish before switching timepoints.",
                thread="Proofreading tool",
                level="error",
            )
            # Snap the field back so it keeps showing the session timepoint.
            self.widget_timepoint_select.value = self.handler.timepoint
            return
        self.handler.rebind(timepoint)
        viewer = napari.current_viewer()
        if viewer is not None:
            viewer.dims.set_current_step(0, timepoint)

    def _on_mode_changed(self, mode: str):
        if mode == "New":
            self.widget_proofreading_initialisation.segmentation.show()
            self.widget_proofreading_initialisation.filepath.hide()
        elif mode == "Load from file":
            self.widget_proofreading_initialisation.segmentation.hide()
            self.widget_proofreading_initialisation.filepath.show()

    @magic_factory(
        call_button=f"Split / Merge - < {DEFAULT_KEY_BINDING_PROOFREAD} >",
        image={
            "label": "Boundary image",
            "tooltip": "Probability map (prediction) or raw image of boundaries as reference",
        },
    )
    def factory_split_and_merge_from_scribbles(
        self,
        viewer: napari.Viewer,
        image: Image | None,
    ):
        """Splits or merges segments using scribbles as seeds for corrections.

        Args:
            image (Image): The probability map or raw image layer.
        """
        if not self.handler.active:
            if self.handler.invalidation_reason:
                log(
                    self.handler.invalidation_reason,
                    thread="Proofreading tool",
                    level="error",
                )
            else:
                log(
                    "Proofreading is not initialized. Run the initialization widget first.",
                    thread="Proofreading tool",
                )
            return

        if image is None:
            log(
                "Please select a boundary image first!",
                thread="Proofreading tool",
            )
            return

        if not self._ensure_matching_timepoint("Split/Merge"):
            return

        ps_image = PanSegImage.from_napari_layer(image)

        if ps_image.semantic_type == SemanticType.RAW:
            log(
                "Pmap/Image layer appears to be a raw image and not a boundary "
                "probability map. For the best proofreading results, try to use a "
                "boundaries probability layer (e.g. from the Run Prediction widget)",
                thread="Proofreading tool",
                level="warning",
            )

        if ps_image.is_multichannel:
            log(
                "Pmap/Image layer appears to be a multichannel image. "
                "Proofreading does not support multichannel images. ",
                thread="Proofreading tool",
                level="error",
            )

        # The session world is the slice: a timeseries boundary image is
        # restricted to the session timepoint so the unchanged 2D/3D
        # split/merge machinery runs on matching shapes.
        image_data = ps_image.get_data()
        if ps_image.is_timeseries:
            image_data = image_data[self.handler.timepoint]

        @thread_worker(progress=True)
        def func():
            try:
                if not self.handler.begin_proofreading_action(session_token):
                    return 2

                new_seg, region_slice, bboxes = split_merge_from_seeds(
                    self.handler.scribbles,
                    self.handler.segmentation,
                    image=image_data,
                    bboxes=self.handler.bboxes,
                    max_label=self.handler.max_label,
                    correct_labels=self.handler.corrected_cells,
                )

                self.handler.update_after_proofreading(
                    new_seg, region_slice, bboxes, session_token=session_token
                )
            except ProofreadingSessionInvalidatedError as error:
                log(str(error), thread="Proofreading tool", level="error")
                return 3

        def on_done(result):
            if result == 2:
                log("No scribbles found", thread="Proofreading tool")
            elif result != 3:
                log(
                    "Done splitting/merging!",
                    thread="filter_segmentation",
                    level="INFO",
                )
            self._set_busy(False)

        def on_error(err):
            log(
                "Error while splitting/merging!",
                thread="filter_segmentation",
                level="Warning",
            )
            self._set_busy(False)

        if self.busy:
            log("Busy! Try again later!", thread="filter_segmentation", level="Warning")
            return

        try:
            session_token = self.handler.session_token()
        except ProofreadingSessionInvalidatedError as error:
            log(str(error), thread="Proofreading tool", level="error")
            return

        self._set_busy(True)
        worker = func()  # type: ignore
        worker.returned.connect(on_done)
        worker.errored.connect(on_error)
        worker.start()
        return worker

    @magic_factory(call_button=f"Clean scribbles - < {DEFAULT_KEY_BINDING_CLEAN} >")
    def factory_clean_scribble(self, viewer: napari.Viewer):
        """Cleans the scribbles layer in the Napari viewer."""
        if not self.handler.active:
            log(
                "Proofreading widget not initialized. Run the proofreading widget tool once first",
                thread="Clean scribble",
            )
            return

        if self.handler.scribbles_layer_name not in viewer.layers:
            log(
                "Scribble Layer not defined. Run the proofreading widget tool once first",
                thread="Clean scribble",
            )
            return

        self.handler.reset_scribbles()

    @magic_factory(call_button="Extract Corrected labels")
    def factory_filter_segmentation(self):
        """Extracts corrected labels from the segmentation."""

        if not self.handler.active:
            log(
                "Proofreading widget not initialized. Run the proofreading widget tool once first",
                thread="Export correct labels",
                level="error",
            )
            raise ValueError(
                "Proofreading widget not initialized. Run the proofreading widget tool once first"
            )

        @thread_worker(progress=True)
        def func():
            try:
                self.handler._require_matching_session_token(session_token)
                filtered_seg = self.handler.segmentation.copy()
                filtered_seg[self.handler.corrected_cells_mask == 0] = 0

                properties = self.handler.seg_properties
                if self.handler.is_timeseries:
                    # A single-timepoint layer of the proofread timepoint's
                    # corrected cells, not a full-length timeseries.
                    new_name = (
                        f"{properties.name}_corrected_t{self.handler.timepoint:03d}"
                    )
                    new_layout = ImageLayout(
                        properties.image_layout.value.replace("T", "")
                    )
                else:
                    new_name = f"{properties.name}_corrected"
                    new_layout = properties.image_layout

                new_seg_properties = ImageProperties(
                    name=new_name,
                    semantic_type=SemanticType.SEGMENTATION,
                    voxel_size=properties.voxel_size,
                    image_layout=new_layout,
                    original_voxel_size=properties.original_voxel_size,
                )
                new_ps_seg = PanSegImage(filtered_seg, new_seg_properties)
                new_seg_layer_tuple = new_ps_seg.to_napari_layer_tuple()

                return new_seg_layer_tuple
            except ProofreadingSessionInvalidatedError as error:
                log(str(error), thread="filter_segmentation", level="error")
                return None

        def on_done(result):
            if result is None:
                self._set_busy(False)
                return
            try:
                self.handler._require_matching_session_token(session_token)
            except ProofreadingSessionInvalidatedError as error:
                log(str(error), thread="filter_segmentation", level="error")
                self._set_busy(False)
                return
            viewer = napari.current_viewer()
            if viewer is not None:
                viewer._add_layer_from_data(*result)
            self._set_busy(False)
            log(
                "Done extracting corrected labels",
                thread="filter_segmentation",
                level="INFO",
            )

        def on_error(err):
            log(
                "Error in filter segmentation",
                thread="filter_segmentation",
                level="WARNING",
            )
            self._set_busy(False)

        if self.busy:
            log("Busy! Try again later!", thread="filter_segmentation", level="Warning")
            return

        try:
            session_token = self.handler.session_token()
        except ProofreadingSessionInvalidatedError as error:
            log(str(error), thread="Proofreading tool", level="error")
            raise ValueError(str(error)) from error

        self._set_busy(True)
        worker = func()  # type: ignore
        worker.returned.connect(on_done)
        worker.errored.connect(on_error)
        worker.start()
        return worker

    @magic_factory(call_button="Undo Last Action")
    def factory_undo(self):
        """Undo the last proofreading action."""
        if not self.handler.active:
            log("Proofreading widget not initialized. Nothing to undo.", thread="Undo")
            return
        self.handler.undo()

    @magic_factory(call_button="Redo Last Action")
    def factory_redo(self):
        """Redo the last undone action."""
        if not self.handler.active:
            log("Proofreading widget not initialized. Nothing to redo.", thread="Redo")
            return
        self.handler.redo()

    @magic_factory(
        call_button="Save current proofreading snapshot",
        filepath={
            "label": "File path",
            "mode": "w",
            "filter": "*.h5",
            "tooltip": "Save as h5 file",
        },
        raw={
            "label": "Raw image",
            "tooltip": "Optional raw image for reference",
        },
        pmap={
            "label": "Probability map",
            "tooltip": "Optional probability map for reference",
        },
    )
    def factory_save_state(
        self,
        filepath: Path = Path.home(),
        raw: Image | None = None,
        pmap: Image | None = None,
    ):
        """Saves the current proofreading state to disk.

        Args:
            filepath (str): The filepath to save the state to.

        """
        self.handler.save_state_to_disk(filepath, raw=raw, pmap=pmap)

    def _setup_proofreading_keybindings(self):
        """Sets up keybindings for the proofreading tool in Napari."""
        viewer = napari.current_viewer()
        if viewer is None:
            return

        @viewer.bind_key(DEFAULT_KEY_BINDING_PROOFREAD, overwrite=True)
        def _widget_split_and_merge_from_scribbles(_viewer: napari.Viewer):
            self.widget_split_and_merge_from_scribbles(viewer=_viewer)  # type: ignore

        @viewer.bind_key(DEFAULT_KEY_BINDING_CLEAN, overwrite=True)
        def _widget_clean_scribble(_viewer: napari.Viewer):
            self.widget_clean_scribble(viewer=_viewer)

        def _add_label_to_corrected(_viewer: napari.Viewer, event):
            # Maybe it would be better to run this callback only if the layer is active
            # if _viewer.layers.selection.active.name == CORRECTED_CELLS_LAYER_NAME:
            if self.handler.corrected_layer_name in _viewer.layers:
                self._widget_add_label_to_corrected(
                    viewer=viewer, position=event.position
                )

        viewer.mouse_double_click_callbacks.pop()
        viewer.mouse_double_click_callbacks.append(_add_label_to_corrected)

    def _widget_add_label_to_corrected(
        self, viewer: napari.Viewer, position: tuple[int, ...]
    ):
        """Adds or removes a label at a given position to/from the corrected cells.

        For timeseries sessions the operation is refused when the displayed
        timepoint diverges from the session timepoint.
        Args:
            position (tuple[int, ...]): The position of the cell in the viewer.
        """
        if self.handler.corrected_layer_name not in viewer.layers:
            raise ValueError("Corrected cells layer not found in viewer")

        if not self._ensure_matching_timepoint("The cell marking"):
            return
        if self.handler.is_timeseries:
            # The event position spans (t, z, y, x); the handler world is the
            # (z, y, x) slice, so the timepoint component is dropped and the
            # helper scale (without the time entry) rasterizes it.
            raster_position = [
                int(p / s)
                for p, s in zip(position[1:], self.handler.helper_scale, strict=True)
            ]
        else:
            raster_position = [
                int(p / s) for p, s in zip(position, self.handler.scale, strict=True)
            ]
        cell_id = self.handler.segmentation[*raster_position]
        self.handler.toggle_corrected_cell(cell_id)

    def update_layer_selection(self, event):
        """Updates layer drop-down menus"""
        logger.debug(
            f"Updating segmentation layer selection: {event.value}, {event.type}"
        )
        raws = get_layers(SemanticType.RAW)
        predictions = get_layers(SemanticType.PREDICTION)
        segmentations = [
            layer
            for layer in get_layers(SemanticType.SEGMENTATION)
            if not _is_streaming_readonly_layer(layer)
        ]

        self.widget_proofreading_initialisation.segmentation.choices = segmentations
        self.widget_save_state.raw.choices = raws
        self.widget_save_state.pmap.choices = raws + predictions
        self.widget_split_and_merge_from_scribbles.image.choices = raws + predictions

        # Set values to inserted (read-only streaming Labels are excluded)
        if (
            event.type == "inserted"
            and not _is_streaming_readonly_layer(event.value)
            and event.value._metadata.get("semantic_type", None)
            == SemanticType.SEGMENTATION
        ):
            self.widget_proofreading_initialisation.segmentation.value = event.value
