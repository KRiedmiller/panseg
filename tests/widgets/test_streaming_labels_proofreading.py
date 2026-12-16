"""Ticket 35: read-only streaming Labels and proofreading safety.

Tiny read-counting lazy Labels fixtures with a deliberately low host-memory
allowance verify read-only publication, proofreading exclusion, session
identity checks, same-name replacement and stale-write rejection without
reading pixels.  Eager Labels keep their existing editing and proofreading.
"""

from __future__ import annotations

import copy
import gc
import threading
import weakref

import dask.array as da
import napari
import numpy as np
import pytest
from napari.layers import Image, Labels

from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
)
from panseg.core.lifetime import ResourceOwner
from panseg.core.streaming import streaming_mode
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.dataprocessing_tasks import set_voxel_size_task
from panseg.viewer_napari.streaming_display import (
    ReadOnlyStreamingLayerError,
    blocked_reason,
    display_guard,
    is_guarded_streaming_layer,
    is_readonly_streaming_layer,
    is_view_blocked,
    publish_guarded_layer,
)
from panseg.viewer_napari.widgets import utils
from panseg.viewer_napari.widgets.output import Output_Tab
from panseg.viewer_napari.widgets.proofreading import (
    CORRECTED_CELLS_LAYER_NAME,
    SCRIBBLES_LAYER_NAME,
    Proofreading_Tab,
    ProofreadingHandler,
    ProofreadingSessionInvalidatedError,
    ProofreadingSessionToken,
)
from tests.streaming.lazy_source import SliceLoggedSource


@pytest.fixture(autouse=True)
def _clean_cache():
    from napari.utils._dask_utils import _DASK_CACHE

    before = int(_DASK_CACHE.cache.available_bytes)
    yield
    _DASK_CACHE.cache.resize(before)


@pytest.fixture
def viewer(make_napari_viewer):
    return make_napari_viewer()


def _properties(name: str) -> ImageProperties:
    voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    return ImageProperties(
        name=name,
        semantic_type=SemanticType.SEGMENTATION,
        voxel_size=voxel_size,
        image_layout=ImageLayout("ZYX"),
        original_voxel_size=voxel_size,
    )


def make_lazy_labels(
    data: np.ndarray,
    *,
    name: str = "lazy_labels",
    chunks=(1, 2, 2),
) -> tuple[PanSegImage, SliceLoggedSource]:
    data = np.asarray(data)
    if data.dtype.kind not in "iu":
        data = data.astype(np.uint16)
    source = SliceLoggedSource(data)
    array = source.to_dask(chunks=chunks)
    return PanSegImage(array, _properties(name)), source


def make_eager_labels(
    data: np.ndarray,
    *,
    name: str = "eager_labels",
) -> PanSegImage:
    data = np.asarray(data)
    if data.dtype.kind not in "iu":
        data = data.astype(np.uint16)
    return PanSegImage(data, _properties(name))


def _full_region_slice(shape: tuple[int, ...]) -> tuple[slice, ...]:
    return tuple(slice(0, size) for size in shape)


def _pump_until(stop_func, timeout: float = 10.0) -> None:
    import time

    from napari.qt import get_qapp

    deadline = time.monotonic() + timeout
    while not stop_func():
        if time.monotonic() > deadline:
            raise TimeoutError(f"condition not met within {timeout:.0f}s")
        get_qapp().processEvents()
        time.sleep(0.01)


def test_streaming_labels_published_read_only_and_edit_attempts_read_nothing(
    viewer, low_budget
):
    low_budget(400)
    data = np.zeros((3, 4, 4), dtype=np.uint16)
    data[1] = 3
    image, source = make_lazy_labels(data, name="readonly_seg")
    layer = publish_guarded_layer(viewer, image)

    assert isinstance(layer, Labels)
    assert not isinstance(layer, Image)
    assert layer.editable is False
    assert is_readonly_streaming_layer(layer)
    assert is_guarded_streaming_layer(layer)
    assert layer.metadata["id"] == image.id
    assert "read-only" in layer.help.lower()
    assert "read-only" in layer.status.lower()
    assert source.request_count > 0
    assert layer._slice.empty is False

    source.reset()
    edit_attempts = [
        lambda: layer.paint((1, 2, 2), 5),
        lambda: layer.fill((1, 2, 2), 5),
        lambda: layer.paint_polygon([(1, 2), (1, 2), (2, 2), (2, 2)], 5),
        lambda: layer.data_setitem(
            (
                np.array([1]),
                np.array([2]),
                np.array([2]),
            ),
            5,
            refresh=False,
        ),
        lambda: layer.undo(),
        lambda: layer.redo(),
    ]
    # Raw lazy-array item assignment is rejected too.
    with pytest.raises(ReadOnlyStreamingLayerError, match="read-only"):
        layer.data[1, 2, 2] = 5
    assert source.request_count == 0
    with pytest.raises(ReadOnlyStreamingLayerError, match="read-only"):
        layer.data[1:2, 0:4, 0:4] = 7
    assert source.request_count == 0
    for attempt in edit_attempts:
        with pytest.raises(ReadOnlyStreamingLayerError, match="read-only"):
            attempt()
    assert source.request_count == 0
    assert layer.editable is False
    assert "read-only" in layer.help.lower()
    assert "read-only" in layer.status.lower()

    # Even explicit writes to napari's read-only flag cannot make it writable.
    layer.editable = True
    assert layer.editable is False
    layer._reset_editable()
    assert layer.editable is False
    # A denied/placeholder response or response update must also keep it
    # non-editable.
    layer._editable = True
    guard = display_guard(layer)
    assert guard is not None
    guard.enforce_readonly()
    assert layer.editable is False
    assert source.request_count == 0


def test_streaming_labels_reject_whole_array_and_direct_data_replacement(
    viewer, low_budget
):
    low_budget(400)
    data = np.zeros((3, 4, 4), dtype=np.uint16)
    data[1] = 3
    image, source = make_lazy_labels(data, name="whole_array_guard")
    layer = publish_guarded_layer(viewer, image)
    source.reset()

    original = layer.data
    assert layer._data is original
    eager_replacement = np.ones_like(data)
    dask_replacement = da.ones(data.shape, chunks=(1, 2, 2), dtype=data.dtype)
    replacements = (eager_replacement, dask_replacement)

    for replacement in replacements:
        with pytest.raises(ReadOnlyStreamingLayerError, match="read-only"):
            layer.data = replacement
        assert layer.data is original
        assert layer._data is original
        assert layer._data_raw is original
    for replacement in replacements:
        with pytest.raises(ReadOnlyStreamingLayerError, match="read-only"):
            layer._data = replacement
        assert layer.data is original
        assert layer._data is original

    # Raw item assignment through the held data remains rejected after all
    # replacement attempts, even with a same-shape array.
    with pytest.raises(ReadOnlyStreamingLayerError, match="read-only"):
        layer._data[1, 2, 2] = 5
    with pytest.raises(ReadOnlyStreamingLayerError, match="read-only"):
        layer.data[1, 2, 2] = 5
    with pytest.raises(ReadOnlyStreamingLayerError, match="read-only"):
        layer.fill((1, 2, 2), 5)

    assert source.request_count == 0
    assert layer.editable is False
    assert is_readonly_streaming_layer(layer)
    assert display_guard(layer) is not None
    assert layer.metadata["id"] == image.id
    assert layer in viewer.layers


def test_streaming_bool_labels_remain_read_only_after_int_conversion(
    viewer, low_budget
):
    low_budget(400)
    bool_data = np.zeros((3, 4, 4), dtype=bool)
    bool_data[1, 0:2, 0:2] = True
    source = SliceLoggedSource(bool_data)
    image = PanSegImage(source.to_dask(chunks=(1, 2, 2)), _properties("bool_ro_labels"))
    layer = publish_guarded_layer(viewer, image)
    source.reset()

    # Labels converts bool to integer data; the lazy wrapper must survive it.
    assert layer.data.dtype == np.dtype(np.uint8)
    assert is_readonly_streaming_layer(layer)
    with pytest.raises(ReadOnlyStreamingLayerError, match="read-only"):
        layer.data[1, 0, 0] = 0
    with pytest.raises(ReadOnlyStreamingLayerError, match="read-only"):
        layer._data[1, 0, 0] = 0
    with pytest.raises(ReadOnlyStreamingLayerError, match="read-only"):
        layer.data = np.zeros((3, 4, 4), dtype=np.uint8)
    assert source.request_count == 0
    assert layer.editable is False


def test_denied_streaming_labels_stay_read_only_with_zero_reads(viewer, low_budget):
    low_budget(10)
    data = np.zeros((3, 4, 4), dtype=np.uint16)
    image, source = make_lazy_labels(data, name="denied_seg")
    layer = publish_guarded_layer(viewer, image)

    assert source.request_count == 0
    assert layer in viewer.layers
    assert isinstance(layer, Labels)
    assert is_view_blocked(layer)
    assert blocked_reason(layer) is not None
    assert layer._slice.empty is True
    assert layer.editable is False
    assert is_readonly_streaming_layer(layer)
    assert "Streaming display blocked:" in layer.help
    assert "read-only" in layer.help.lower()

    with pytest.raises(ReadOnlyStreamingLayerError, match="read-only"):
        layer.paint((1, 2, 2), 5)
    assert source.request_count == 0
    assert layer.editable is False
    assert is_view_blocked(layer)

    # The denied placeholder cannot become writable through napari's editable
    # or data-reset paths.
    layer.editable = True
    assert layer.editable is False
    layer._reset_editable()
    assert layer.editable is False

    # Navigate back to an admitted view: it renders within budget and stays
    # read-only.
    low_budget(400)
    layer.set_view_slice()
    assert not is_view_blocked(layer)
    assert layer._slice.empty is False
    assert source.request_count > 0
    assert layer.editable is False
    assert "Streaming display blocked:" not in layer.help
    assert "read-only" in layer.help.lower()
    with pytest.raises(ReadOnlyStreamingLayerError, match="read-only"):
        layer.paint((1, 2, 2), 5)
    assert layer.editable is False


def test_streaming_labels_excluded_from_proofreading_without_reads(
    viewer, low_budget, mocker
):
    low_budget(400)
    data = np.zeros((3, 4, 4), dtype=np.uint16)
    data[1, 1:2, 1:2] = 1
    image, source = make_lazy_labels(data, name="proofread_excluded")
    layer = publish_guarded_layer(viewer, image)
    source.reset()

    tab = Proofreading_Tab()
    mock_log = mocker.patch("panseg.viewer_napari.widgets.proofreading.log")

    tab._initialize_from_layer(layer)

    assert not tab.handler.active
    assert source.request_count == 0
    assert layer in viewer.layers
    assert layer.editable is False
    assert "read-only" in layer.status.lower()
    assert SCRIBBLES_LAYER_NAME not in viewer.layers
    assert CORRECTED_CELLS_LAYER_NAME not in viewer.layers
    assert "read-only" in mock_log.call_args.args[0].lower()
    assert "proofread" in mock_log.call_args.args[0].lower()

    # Directly setting up a session on the lazy/streaming image is refused too.
    handler = ProofreadingHandler()
    with pytest.raises(ValueError, match="read-only"):
        handler.setup(PanSegImage.from_napari_layer(layer))
    assert not handler.active
    assert source.request_count == 0

    # Read-only streaming labels are not offered in the proofreading choices.
    eager_image = make_eager_labels(
        np.zeros((3, 4, 4), dtype=np.uint16), name="eager_candidate"
    )
    utils.add_ps_image_to_viewer(eager_image, replace=False, streaming=False)
    eager_layer = viewer.layers["eager_candidate"]
    event = type("Event", (), {"value": eager_layer, "type": "inserted"})()
    tab.update_layer_selection(event)
    choices = tab.widget_proofreading_initialisation.segmentation.choices
    assert eager_layer in choices
    assert layer not in choices

    # Inserting a read-only streaming Labels layer must not auto-select it.
    marker = event.value
    streaming_event = type("Event", (), {"value": layer, "type": "inserted"})()
    tab.update_layer_selection(streaming_event)
    assert tab.widget_proofreading_initialisation.segmentation.value is not layer
    assert tab.widget_proofreading_initialisation.segmentation.value is marker


def test_readonly_streaming_labels_remain_selectable_exportable_and_taskable(
    viewer, low_budget, tmp_path
):
    low_budget(400)
    data = np.zeros((3, 4, 4), dtype=np.uint16)
    data[1] = 2
    image, source = make_lazy_labels(data, name="exportable_seg")
    layer = publish_guarded_layer(viewer, image)
    source.reset()

    # Selection through PanSeg's layer bridge keeps the lazy data and identity.
    restored = PanSegImage.from_napari_layer(layer)
    assert restored.is_lazy
    assert restored.id == image.id
    assert restored.semantic_type == SemanticType.SEGMENTATION
    assert is_readonly_streaming_layer(layer)

    # PanSeg tasks still accept the streaming label image.
    with streaming_mode(True):
        updated = set_voxel_size_task(image=restored, voxel_size=(2.0, 2.0, 2.0))
    assert updated.is_lazy
    assert updated.voxel_size.voxels_size == (2.0, 2.0, 2.0)
    assert layer in viewer.layers
    assert layer.editable is False

    # PanSeg's Export path accepts the read-only streaming Labels layer,
    # entering streaming mode even without an outer streaming context.
    output_tab = Output_Tab()
    output_tab.widget_export_image.n_channels.value = 1
    output_tab.widget_export_image(
        image=layer,
        directory=tmp_path,
        name_pattern="readonly_labels_export",
        export_format="h5",
        key="label",
        scale_to_origin=False,
        data_type="uint16",
    )
    assert (tmp_path / "readonly_labels_export.h5").exists()
    assert layer in viewer.layers
    assert layer.editable is False
    assert is_readonly_streaming_layer(layer)


def test_readonly_streaming_labels_layer_type_tuple_and_copy(viewer, low_budget):
    low_budget(400)
    data = np.zeros((3, 4, 4), dtype=np.uint16)
    data[1] = 3
    image, source = make_lazy_labels(data, name="copyable_seg")
    layer = publish_guarded_layer(viewer, image)
    source.reset()
    original_data = layer.data

    # Layer-type dispatch sees an ordinary Labels layer, not the private
    # subclass name.
    tuple_data, tuple_meta, layer_type = layer.as_layer_data_tuple()
    assert layer_type == "labels"
    assert layer._type_string == "labels"
    assert tuple_data is original_data
    assert tuple_meta["name"] == "copyable_seg"

    # copy.copy works and the copy stays read-only without reading pixels or
    # disturbing the original guarded layer.
    copied = copy.copy(layer)
    assert copied is not layer
    assert isinstance(copied, Labels)
    assert copied.as_layer_data_tuple()[2] == "labels"
    assert copied.editable is False
    assert copied.visible is False
    assert is_readonly_streaming_layer(copied)
    assert source.request_count == 0
    with pytest.raises(ReadOnlyStreamingLayerError, match="read-only"):
        copied.data[1, 2, 2] = 5
    with pytest.raises(ReadOnlyStreamingLayerError, match="read-only"):
        copied.data = np.ones_like(data)
    assert source.request_count == 0

    assert layer in viewer.layers
    assert layer.data is original_data
    assert layer.editable is False
    assert is_readonly_streaming_layer(layer)
    assert display_guard(layer) is not None
    viewer.layers.selection.active = layer
    assert viewer.layers.selection.active is layer
    with pytest.raises(ReadOnlyStreamingLayerError, match="read-only"):
        layer.data[1, 2, 2] = 5
    assert source.request_count == 0


def test_async_streaming_labels_help_sync_on_main_thread_only(
    viewer, qtbot, low_budget
):
    from napari.settings import get_settings

    settings = get_settings()
    previous_async = settings.experimental.async_
    low_budget(400)
    image, source = make_lazy_labels(
        np.zeros((3, 4, 4), dtype=np.uint16),
        name="async_readonly_labels",
        chunks=(1, 2, 2),
    )
    settings.experimental.async_ = True
    guard = None
    try:
        layer = publish_guarded_layer(viewer, image)
        guard = display_guard(layer)
        assert guard is not None
        main_thread = threading.current_thread().name
        help_threads: list[str] = []
        layer.events.help.connect(
            lambda *_args: help_threads.append(threading.current_thread().name)
        )

        qtbot.waitUntil(
            lambda: (
                guard.admitted_count >= 1
                and not is_view_blocked(layer)
                and layer._slice.empty is False
            ),
            timeout=5000,
        )
        assert "read-only" in layer.help.lower()

        # Denied async request: zero reads, combined blocked + read-only help,
        # and no off-thread help mutation.
        low_budget(10)
        count_before_deny = source.request_count
        denied_before = guard.denied_count
        viewer.dims.point = (1.0, 2.0, 2.0)
        qtbot.waitUntil(
            lambda: (
                guard.denied_count >= denied_before + 1
                and is_view_blocked(layer)
                and layer._slice.empty is True
                and "Streaming display blocked:" in layer.help
                and "read-only" in layer.help.lower()
            ),
            timeout=5000,
        )
        assert source.request_count == count_before_deny

        # Admitted async recovery: blocked notice clears, read-only remains.
        low_budget(400)
        admitted_after_deny = guard.admitted_count
        viewer.dims.point = (0.0, 2.0, 2.0)
        qtbot.waitUntil(
            lambda: (
                guard.admitted_count >= admitted_after_deny + 1
                and not is_view_blocked(layer)
                and layer._slice.empty is False
                and "Streaming display blocked:" not in layer.help
                and "read-only" in layer.help.lower()
            ),
            timeout=5000,
        )
        viewer._layer_slicer.wait_until_idle(timeout=5)
        assert help_threads
        assert all(thread == main_thread for thread in help_threads)
        assert layer.editable is False
    finally:
        viewer._layer_slicer.wait_until_idle(timeout=5)
        settings.experimental.async_ = previous_async
        if guard is None:
            guard = (
                display_guard(viewer.layers["async_readonly_labels"])
                if "async_readonly_labels" in viewer.layers
                else None
            )
        if guard is not None:
            guard.retire()
        image.release_runtime_resources()


def test_eager_labels_keep_editing_display_and_proofreading(viewer):
    data = np.zeros((3, 4, 4), dtype=np.uint16)
    data[1, 0:2, 0:2] = 1
    eager = make_eager_labels(data, name="eager_seg")
    utils.add_ps_image_to_viewer(eager, replace=False, streaming=False)
    layer = viewer.layers["eager_seg"]
    assert isinstance(layer, Labels)
    assert layer.editable is True
    assert not is_guarded_streaming_layer(layer)
    assert not is_readonly_streaming_layer(layer)

    # Ordinary editing remains available.
    layer.paint((1, 3, 3), 4)
    assert layer.data[1, 3, 3] == 4

    tab = Proofreading_Tab()
    tab._initialize_from_layer(layer)
    assert tab.handler.active
    assert tab.handler.seg_layer_name == "eager_seg"
    assert SCRIBBLES_LAYER_NAME in viewer.layers
    assert CORRECTED_CELLS_LAYER_NAME in viewer.layers

    edited = tab.handler.segmentation.copy()
    edited[0:2, 0:2, 0:2] = 7
    tab.handler.update_after_proofreading(edited, _full_region_slice(edited.shape), {})
    np.testing.assert_array_equal(layer.data, edited)
    assert layer.editable is True
    assert not is_guarded_streaming_layer(layer)


def test_proofreading_session_invalidated_by_same_name_streaming_replacement(
    viewer, low_budget
):
    low_budget(400)
    old_eager = make_eager_labels(
        np.zeros((3, 4, 4), dtype=np.uint16), name="shared_seg"
    )
    utils.add_ps_image_to_viewer(old_eager, replace=False, streaming=False)
    old_layer = viewer.layers["shared_seg"]
    handler = ProofreadingHandler()
    handler.setup(PanSegImage.from_napari_layer(old_layer))
    assert handler.active

    new_data = np.zeros((3, 4, 4), dtype=np.uint16)
    new_data[1] = 5
    new_image, source = make_lazy_labels(new_data, name="shared_seg")
    new_layer = publish_guarded_layer(viewer, new_image, replace=True)
    source.reset()

    assert new_layer in viewer.layers
    assert old_layer not in viewer.layers
    assert viewer.layers["shared_seg"] is new_layer
    assert sum(1 for lyr in viewer.layers if lyr.name == "shared_seg") == 1
    assert new_layer.metadata["id"] == new_image.id
    assert new_layer.editable is False
    assert is_readonly_streaming_layer(new_layer)
    assert not handler.active
    assert handler.invalidation_reason is not None

    edited = np.full((4, 4), 9, dtype=np.uint16)
    with pytest.raises(ProofreadingSessionInvalidatedError, match="stale"):
        handler.update_after_proofreading(edited, _full_region_slice(edited.shape), {})
    assert source.request_count == 0
    assert new_layer in viewer.layers
    assert viewer.layers["shared_seg"] is new_layer

    with pytest.raises(ProofreadingSessionInvalidatedError):
        handler.segmentation
    with pytest.raises(ProofreadingSessionInvalidatedError):
        handler._write_segmentation(edited)
    assert source.request_count == 0
    assert new_layer in viewer.layers
    assert new_layer.editable is False
    assert is_readonly_streaming_layer(new_layer)
    assert display_guard(new_layer) is not None


def test_proofreading_session_invalidated_by_same_name_eager_replacement(viewer):
    old_eager = make_eager_labels(
        np.zeros((3, 4, 4), dtype=np.uint16), name="eager_shared"
    )
    utils.add_ps_image_to_viewer(old_eager, replace=False, streaming=False)
    old_layer = viewer.layers["eager_shared"]
    handler = ProofreadingHandler()
    handler.setup(PanSegImage.from_napari_layer(old_layer))
    assert handler.active

    new_data = np.zeros((3, 4, 4), dtype=np.uint16)
    new_data[1] = 6
    new_eager = make_eager_labels(new_data, name="eager_shared")
    utils.add_ps_image_to_viewer(new_eager, replace=True, streaming=False)
    new_layer = viewer.layers["eager_shared"]
    assert new_layer is not old_layer
    assert new_layer.editable is True

    assert not handler.active
    edited = np.full((4, 4), 11, dtype=np.uint16)
    with pytest.raises(ProofreadingSessionInvalidatedError):
        handler.update_after_proofreading(edited, _full_region_slice(edited.shape), {})
    assert new_layer in viewer.layers
    assert np.all(new_layer.data[1] == 6)
    assert new_layer.editable is True


def test_stale_pending_worker_token_rejected_after_new_session_on_replacement(
    viewer,
):
    old_eager = make_eager_labels(
        np.zeros((3, 4, 4), dtype=np.uint16), name="token_shared"
    )
    utils.add_ps_image_to_viewer(old_eager, replace=False, streaming=False)
    old_layer = viewer.layers["token_shared"]
    handler = ProofreadingHandler()
    handler.setup(PanSegImage.from_napari_layer(old_layer))
    old_token = handler.session_token()

    new_data = np.zeros((3, 4, 4), dtype=np.uint16)
    new_data[1] = 6
    new_eager = make_eager_labels(new_data, name="token_shared")
    utils.add_ps_image_to_viewer(new_eager, replace=True, streaming=False)
    new_layer = viewer.layers["token_shared"]
    assert new_layer is not old_layer

    # A new proofreading session is initialized on the same-name replacement
    # before the old worker's pending write returns.
    handler.setup(PanSegImage.from_napari_layer(new_layer))
    assert handler.active
    stable_data = new_layer.data.copy()
    stable_bboxes = {
        key: [boxes[0].copy(), boxes[1].copy()] for key, boxes in handler.bboxes.items()
    }

    edited = np.full((4, 4), 9, dtype=np.uint16)
    stale_bbox = {999: [[0, 0, 0, 1, 1, 1]]}
    with pytest.raises(ProofreadingSessionInvalidatedError, match="stale"):
        handler.update_after_proofreading(
            edited,
            _full_region_slice(edited.shape),
            stale_bbox,
            session_token=old_token,
        )

    # The stale worker neither writes the replacement nor mutates the new
    # session's bboxes, and the new session stays active.
    assert handler.active
    np.testing.assert_array_equal(new_layer.data, stable_data)
    assert handler.bboxes.keys() == stable_bboxes.keys()
    for key, boxes in stable_bboxes.items():
        np.testing.assert_array_equal(handler.bboxes[key][0], boxes[0])
        np.testing.assert_array_equal(handler.bboxes[key][1], boxes[1])
    assert 999 not in handler.bboxes


def test_pending_split_merge_worker_cannot_write_after_new_session_on_replacement(
    viewer, mocker
):
    old_eager = make_eager_labels(
        np.zeros((3, 4, 4), dtype=np.uint16), name="pending_worker_shared"
    )
    utils.add_ps_image_to_viewer(old_eager, replace=False, streaming=False)
    old_layer = viewer.layers["pending_worker_shared"]
    tab = Proofreading_Tab()
    tab._initialize_from_layer(old_layer)
    assert tab.handler.active
    scrub_shape = tab.handler.segmentation.shape
    scribbles = viewer.layers[SCRIBBLES_LAYER_NAME]
    scribbles.data[0, 0, 0] = 1

    stale_edited = old_layer.data.copy()
    stale_edited[1] = 9
    stale_bbox = {777: [[0, 0, 0, 1, 1, 1]]}
    reached, release = threading.Event(), threading.Event()

    def blocked_split_merge(*_args, **_kwargs):
        reached.set()
        assert release.wait(timeout=30)
        return stale_edited, _full_region_slice(scrub_shape[1:]), stale_bbox

    mocker.patch(
        "panseg.viewer_napari.widgets.proofreading.split_merge_from_seeds",
        side_effect=blocked_split_merge,
    )
    worker = tab.widget_split_and_merge_from_scribbles(viewer=viewer, image=old_layer)
    assert worker is not None
    assert tab.busy
    try:
        assert reached.wait(timeout=10)

        new_data = np.zeros((3, 4, 4), dtype=np.uint16)
        new_data[1] = 6
        new_eager = make_eager_labels(new_data, name="pending_worker_shared")
        utils.add_ps_image_to_viewer(new_eager, replace=True, streaming=False)
        new_layer = viewer.layers["pending_worker_shared"]
        assert new_layer is not old_layer

        # Start a new proofreading session on the replacement while the old
        # worker is still pending inside split_merge_from_seeds.
        tab._initialize_from_layer(new_layer)
        assert tab.handler.active
        stable_data = new_layer.data.copy()
        stable_bboxes = {
            key: [boxes[0].copy(), boxes[1].copy()]
            for key, boxes in tab.handler.bboxes.items()
        }

        release.set()
        _pump_until(lambda: not tab.busy)

        # The old worker's write-back is rejected: the replacement and the new
        # session's bboxes are untouched, and the new session stays active.
        assert tab.handler.active
        np.testing.assert_array_equal(new_layer.data, stable_data)
        assert tab.handler.bboxes.keys() == stable_bboxes.keys()
        for key, boxes in stable_bboxes.items():
            np.testing.assert_array_equal(tab.handler.bboxes[key][0], boxes[0])
            np.testing.assert_array_equal(tab.handler.bboxes[key][1], boxes[1])
        assert 777 not in tab.handler.bboxes
    finally:
        release.set()
        if worker.is_running:
            _pump_until(lambda: not worker.is_running, timeout=30)


def test_update_after_proofreading_token_path_falls_back_to_valid_layer(viewer):
    eager = make_eager_labels(
        np.zeros((3, 4, 4), dtype=np.uint16), name="legacy_token_seg"
    )
    utils.add_ps_image_to_viewer(eager, replace=False, streaming=False)
    layer = viewer.layers["legacy_token_seg"]

    # Legacy/unbound session state: active with a layer name but no bound
    # image id or layer reference, as left by older handler state/mocks.
    handler = ProofreadingHandler()
    handler._state.active = True
    handler._state.current_seg_layer_name = "legacy_token_seg"
    handler._state.bboxes = {}
    token = handler.session_token()
    assert token.layer_ref is None
    assert token.image_id is None

    edited = layer.data.copy()
    edited[1] = 7
    bbox = {5: [[0, 0, 0, 1, 1, 1]]}
    handler.update_after_proofreading(
        edited,
        _full_region_slice(edited.shape),
        bbox,
        session_token=token,
    )

    np.testing.assert_array_equal(layer.data, edited)
    assert 5 in handler.bboxes
    assert handler.active


def test_dead_weakref_session_token_rejected_without_state_mutation(viewer, low_budget):
    low_budget(400)
    old_eager = make_eager_labels(
        np.zeros((3, 4, 4), dtype=np.uint16), name="dead_ref_shared"
    )
    utils.add_ps_image_to_viewer(old_eager, replace=False, streaming=False)
    old_layer = viewer.layers["dead_ref_shared"]
    handler = ProofreadingHandler()
    handler.setup(PanSegImage.from_napari_layer(old_layer))
    token = handler.session_token()

    class _Target:
        pass

    target = _Target()
    dead_ref = weakref.ref(target)
    del target
    gc.collect()
    assert dead_ref() is None
    stale_token = ProofreadingSessionToken(
        generation=token.generation,
        layer_name=token.layer_name,
        image_id=token.image_id,
        layer_ref=dead_ref,
    )

    stable_data = old_layer.data.copy()
    stable_bboxes = {
        key: [boxes[0].copy(), boxes[1].copy()] for key, boxes in handler.bboxes.items()
    }
    edited = np.full((4, 4), 8, dtype=np.uint16)
    stale_bbox = {888: [[0, 0, 0, 1, 1, 1]]}
    with pytest.raises(ProofreadingSessionInvalidatedError, match="layer object"):
        handler.update_after_proofreading(
            edited,
            _full_region_slice(edited.shape),
            stale_bbox,
            session_token=stale_token,
        )

    assert handler.active
    np.testing.assert_array_equal(old_layer.data, stable_data)
    assert handler.bboxes.keys() == stable_bboxes.keys()
    for key, boxes in stable_bboxes.items():
        np.testing.assert_array_equal(handler.bboxes[key][0], boxes[0])
        np.testing.assert_array_equal(handler.bboxes[key][1], boxes[1])
    assert 888 not in handler.bboxes


def test_stale_worker_cannot_mutate_new_session_bboxes_mid_operation(viewer, mocker):
    old_eager = make_eager_labels(
        np.zeros((3, 4, 4), dtype=np.uint16), name="bbox_race_shared"
    )
    utils.add_ps_image_to_viewer(old_eager, replace=False, streaming=False)
    old_layer = viewer.layers["bbox_race_shared"]
    handler = ProofreadingHandler()
    handler.setup(PanSegImage.from_napari_layer(old_layer))
    old_token = handler.session_token()

    entered, release = threading.Event(), threading.Event()
    real_validate = handler._require_matching_session_token
    blocked_once = False

    def blocking_validate(token):
        nonlocal blocked_once
        result = real_validate(token)
        if not blocked_once:
            blocked_once = True
            entered.set()
            assert release.wait(timeout=30)
        return result

    mocker.patch.object(
        handler,
        "_require_matching_session_token",
        side_effect=blocking_validate,
    )

    stale_edited = old_layer.data.copy()
    stale_edited[1] = 9
    stale_bbox = {777: [[0, 0, 0, 1, 1, 1]]}
    errors: list[BaseException] = []

    def run_worker():
        try:
            handler.update_after_proofreading(
                stale_edited,
                _full_region_slice(stale_edited.shape[1:]),
                stale_bbox,
                session_token=old_token,
            )
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    worker_thread = threading.Thread(target=run_worker)
    worker_thread.start()
    try:
        assert entered.wait(timeout=10)

        # Replace the layer and start a new session while the old worker is
        # paused after validating its now-stale token.
        new_data = np.zeros((3, 4, 4), dtype=np.uint16)
        new_data[1] = 6
        new_eager = make_eager_labels(new_data, name="bbox_race_shared")
        utils.add_ps_image_to_viewer(new_eager, replace=True, streaming=False)
        new_layer = viewer.layers["bbox_race_shared"]
        assert new_layer is not old_layer
        handler.setup(PanSegImage.from_napari_layer(new_layer))
        assert handler.active
        stable_data = new_layer.data.copy()
        stable_bboxes = {
            key: [boxes[0].copy(), boxes[1].copy()]
            for key, boxes in handler.bboxes.items()
        }

        release.set()
        worker_thread.join(timeout=30)
        assert not worker_thread.is_alive()
    finally:
        release.set()
        worker_thread.join(timeout=30)

    assert len(errors) == 1
    assert isinstance(errors[0], ProofreadingSessionInvalidatedError)
    assert handler.active
    np.testing.assert_array_equal(new_layer.data, stable_data)
    assert handler.bboxes.keys() == stable_bboxes.keys()
    for key, boxes in stable_bboxes.items():
        np.testing.assert_array_equal(handler.bboxes[key][0], boxes[0])
        np.testing.assert_array_equal(handler.bboxes[key][1], boxes[1])
    assert 777 not in handler.bboxes


def test_stale_split_merge_worker_cannot_append_new_session_history(viewer, mocker):
    old_eager = make_eager_labels(
        np.zeros((3, 4, 4), dtype=np.uint16), name="history_race_shared"
    )
    utils.add_ps_image_to_viewer(old_eager, replace=False, streaming=False)
    old_layer = viewer.layers["history_race_shared"]
    tab = Proofreading_Tab()
    tab._initialize_from_layer(old_layer)
    assert tab.handler.active
    viewer.layers[SCRIBBLES_LAYER_NAME].data[0, 0, 0] = 1

    entered, release = threading.Event(), threading.Event()
    real_validate = tab.handler._require_matching_session_token
    blocked_once = False

    def blocking_validate(token):
        nonlocal blocked_once
        result = real_validate(token)
        if not blocked_once:
            blocked_once = True
            entered.set()
            assert release.wait(timeout=30)
        return result

    mocker.patch.object(
        tab.handler,
        "_require_matching_session_token",
        side_effect=blocking_validate,
    )
    stale_edited = old_layer.data.copy()
    stale_edited[1] = 9
    mocker.patch(
        "panseg.viewer_napari.widgets.proofreading.split_merge_from_seeds",
        return_value=(
            stale_edited,
            _full_region_slice(stale_edited.shape[1:]),
            {777: [[0, 0, 0, 1, 1, 1]]},
        ),
    )

    worker = tab.widget_split_and_merge_from_scribbles(viewer=viewer, image=old_layer)
    assert worker is not None
    assert tab.busy
    try:
        assert entered.wait(timeout=10)

        # Replace the layer and start a new session while the old worker is
        # paused after validating its now-stale token.
        new_data = np.zeros((3, 4, 4), dtype=np.uint16)
        new_data[1] = 6
        new_eager = make_eager_labels(new_data, name="history_race_shared")
        utils.add_ps_image_to_viewer(new_eager, replace=True, streaming=False)
        new_layer = viewer.layers["history_race_shared"]
        assert new_layer is not old_layer
        tab._initialize_from_layer(new_layer)
        assert tab.handler.active

        # Seed the new session with a redo entry and a non-empty scribble so a
        # stale save_to_history would both append and clear visible state.
        tab.handler.save_to_history()
        tab.handler.undo()
        assert len(tab.handler._state.history_undo) == 0
        redo_before = list(tab.handler._state.history_redo)
        assert len(redo_before) == 1
        viewer.layers[SCRIBBLES_LAYER_NAME].data[0, 0, 0] = 1

        stable_data = new_layer.data.copy()
        stable_bboxes = {
            key: [boxes[0].copy(), boxes[1].copy()]
            for key, boxes in tab.handler.bboxes.items()
        }

        release.set()
        _pump_until(lambda: not tab.busy, timeout=30)
    finally:
        release.set()
        try:
            _pump_until(lambda: not worker.is_running, timeout=30)
        except Exception:  # noqa: BLE001
            pass

    assert tab.handler.active
    np.testing.assert_array_equal(new_layer.data, stable_data)
    assert tab.handler.bboxes.keys() == stable_bboxes.keys()
    for key, boxes in stable_bboxes.items():
        np.testing.assert_array_equal(tab.handler.bboxes[key][0], boxes[0])
        np.testing.assert_array_equal(tab.handler.bboxes[key][1], boxes[1])
    assert 777 not in tab.handler.bboxes
    assert len(tab.handler._state.history_undo) == 0
    assert len(tab.handler._state.history_redo) == 1
    assert tab.handler._state.history_redo[0] is redo_before[0]


@pytest.mark.parametrize("direction", ["undo", "redo"])
def test_undo_redo_history_is_resolved_under_lock_across_session_replacement(
    viewer, mocker, direction
):
    """A stale undo/redo must not pop old history and restore it into a new session."""
    old_data = np.zeros((3, 4, 4), dtype=np.uint16)
    old_data[0] = 1
    old_eager = make_eager_labels(old_data, name="undo_history_race_shared")
    utils.add_ps_image_to_viewer(old_eager, replace=False, streaming=False)
    old_layer = viewer.layers["undo_history_race_shared"]
    handler = ProofreadingHandler()
    handler.setup(PanSegImage.from_napari_layer(old_layer))
    assert handler.active
    handler.save_to_history()
    if direction == "redo":
        handler.undo()
        assert len(handler._state.history_redo) == 1
    else:
        assert len(handler._state.history_undo) == 1

    entered, release = threading.Event(), threading.Event()
    real_perform = handler._perform_undo_redo

    def blocked_perform(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=30)
        return real_perform(*args, **kwargs)

    mocker.patch.object(handler, "_perform_undo_redo", side_effect=blocked_perform)
    errors: list[BaseException] = []

    def run_undo_redo():
        try:
            getattr(handler, direction)()
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    worker_thread = threading.Thread(target=run_undo_redo)
    worker_thread.start()
    try:
        assert entered.wait(timeout=10)

        # Replace the segmentation and initialize a new session while the old
        # undo/redo call is paused before entering its locked critical section.
        new_data = np.zeros((3, 4, 4), dtype=np.uint16)
        new_data[0] = 6
        new_eager = make_eager_labels(new_data, name="undo_history_race_shared")
        utils.add_ps_image_to_viewer(new_eager, replace=True, streaming=False)
        new_layer = viewer.layers["undo_history_race_shared"]
        assert new_layer is not old_layer
        handler.setup(PanSegImage.from_napari_layer(new_layer))
        assert handler.active
        assert not handler._state.history_undo
        assert not handler._state.history_redo
        stable_data = new_layer.data.copy()

        release.set()
        worker_thread.join(timeout=30)
        assert not worker_thread.is_alive()
    finally:
        release.set()
        worker_thread.join(timeout=30)

    assert not errors
    np.testing.assert_array_equal(new_layer.data, stable_data)
    assert not handler._state.history_undo
    assert not handler._state.history_redo


@pytest.mark.parametrize("direction", ["undo", "redo"])
def test_stale_undo_redo_presentation_does_not_touch_replacement_canvases(
    viewer, mocker, direction
):
    """A stale presentation must not overwrite/zero a replacement session's helpers."""
    old_data = np.zeros((3, 4, 4), dtype=np.uint16)
    old_data[0] = 4
    old_eager = make_eager_labels(old_data, name="undo_presentation_race_shared")
    utils.add_ps_image_to_viewer(old_eager, replace=False, streaming=False)
    old_layer = viewer.layers["undo_presentation_race_shared"]
    handler = ProofreadingHandler()
    handler.setup(PanSegImage.from_napari_layer(old_layer))
    assert handler.active
    old_corrected = viewer.layers[CORRECTED_CELLS_LAYER_NAME]
    old_scribbles = viewer.layers[SCRIBBLES_LAYER_NAME]
    old_corrected.data[0, 0, 0] = 1
    old_scribbles.data[0, 0, 1] = 1
    handler.save_to_history()
    if direction == "redo":
        handler.undo()
        assert len(handler._state.history_redo) == 1
    else:
        assert len(handler._state.history_undo) == 1

    entered, release = threading.Event(), threading.Event()
    real_present = handler._present_restored_state

    def blocked_present(presentation):
        entered.set()
        assert release.wait(timeout=30)
        return real_present(presentation)

    mocker.patch.object(handler, "_present_restored_state", side_effect=blocked_present)
    errors: list[BaseException] = []

    def run_undo_redo():
        try:
            getattr(handler, direction)()
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    worker_thread = threading.Thread(target=run_undo_redo)
    worker_thread.start()
    try:
        assert entered.wait(timeout=10)

        # Replace the segmentation and start a new session while the old
        # undo/redo presentation is paused after its locked state restore.
        new_data = np.zeros((3, 4, 4), dtype=np.uint16)
        new_data[0] = 6
        new_eager = make_eager_labels(new_data, name="undo_presentation_race_shared")
        utils.add_ps_image_to_viewer(new_eager, replace=True, streaming=False)
        new_layer = viewer.layers["undo_presentation_race_shared"]
        assert new_layer is not old_layer
        handler.setup(PanSegImage.from_napari_layer(new_layer))
        assert handler.active

        # Seed the new session's helper canvases with distinct content that a
        # stale presentation would overwrite/reset.
        new_corrected = viewer.layers[CORRECTED_CELLS_LAYER_NAME]
        new_scribbles = viewer.layers[SCRIBBLES_LAYER_NAME]
        new_corrected.data[1, 1, 1] = 5
        new_scribbles.data[2, 2, 2] = 7
        stable_segmentation = new_layer.data.copy()
        stable_corrected = new_corrected.data.copy()
        stable_scribbles = new_scribbles.data.copy()

        release.set()
        worker_thread.join(timeout=30)
        assert not worker_thread.is_alive()
    finally:
        release.set()
        worker_thread.join(timeout=30)

    assert not errors
    np.testing.assert_array_equal(new_layer.data, stable_segmentation)
    np.testing.assert_array_equal(new_corrected.data, stable_corrected)
    np.testing.assert_array_equal(new_scribbles.data, stable_scribbles)


def test_pending_corrected_labels_worker_cannot_add_layer_after_new_session(
    viewer, mocker
):
    old_eager = make_eager_labels(
        np.zeros((3, 4, 4), dtype=np.uint16), name="filter_race_shared"
    )
    utils.add_ps_image_to_viewer(old_eager, replace=False, streaming=False)
    old_layer = viewer.layers["filter_race_shared"]
    tab = Proofreading_Tab()
    tab._initialize_from_layer(old_layer)
    assert tab.handler.active

    reached, release = threading.Event(), threading.Event()
    real_to_layer_tuple = PanSegImage.to_napari_layer_tuple
    blocked_once = False

    def blocked_to_layer_tuple(self):
        nonlocal blocked_once
        if not blocked_once:
            blocked_once = True
            reached.set()
            assert release.wait(timeout=30)
        return real_to_layer_tuple(self)

    mocker.patch.object(
        PanSegImage,
        "to_napari_layer_tuple",
        blocked_to_layer_tuple,
    )

    worker = tab.widget_filter_segmentation()
    assert worker is not None
    assert tab.busy
    try:
        assert reached.wait(timeout=10)

        new_data = np.zeros((3, 4, 4), dtype=np.uint16)
        new_data[1] = 6
        new_eager = make_eager_labels(new_data, name="filter_race_shared")
        utils.add_ps_image_to_viewer(new_eager, replace=True, streaming=False)
        new_layer = viewer.layers["filter_race_shared"]
        assert new_layer is not old_layer
        tab._initialize_from_layer(new_layer)
        assert tab.handler.active
        stable_data = new_layer.data.copy()

        release.set()
        _pump_until(lambda: not tab.busy, timeout=30)
    finally:
        release.set()
        try:
            _pump_until(lambda: not worker.is_running, timeout=30)
        except Exception:  # noqa: BLE001
            pass

    assert tab.handler.active
    np.testing.assert_array_equal(new_layer.data, stable_data)
    assert "filter_race_shared_corrected" not in viewer.layers
    assert tab.busy is False


def test_proofreading_session_invalidated_on_layer_removal(viewer):
    eager = make_eager_labels(np.zeros((3, 4, 4), dtype=np.uint16), name="removed_seg")
    utils.add_ps_image_to_viewer(eager, replace=False, streaming=False)
    layer = viewer.layers["removed_seg"]
    handler = ProofreadingHandler()
    handler.setup(PanSegImage.from_napari_layer(layer))
    assert handler.active

    viewer.layers.remove(layer)

    assert not handler.active
    assert handler.invalidation_reason is not None
    edited = np.full((4, 4), 3, dtype=np.uint16)
    with pytest.raises(ProofreadingSessionInvalidatedError):
        handler.update_after_proofreading(edited, _full_region_slice(edited.shape), {})
    assert "removed_seg" not in viewer.layers


def test_same_name_streaming_labels_replacement_preserves_backing_resources(
    viewer, low_budget
):
    low_budget(400)
    releases: list[str] = []
    owner = ResourceOwner(lambda: releases.append("closed"))
    old_image, _old_source = make_lazy_labels(
        np.zeros((3, 4, 4), dtype=np.uint16), name="label_resources"
    )
    old_image.attach_runtime_resource(owner)
    old_layer = publish_guarded_layer(viewer, old_image)
    owner.release()
    assert releases == []

    dependent = PanSegImage.from_napari_layer(old_layer)
    new_image, new_source = make_lazy_labels(
        np.ones((3, 4, 4), dtype=np.uint16), name="label_resources"
    )
    new_layer = publish_guarded_layer(viewer, new_image, replace=True)
    del old_layer
    old_image.release_runtime_resources()
    gc.collect()
    assert releases == []
    assert new_layer in viewer.layers
    assert new_layer.editable is False
    assert is_readonly_streaming_layer(new_layer)
    assert new_source.request_count > 0

    dependent.release_runtime_resources()
    gc.collect()
    assert releases == ["closed"]
