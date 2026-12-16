"""Ticket 35: read-only streaming Labels and proofreading safety.

Tiny read-counting lazy Labels fixtures with a deliberately low host-memory
allowance verify read-only publication, proofreading exclusion, session
identity checks, same-name replacement and stale-write rejection without
reading pixels.  Eager Labels keep their existing editing and proofreading.
"""

from __future__ import annotations

import gc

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
