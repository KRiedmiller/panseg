"""Ticket 34: guarded napari streaming display, admission and replacement.

Uses tiny read-counting lazy Image and Labels fixtures with deliberately low
host-memory allowances.  All assertions are structural metadata/read-count
checks rather than timing or RSS measurements.
"""

from __future__ import annotations

import gc
import threading

import numpy as np
import pytest
from napari.components import Dims
from napari.layers import Image, Labels

import panseg.viewer_napari.streaming_display as streaming_display
from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
)
from panseg.core.lifetime import ResourceOwner
from panseg.core.streaming import (
    StreamingCapability,
    WorkingSet,
    streaming_mode,
)
from panseg.io.voxelsize import VoxelSize
from panseg.tasks import task_tracker
from panseg.tasks.dataprocessing_tasks import set_voxel_size_task
from panseg.tasks.workflow_handler import workflow_handler
from panseg.viewer_napari.streaming_display import (
    blocked_reason,
    display_guard,
    estimate_view_working_set,
    is_guarded_streaming_layer,
    is_view_blocked,
    prepare_guarded_layer,
    publish_guarded_layer,
)
from panseg.viewer_napari.widgets import utils
from panseg.viewer_napari.widgets.input import Input_Tab, InputType
from panseg.viewer_napari.widgets.output import Output_Tab
from tests.streaming.lazy_source import SliceLoggedSource


@pytest.fixture(autouse=True)
def _clean_cache_and_workflow():
    from napari.utils._dask_utils import _DASK_CACHE

    before = int(_DASK_CACHE.cache.available_bytes)
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    registry = workflow_handler.func_registry
    funcs = dict(registry._funcs)
    capabilities = dict(registry._streaming_capabilities)
    yield
    registry._funcs.clear()
    registry._funcs.update(funcs)
    registry._streaming_capabilities.clear()
    registry._streaming_capabilities.update(capabilities)
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    _DASK_CACHE.cache.resize(before)


@pytest.fixture
def viewer(make_napari_viewer):
    return make_napari_viewer()


def make_lazy_image(
    data: np.ndarray,
    layout: str = "ZYX",
    *,
    chunks=None,
    name: str = "lazy",
    semantic_type: SemanticType = SemanticType.RAW,
    t_spacing: float | None = None,
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
):
    data = np.asarray(data)
    source = SliceLoggedSource(data)
    if chunks is None:
        chunks = tuple(max(1, size // 2) for size in data.shape)
    array = source.to_dask(chunks=chunks)
    voxel_size_obj = VoxelSize(voxels_size=voxel_size)
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size_obj,
        image_layout=ImageLayout(layout),
        original_voxel_size=voxel_size_obj,
        t_spacing=t_spacing if "T" in layout else None,
    )
    return PanSegImage(array, properties), source


def _run_request(request, result):
    try:
        result["response"] = request()
    except BaseException as error:  # noqa: BLE001
        result["error"] = error


def make_lazy_image_from_source(
    source: SliceLoggedSource,
    *,
    layout: str = "ZYX",
    chunks=(1, 2, 2),
    name: str = "lazy",
    semantic_type: SemanticType = SemanticType.RAW,
):
    array = source.to_dask(chunks=chunks)
    voxel_size_obj = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size_obj,
        image_layout=ImageLayout(layout),
        original_voxel_size=voxel_size_obj,
    )
    return PanSegImage(array, properties)


def zyx_volume() -> np.ndarray:
    data = np.arange(3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4)
    data[1] += 100.0
    data[2] += 200.0
    return data


class BlockingLoggedSource(SliceLoggedSource):
    """Slice-logged source whose next read blocks until released."""

    def __init__(self, data):
        super().__init__(data)
        self.block = False
        self.started = threading.Event()
        self.release = threading.Event()

    def read(self, region):
        if self.block:
            self.started.set()
            if not self.release.wait(timeout=10):
                raise RuntimeError("blocking test read timed out")
        return super().read(region)


def test_guard_installed_on_slice_request_seam_while_layer_hidden(low_budget):
    """Construction and guard installation read zero pixels and stay hidden."""
    low_budget(400)
    image, source = make_lazy_image(zyx_volume(), name="seam", chunks=(1, 2, 2))
    prepared = prepare_guarded_layer(
        image, initial_dims=Dims(ndim=3, ndisplay=2, point=(1, 2, 2))
    )
    layer = prepared.layer
    guard = prepared.guard

    assert source.request_count == 0
    assert isinstance(layer, Image)
    assert layer.visible is False
    assert guard.installed is True
    assert guard.admitted_count == 0
    assert guard.denied_count == 0

    # The guard sits on the pinned napari slice-request seam itself, not on a
    # viewer callback; the same standalone layer works without any viewer.
    seam = layer._slicing_state._make_slice_request_internal
    assert getattr(seam, "_panseg_display_guard", None) is guard
    assert display_guard(layer) is guard
    assert is_guarded_streaming_layer(layer)

    # Showing the layer now routes the first slice through the guard.
    layer.visible = True
    assert source.request_count > 0
    assert guard.admitted_count >= 1
    assert layer.metadata["id"] == image.id


@pytest.mark.parametrize("semantic_type", [SemanticType.RAW, SemanticType.SEGMENTATION])
def test_denied_construction_and_show_read_zero_pixels(
    viewer, low_budget, semantic_type
):
    low_budget(10)
    if semantic_type is SemanticType.RAW:
        data = np.zeros((3, 4, 4), dtype=np.float32)
    else:
        data = np.zeros((3, 4, 4), dtype=np.uint16)
    image, source = make_lazy_image(
        data,
        "ZYX",
        name="denied_layer",
        semantic_type=semantic_type,
        chunks=(1, 2, 2),
    )

    layer = publish_guarded_layer(viewer, image, initial_dims=None)

    assert source.request_count == 0
    assert layer in viewer.layers
    assert isinstance(layer, (Image, Labels))
    if semantic_type is SemanticType.RAW:
        assert isinstance(layer, Image)
    else:
        assert isinstance(layer, Labels)
    assert is_view_blocked(layer)
    reason = blocked_reason(layer)
    assert reason is not None
    assert "plane view" in reason
    assert "budget" in reason
    assert layer._slice.empty is True
    assert layer.metadata["id"] == image.id
    assert layer.name == "denied_layer"
    # The lazy image remains attached and selectable; only the view is blank.
    assert PanSegImage.from_napari_layer(layer).is_lazy
    assert source.request_count == 0


def test_plane_admission_contrast_init_and_reset_within_view(viewer, low_budget):
    low_budget(400)
    data = zyx_volume()
    image, source = make_lazy_image(data, name="contrast", chunks=(1, 2, 2))
    layer = publish_guarded_layer(viewer, image)
    assert source.request_count > 0

    # Navigate to z=1; only the z=1 plane chunks are read.
    source.reset()
    viewer.dims.point = (1.0, 2.0, 2.0)
    requested = source.requests
    assert requested
    for region in requested:
        assert region[0].start == 1 and region[0].stop == 2
    np.testing.assert_allclose(layer.contrast_limits, [116.0, 131.0])

    # Reset contrast uses the already displayed admitted slice, not the source.
    count_before_reset = source.request_count
    layer.reset_contrast_limits()
    assert source.request_count == count_before_reset
    np.testing.assert_allclose(layer.contrast_limits, [116.0, 131.0])

    # Moving to z=2 reads only that admitted plane; manual controls survive.
    source.reset()
    viewer.dims.point = (2.0, 2.0, 2.0)
    for region in source.requests:
        assert region[0].start == 2 and region[0].stop == 3
    layer.contrast_limits = (250.0, 300.0)
    viewer.dims.point = (1.0, 2.0, 2.0)
    assert layer.contrast_limits == [250.0, 300.0]


def test_slab_before_projection_denied_without_reads(viewer, low_budget):
    low_budget(400)
    image, source = make_lazy_image(zyx_volume(), name="slab", chunks=(1, 2, 2))
    layer = publish_guarded_layer(viewer, image)
    viewer.dims.point = (1.0, 2.0, 2.0)
    assert not is_view_blocked(layer)

    # Budget 400 admits the single plane (~308 bytes) but not the slab before
    # projection (~436 bytes): the pre-projection slab allowance is larger
    # than the projected plane allowance.  Touching the thick slab must read
    # zero additional pixels.
    plane_ws = estimate_view_working_set(
        layer, Dims(ndim=3, ndisplay=2, point=(1.0, 2.0, 2.0))
    )
    slab_ws = estimate_view_working_set(
        layer,
        Dims(
            ndim=3,
            ndisplay=2,
            point=(1.0, 2.0, 2.0),
            margin_left=(0.5, 0.0, 0.0),
            margin_right=(0.5, 0.0, 0.0),
        ),
    )
    assert slab_ws.total_bytes > plane_ws.total_bytes
    assert plane_ws.total_bytes <= 400 < slab_ws.total_bytes
    count_before = source.request_count
    viewer.dims.margin_left = (0.5, 0.0, 0.0)
    viewer.dims.margin_right = (0.5, 0.0, 0.0)
    assert source.request_count == count_before
    assert is_view_blocked(layer)
    slab_reason = blocked_reason(layer)
    assert slab_reason is not None
    assert "slab" in slab_reason
    assert layer._slice.empty is True

    # Returning to a single plane clears the block again.
    viewer.dims.margin_left = (0.0, 0.0, 0.0)
    viewer.dims.margin_right = (0.0, 0.0, 0.0)
    assert not is_view_blocked(layer)
    assert layer._slice.empty is False


def test_3d_volume_denied_zero_reads_then_navigation_recovers(viewer, low_budget):
    low_budget(400)
    image, source = make_lazy_image(zyx_volume(), name="volume", chunks=(1, 2, 2))
    layer = publish_guarded_layer(viewer, image)
    viewer.dims.point = (1.0, 2.0, 2.0)
    count_before = source.request_count

    viewer.dims.ndisplay = 3
    assert source.request_count == count_before
    assert is_view_blocked(layer)
    volume_reason = blocked_reason(layer)
    assert volume_reason is not None
    assert "volume" in volume_reason
    assert layer._slice.empty is True
    assert layer.metadata["id"] == image.id

    viewer.dims.ndisplay = 2
    assert not is_view_blocked(layer)
    assert layer._slice.empty is False
    assert source.request_count > count_before


def test_axis_order_change_checked_before_reads(viewer, low_budget):
    low_budget(5000)
    data = np.zeros((2, 3, 4, 4), dtype=np.float32)
    image, source = make_lazy_image(
        data,
        "TZYX",
        name="order",
        chunks=(1, 1, 2, 2),
        t_spacing=1.0,
    )
    layer = publish_guarded_layer(viewer, image)
    viewer.dims.point = (0.0, 1.0, 2.0, 2.0)
    count_before = source.request_count

    # Reorder so the time axis T enters the displayed 2D dimensions.  The
    # axis-order change is refused before reading pixels.
    viewer.dims.order = (1, 2, 3, 0)
    assert source.request_count == count_before
    assert is_view_blocked(layer)
    order_reason = blocked_reason(layer)
    assert order_reason is not None
    assert "T" in order_reason
    assert "slider" in order_reason

    viewer.dims.order = (0, 1, 2, 3)
    assert not is_view_blocked(layer)


def test_tzyx_3d_shows_one_timepoint_as_zyx_volume(viewer, low_budget):
    low_budget(1000)
    data = np.zeros((2, 3, 4, 4), dtype=np.float32)
    image, source = make_lazy_image(
        data,
        "TZYX",
        name="series3d",
        chunks=(1, 1, 2, 2),
        t_spacing=1.0,
    )
    layer = publish_guarded_layer(viewer, image)
    viewer.dims.point = (1.0, 1.0, 2.0, 2.0)
    source.reset()

    viewer.dims.ndisplay = 3
    assert not is_view_blocked(layer)
    guard = display_guard(layer)
    assert guard is not None
    decision = guard.last_decision
    assert decision is not None and decision.admitted
    assert decision.estimate is not None
    assert decision.estimate.kind == "volume"
    assert source.requests
    # T stays a slider axis: only timepoint 1's chunks are requested.
    for region in source.requests:
        assert region[0].start == 1 and region[0].stop == 2


def test_tyx_3d_is_not_treated_as_spatial_volume(viewer, low_budget):
    # Even an ample budget must never display T as a spatial 3D axis.
    low_budget(1_000_000)
    data = np.zeros((3, 4, 4), dtype=np.float32)
    image, source = make_lazy_image(
        data,
        "TYX",
        name="series2d",
        chunks=(1, 2, 2),
        t_spacing=1.0,
    )
    layer = publish_guarded_layer(viewer, image)
    count_before = source.request_count

    viewer.dims.ndisplay = 3
    assert source.request_count == count_before
    assert is_view_blocked(layer)
    reason = blocked_reason(layer)
    assert reason is not None
    assert "T" in reason
    assert "slider" in reason
    assert "spatial" in reason
    assert layer._slice.empty is True


def test_cache_hit_does_not_bypass_admission(viewer, low_budget):
    from napari.utils._dask_utils import _DASK_CACHE

    low_budget(400)
    image, source = make_lazy_image(zyx_volume(), name="cached", chunks=(1, 2, 2))
    layer = publish_guarded_layer(viewer, image)
    viewer.dims.point = (1.0, 2.0, 2.0)
    guard = display_guard(layer)
    assert guard is not None

    # Repeat the identical request under the admitted budget; admission still
    # runs on every request.
    admitted_before = guard.admitted_count
    count_before = source.request_count
    layer.set_view_slice()
    assert guard.admitted_count == admitted_before + 1
    assert source.request_count >= count_before

    # With the same (potentially cached) view over budget, admission refuses
    # before the original request executes, so no new pixels are read.
    low_budget(50)
    count_before_denial = source.request_count
    denied_before = guard.denied_count
    layer.set_view_slice()
    assert guard.denied_count == denied_before + 1
    assert source.request_count == count_before_denial
    assert is_view_blocked(layer)
    assert int(_DASK_CACHE.cache.available_bytes) <= 50
    assert guard.decisions[-2].admitted is True
    assert guard.decisions[-2].estimate is not None
    assert guard.decisions[-1].admitted is False
    assert guard.decisions[-1].estimate is None


def test_blocked_view_remains_available_to_panseg_tasks_and_export(
    viewer, low_budget, tmp_path
):
    low_budget(400)
    image, source = make_lazy_image(zyx_volume(), name="blocked", chunks=(1, 2, 2))
    layer = publish_guarded_layer(viewer, image)
    viewer.dims.point = (1.0, 2.0, 2.0)
    viewer.dims.ndisplay = 3
    assert is_view_blocked(layer)
    count_before = source.request_count

    # The blocked lazy layer is still selectable for PanSeg tasks.
    restored = PanSegImage.from_napari_layer(layer)
    assert source.request_count == count_before
    assert restored.is_lazy
    assert restored.id == image.id
    assert restored.name == "blocked"

    with streaming_mode(True):
        updated = set_voxel_size_task(image=restored, voxel_size=(2.0, 2.0, 2.0))
    assert source.request_count == count_before
    assert isinstance(updated, PanSegImage)
    assert updated.is_lazy
    assert updated.voxel_size.voxels_size == (2.0, 2.0, 2.0)

    # PanSeg's Export path also accepts the blocked lazy layer.  It enters the
    # streaming path from the guarded layer even without an active main-thread
    # streaming context.
    output_tab = Output_Tab()
    output_tab.widget_export_image.n_channels.value = 1
    output_tab.widget_export_image(
        image=layer,
        directory=tmp_path,
        name_pattern="blocked_export",
        export_format="h5",
        key="raw",
        scale_to_origin=False,
        data_type="uint16",
    )
    assert (tmp_path / "blocked_export.h5").exists()
    assert is_view_blocked(layer)
    assert layer in viewer.layers


def test_replacement_success_preserves_identity_and_metadata(viewer, low_budget):
    low_budget(400)
    old_data = np.zeros((3, 4, 4), dtype=np.float32)
    old_image, old_source = make_lazy_image(
        old_data,
        name="shared",
        chunks=(1, 2, 2),
        voxel_size=(1.0, 1.0, 1.0),
    )
    old_layer = publish_guarded_layer(viewer, old_image)

    new_data = np.ones((3, 4, 4), dtype=np.float32) * 5.0
    new_image, new_source = make_lazy_image(
        new_data,
        name="shared",
        chunks=(1, 2, 2),
        voxel_size=(2.0, 2.0, 2.0),
    )
    new_layer = publish_guarded_layer(viewer, new_image, replace=True)

    assert len(viewer.layers) == 1
    assert new_layer in viewer.layers
    assert old_layer not in viewer.layers
    assert new_layer.name == "shared"
    assert new_layer.metadata["id"] == new_image.id
    assert new_layer.metadata["id"] != old_image.id
    restored = PanSegImage.from_napari_layer(new_layer)
    assert restored.id == new_image.id
    assert restored.name == "shared"
    assert restored.voxel_size.voxels_size == (2.0, 2.0, 2.0)
    assert tuple(new_layer.scale) == (2.0, 2.0, 2.0)
    assert new_source.request_count > 0
    assert old_source.request_count > 0


def test_replacement_preparation_failure_keeps_old_layer(viewer, low_budget):
    low_budget(400)
    old_image, old_source = make_lazy_image(
        zyx_volume(), name="stable", chunks=(1, 2, 2)
    )
    old_layer = publish_guarded_layer(viewer, old_image)
    old_count = old_source.request_count

    # Float labels fail during stock Labels layer construction, which happens
    # during guarded preparation before the old layer is removed.
    bad_source = SliceLoggedSource(np.zeros((2, 2), dtype=np.float32))
    bad_props = ImageProperties(
        name="stable",
        semantic_type=SemanticType.SEGMENTATION,
        voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
        image_layout=ImageLayout.YX,
        original_voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
    )
    bad_image = PanSegImage(bad_source.to_dask(chunks=(1, 1)), bad_props)

    with pytest.raises(TypeError, match="integer"):
        publish_guarded_layer(viewer, bad_image, replace=True)

    assert len(viewer.layers) == 1
    assert viewer.layers["stable"] is old_layer
    assert old_source.request_count == old_count
    assert bad_source.request_count == 0
    assert old_layer.metadata["id"] == old_image.id


def test_replacement_valid_result_with_oversized_view_is_blocked(viewer, low_budget):
    low_budget(400)
    old_image, _old_source = make_lazy_image(
        zyx_volume(), name="replace_blocked", chunks=(1, 2, 2)
    )
    old_layer = publish_guarded_layer(viewer, old_image)
    viewer.dims.point = (1.0, 2.0, 2.0)
    viewer.dims.ndisplay = 3
    assert is_view_blocked(old_layer)

    new_source_obj = SliceLoggedSource(np.ones((3, 4, 4), dtype=np.float32))
    new_image = make_lazy_image_from_source(
        new_source_obj, name="replace_blocked", chunks=(1, 2, 2)
    )
    new_layer = publish_guarded_layer(viewer, new_image, replace=True)

    assert len(viewer.layers) == 1
    assert new_layer in viewer.layers
    assert old_layer not in viewer.layers
    # A valid new result is published even though its current 3D view is
    # oversized: construction and blocked show read zero pixels.
    assert new_source_obj.request_count == 0
    assert is_view_blocked(new_layer)
    blocked_new = blocked_reason(new_layer)
    assert blocked_new is not None
    assert "volume" in blocked_new
    assert new_layer._slice.empty is True
    assert new_layer.metadata["id"] == new_image.id


def test_replacement_retains_old_backing_resources_for_dependents(viewer, low_budget):
    low_budget(400)
    releases: list[str] = []
    owner = ResourceOwner(lambda: releases.append("closed"))
    old_image, _old_source = make_lazy_image(
        zyx_volume(), name="resourceful", chunks=(1, 2, 2)
    )
    old_image.attach_runtime_resource(owner)
    old_layer = publish_guarded_layer(viewer, old_image)
    owner.release()
    assert releases == []

    # Dependents obtained from the published layer (PanSeg task/export access)
    # share the old backing resource lease.
    dependent = PanSegImage.from_napari_layer(old_layer)
    derived = dependent.derive_new(dependent.lazy_data, name="resourceful_dep")

    new_image, _new_source = make_lazy_image(
        np.ones((3, 4, 4), dtype=np.float32),
        name="resourceful",
        chunks=(1, 2, 2),
    )
    publish_guarded_layer(viewer, new_image, replace=True)
    del old_layer
    old_image.release_runtime_resources()
    gc.collect()
    # Removing the old layer is not permission to retire its backing resource:
    # dependent graphs still hold leases.
    assert releases == []

    dependent.release_runtime_resources()
    assert releases == []
    derived.release_runtime_resources()
    gc.collect()
    assert releases == ["closed"]


def test_inflight_read_retains_old_resources_through_replacement(viewer, low_budget):
    low_budget(400)
    releases: list[str] = []
    owner = ResourceOwner(lambda: releases.append("closed"))
    source = BlockingLoggedSource(zyx_volume())
    image = make_lazy_image_from_source(source, name="inflight", chunks=(1, 2, 2))
    image.attach_runtime_resource(owner)
    old_layer = publish_guarded_layer(viewer, image)
    viewer.dims.point = (1.0, 2.0, 2.0)
    owner.release()
    assert releases == []

    # Start a real guarded slice request that blocks inside the source read.
    source.reset()
    source.block = True
    source.started.clear()
    source.release.clear()
    request = old_layer._slicing_state._make_slice_request(
        Dims(ndim=3, ndisplay=2, point=(0.0, 2.0, 2.0))
    )
    result: dict[str, object] = {}

    thread = threading.Thread(target=_run_request, args=(request, result), daemon=True)
    thread.start()
    assert source.started.wait(timeout=5)

    new_image, _new_source = make_lazy_image(
        np.ones((3, 4, 4), dtype=np.float32),
        name="inflight",
        chunks=(1, 2, 2),
    )
    # Prepare the replacement hidden while the old request is still blocked;
    # napari's own single-worker layer slicer serializes slice requests in the
    # real app, so showing the new layer waits until the old read completes.
    prepared_new = prepare_guarded_layer(new_image, initial_dims=viewer.dims)
    old_guard = display_guard(old_layer)
    assert old_guard is not None
    viewer.layers.remove(old_layer)
    viewer.add_layer(prepared_new.layer)
    old_guard.retire()
    del old_layer
    image.release_runtime_resources()
    gc.collect()
    # The in-flight read still holds its own shared lease.
    assert releases == []

    source.release.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert "error" not in result
    request = None
    result = {}
    thread = None
    gc.collect()
    assert releases == ["closed"]
    prepared_new.layer.visible = True
    assert not is_view_blocked(prepared_new.layer)


def test_input_open_path_publishes_guarded_layer(viewer, qtbot, low_budget, tmp_path):
    from panseg.io.tiff import create_tiff

    low_budget(2000)
    path = tmp_path / "opened.tiff"
    create_tiff(
        path,
        np.arange(16, dtype=np.float32).reshape(4, 4),
        VoxelSize(),
        layout="YX",
    )
    input_tab = Input_Tab()
    input_tab.path_changed_once = True
    input_tab.widget_open_file(
        path_mode=True,
        path=path,
        stack_layout="YX",
        layer_type=InputType.RAW.value,
        new_layer_name="opened_from_path",
        streaming=True,
    )
    qtbot.waitUntil(lambda: "opened_from_path" in viewer.layers, timeout=5000)
    layer = viewer.layers["opened_from_path"]
    assert is_guarded_streaming_layer(layer)
    assert layer.metadata["id"]
    assert workflow_handler.streaming is True


def test_scheduled_streaming_open_publishes_guarded_layer(viewer, qtbot, low_budget):
    low_budget(2000)
    image, source = make_lazy_image(
        np.arange(16, dtype=np.float32).reshape(4, 4),
        layout="YX",
        name="opened",
        chunks=(2, 2),
    )

    @task_tracker(streaming=StreamingCapability(check=lambda kwargs: WorkingSet()))
    def probe_streaming_result_task() -> PanSegImage:
        return image

    # Simulate the Open path: the worker result is published from on_done even
    # after the main streaming context where schedule_task was called exits.
    workflow_handler.clean_dag()
    with streaming_mode(True):
        utils.schedule_task(probe_streaming_result_task, {})  # pyright: ignore[reportArgumentType]
    qtbot.waitUntil(lambda: "opened" in viewer.layers, timeout=3000)
    layer = viewer.layers["opened"]
    assert is_guarded_streaming_layer(layer)
    assert layer.metadata["id"] == image.id
    assert source.request_count > 0


def test_queued_request_retains_resources_through_replacement(viewer, low_budget):
    low_budget(400)
    releases: list[str] = []
    owner = ResourceOwner(lambda: releases.append("closed"))
    old_image, old_source = make_lazy_image(
        zyx_volume(), name="queued", chunks=(1, 2, 2)
    )
    old_image.attach_runtime_resource(owner)
    old_layer = publish_guarded_layer(viewer, old_image)
    owner.release()
    assert releases == []

    # Create a slice request (queued, not started) and then replace and
    # release the old layer/image before executing it.
    viewer.dims.point = (1.0, 2.0, 2.0)
    request = old_layer._slicing_state._make_slice_request(
        Dims(ndim=3, ndisplay=2, point=(0.0, 2.0, 2.0))
    )
    assert isinstance(request, streaming_display._GuardedSliceRequest)
    old_source.reset()

    new_image, _new_source = make_lazy_image(
        np.ones((3, 4, 4), dtype=np.float32),
        name="queued",
        chunks=(1, 2, 2),
    )
    publish_guarded_layer(viewer, new_image, replace=True)
    old_image.release_runtime_resources()
    gc.collect()
    assert releases == []

    response = request()
    assert response.empty is False
    assert old_source.request_count > 0
    assert releases == ["closed"]


def test_queued_request_cancel_releases_resources(viewer, low_budget):
    low_budget(400)
    releases: list[str] = []
    owner = ResourceOwner(lambda: releases.append("closed"))
    image, _source = make_lazy_image(zyx_volume(), name="cancel", chunks=(1, 2, 2))
    image.attach_runtime_resource(owner)
    layer = publish_guarded_layer(viewer, image)
    guard = display_guard(layer)
    assert guard is not None
    owner.release()

    request = layer._slicing_state._make_slice_request(
        Dims(ndim=3, ndisplay=2, point=(0.0, 2.0, 2.0))
    )
    guard.retire()
    image.release_runtime_resources()
    gc.collect()
    assert releases == []
    request.cancel()
    assert releases == ["closed"]
    request.cancel()
    gc.collect()
    assert releases == ["closed"]


def test_prepare_install_failure_releases_retained_resources(monkeypatch, low_budget):
    low_budget(400)
    releases: list[str] = []
    owner = ResourceOwner(lambda: releases.append("closed"))
    image, _source = make_lazy_image(
        zyx_volume(), name="install_fail", chunks=(1, 2, 2)
    )
    image.attach_runtime_resource(owner)
    owner.release()

    def fail_install(self):
        raise RuntimeError("install failed")

    monkeypatch.setattr(
        streaming_display._StreamingDisplayGuard, "install", fail_install
    )
    with pytest.raises(RuntimeError, match="install failed"):
        prepare_guarded_layer(
            image, initial_dims=Dims(ndim=3, ndisplay=2, point=(1.0, 2.0, 2.0))
        )
    image.release_runtime_resources()
    assert releases == ["closed"]


def test_prepare_preflight_failure_releases_retained_resources(monkeypatch, low_budget):
    low_budget(400)
    releases: list[str] = []
    owner = ResourceOwner(lambda: releases.append("closed"))
    image, _source = make_lazy_image(
        zyx_volume(), name="preflight_fail", chunks=(1, 2, 2)
    )
    image.attach_runtime_resource(owner)
    owner.release()

    def fail_preflight(self, dims):
        raise RuntimeError("preflight failed")

    monkeypatch.setattr(
        streaming_display._StreamingDisplayGuard, "preflight_dims", fail_preflight
    )
    with pytest.raises(RuntimeError, match="preflight failed"):
        prepare_guarded_layer(
            image, initial_dims=Dims(ndim=3, ndisplay=2, point=(1.0, 2.0, 2.0))
        )
    image.release_runtime_resources()
    assert releases == ["closed"]


def test_publish_add_layer_failure_releases_new_resources(
    viewer, monkeypatch, low_budget
):
    low_budget(400)
    releases: list[str] = []
    owner = ResourceOwner(lambda: releases.append("closed"))
    image, _source = make_lazy_image(zyx_volume(), name="add_fail", chunks=(1, 2, 2))
    image.attach_runtime_resource(owner)
    owner.release()

    viewer_type = type(viewer)

    def fail_add(self, layer, *args, **kwargs):
        raise RuntimeError("add failed")

    monkeypatch.setattr(viewer_type, "add_layer", fail_add)
    with pytest.raises(RuntimeError, match="add failed"):
        publish_guarded_layer(viewer, image)
    assert len(viewer.layers) == 0
    image.release_runtime_resources()
    assert releases == ["closed"]


def test_publish_replace_add_layer_failure_restores_old_layer_and_cleans_new(
    viewer, monkeypatch, low_budget
):
    low_budget(400)
    old_releases: list[str] = []
    new_releases: list[str] = []
    old_owner = ResourceOwner(lambda: old_releases.append("old"))
    new_owner = ResourceOwner(lambda: new_releases.append("new"))

    old_image, old_source = make_lazy_image(
        zyx_volume(), name="replace_add_fail", chunks=(1, 2, 2)
    )
    old_image.attach_runtime_resource(old_owner)
    old_layer = publish_guarded_layer(viewer, old_image)
    old_owner.release()

    new_image, _new_source = make_lazy_image(
        np.ones((3, 4, 4), dtype=np.float32),
        name="replace_add_fail",
        chunks=(1, 2, 2),
    )
    new_image.attach_runtime_resource(new_owner)
    new_owner.release()

    viewer_type = type(viewer)
    real_add = viewer_type.add_layer

    def fail_new_layer(self, layer, *args, **kwargs):
        if layer is not old_layer:
            raise RuntimeError("new add failed")
        return real_add(self, layer, *args, **kwargs)

    monkeypatch.setattr(viewer_type, "add_layer", fail_new_layer)
    with pytest.raises(RuntimeError, match="new add failed"):
        publish_guarded_layer(viewer, new_image, replace=True)

    assert len(viewer.layers) == 1
    assert viewer.layers["replace_add_fail"] is old_layer
    assert old_layer.visible is True
    assert old_releases == []
    old_count = old_source.request_count
    layer = viewer.layers["replace_add_fail"]
    layer.set_view_slice()
    assert old_source.request_count >= old_count

    new_image.release_runtime_resources()
    assert new_releases == ["new"]

    old_image.release_runtime_resources()
    gc.collect()
    assert old_releases == []
    guard = display_guard(old_layer)
    assert guard is not None
    guard.retire()
    gc.collect()
    assert old_releases == ["old"]


def test_publish_replace_inflight_request_retains_old_resources(
    viewer, monkeypatch, low_budget
):
    low_budget(400)
    releases: list[str] = []
    owner = ResourceOwner(lambda: releases.append("closed"))
    image, source = make_lazy_image(
        zyx_volume(), name="replace_inflight_publish", chunks=(1, 2, 2)
    )
    image.attach_runtime_resource(owner)
    old_layer = publish_guarded_layer(viewer, image)
    viewer.dims.point = (1.0, 2.0, 2.0)
    guard = display_guard(old_layer)
    assert guard is not None
    owner.release()
    assert releases == []

    source.reset()
    request = old_layer._slicing_state._make_slice_request(
        Dims(ndim=3, ndisplay=2, point=(0.0, 2.0, 2.0))
    )
    entered = threading.Event()
    gate = threading.Event()
    original_handle = guard.handle_request

    def gated_handle(request):
        entered.set()
        if not gate.wait(timeout=5):
            raise RuntimeError("gated handle timed out")
        return original_handle(request)

    monkeypatch.setattr(guard, "handle_request", gated_handle)
    result: dict[str, object] = {}
    thread = threading.Thread(target=_run_request, args=(request, result), daemon=True)
    thread.start()
    assert entered.wait(timeout=5)

    new_image, new_source = make_lazy_image(
        np.ones((3, 4, 4), dtype=np.float32),
        name="replace_inflight_publish",
        chunks=(1, 2, 2),
    )
    new_layer = publish_guarded_layer(viewer, new_image, replace=True)
    assert len(viewer.layers) == 1
    assert new_layer in viewer.layers
    assert old_layer not in viewer.layers
    image.release_runtime_resources()
    gc.collect()
    assert releases == []

    gate.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert "error" not in result
    assert result.get("response") is not None
    assert result["response"].empty is False
    assert source.request_count > 0
    request = None
    result = {}
    thread = None
    gc.collect()
    assert releases == ["closed"]
    assert new_source.request_count > 0

    new_guard = display_guard(new_layer)
    assert new_guard is not None
    new_guard.retire()
    new_image.release_runtime_resources()


def test_projection_mode_switch_reevaluates_admission(viewer, low_budget):
    low_budget(400)
    image, source = make_lazy_image(zyx_volume(), name="proj_switch", chunks=(1, 2, 2))
    layer = publish_guarded_layer(viewer, image)
    viewer.dims.point = (1.0, 2.0, 2.0)
    assert not is_view_blocked(layer)
    count_before = source.request_count
    viewer.dims.margin_left = (0.5, 0.0, 0.0)
    viewer.dims.margin_right = (0.5, 0.0, 0.0)
    assert is_view_blocked(layer)
    assert source.request_count == count_before

    source.reset()
    layer.projection_mode = "none"
    layer.set_view_slice()
    assert not is_view_blocked(layer)
    assert layer._slice.empty is False
    assert source.request_count > 0
    for region in source.requests:
        assert region[0].start == 1 and region[0].stop == 2

    count_after_none = source.request_count
    layer.projection_mode = "mean"
    layer.set_view_slice()
    assert is_view_blocked(layer)
    assert source.request_count == count_after_none


def test_c_axis_remains_non_projected_slider_and_channel_projection_is_denied(
    viewer, low_budget
):
    low_budget(2000)
    data = np.arange(2 * 4 * 4, dtype=np.float32).reshape(2, 4, 4)
    image, source = make_lazy_image(
        data, layout="CYX", name="channels", chunks=(1, 2, 2)
    )
    layer = publish_guarded_layer(viewer, image)
    assert not is_view_blocked(layer)
    assert layer._slice.empty is False
    assert source.request_count > 0

    # Margin across C with the default mean projection would average channels:
    # refused metadata-only.
    viewer.dims.point = (0.0, 2.0, 2.0)
    viewer.dims.margin_left = (1.0, 0.0, 0.0)
    viewer.dims.margin_right = (1.0, 0.0, 0.0)
    assert is_view_blocked(layer)
    reason = blocked_reason(layer)
    assert reason is not None
    assert "channel axis C" in reason
    assert "project" in reason
    assert layer._slice.empty is True
    source.reset()
    layer.set_view_slice()
    assert is_view_blocked(layer)
    assert source.request_count == 0

    # With projection disabled the C slider stays a single fixed channel and
    # the request has no channel-axis projection.
    layer.projection_mode = "none"
    layer.set_view_slice()
    assert not is_view_blocked(layer)
    assert layer._slice.empty is False
    assert source.requests
    for region in source.requests:
        assert region[0].start == region[0].stop - 1
        assert region[1].stop > region[1].start
        assert region[2].stop > region[2].start

    # Switching back to projection mean refuses the C slab again without reads.
    count_before = source.request_count
    layer.projection_mode = "mean"
    layer.set_view_slice()
    assert is_view_blocked(layer)
    assert source.request_count == count_before

    # Restoring the margins admits the C slider again, then displaying C is
    # refused as a non-spatial display axis.
    viewer.dims.margin_left = (0.0, 0.0, 0.0)
    viewer.dims.margin_right = (0.0, 0.0, 0.0)
    viewer.dims.point = (0.0, 2.0, 2.0)
    assert not is_view_blocked(layer)
    count_before = source.request_count
    viewer.dims.order = (1, 2, 0)
    assert is_view_blocked(layer)
    reason = blocked_reason(layer)
    assert reason is not None
    assert "channel axis C" in reason
    assert source.request_count == count_before
    viewer.dims.order = (0, 1, 2)
    assert not is_view_blocked(layer)


@pytest.mark.parametrize(
    "dtype, initial, after_valid",
    [
        (np.int16, (-32768.0, 32767.0), (116.0, 131.0)),
        (np.uint8, (0.0, 255.0), (0.0, 255.0)),
    ],
)
def test_contrast_init_not_consumed_by_out_of_bounds_response(
    dtype, initial, after_valid, low_budget
):
    low_budget(400)
    data = zyx_volume().astype(dtype)
    image, source = make_lazy_image(
        data, name=f"oob_{np.dtype(dtype).name}", chunks=(1, 2, 2)
    )
    prepared = prepare_guarded_layer(
        image,
        initial_dims=Dims(
            ndim=3,
            ndisplay=2,
            range=((0, 3, 1), (0, 4, 1), (0, 4, 1)),
            point=(1.0, 2.0, 2.0),
        ),
    )
    layer = prepared.layer
    assert tuple(layer.contrast_limits) == initial

    out_of_bounds = Dims(
        ndim=3,
        ndisplay=2,
        range=((0, 99, 1), (0, 4, 1), (0, 4, 1)),
        point=(99.0, 2.0, 2.0),
    )
    layer._slicing_state.set_slice_input_from_dims(out_of_bounds, force=True)
    layer.set_view_slice()
    assert layer._slice.empty is True
    assert source.request_count == 0
    assert tuple(layer.contrast_limits) == initial
    layer.reset_contrast_limits()
    assert tuple(layer.contrast_limits) == initial

    valid = Dims(
        ndim=3,
        ndisplay=2,
        range=((0, 3, 1), (0, 4, 1), (0, 4, 1)),
        point=(1.0, 2.0, 2.0),
    )
    layer._slicing_state.set_slice_input_from_dims(valid, force=True)
    layer.set_view_slice()
    assert layer._slice.empty is False
    np.testing.assert_allclose(layer.contrast_limits, after_valid)
    prepared.guard.retire()
    image.release_runtime_resources()


@pytest.mark.parametrize(
    "dtype, expected",
    [
        (np.int16, (0.0, 15.0)),
        (np.uint16, (0.0, 15.0)),
        (np.uint8, (0.0, 255.0)),
    ],
)
def test_reset_contrast_while_blocked_uses_last_admitted_slice(
    dtype, expected, viewer, low_budget
):
    low_budget(400)
    data = zyx_volume().astype(dtype)
    image, source = make_lazy_image(
        data, name=f"reset_blocked_{np.dtype(dtype).name}", chunks=(1, 2, 2)
    )
    layer = publish_guarded_layer(viewer, image)
    viewer.dims.point = (0.0, 2.0, 2.0)
    assert not is_view_blocked(layer)
    layer.reset_contrast_limits()
    np.testing.assert_allclose(layer.contrast_limits, expected)

    count_before = source.request_count
    low_budget(10)
    viewer.dims.point = (1.0, 2.0, 2.0)
    assert is_view_blocked(layer)
    assert layer._slice.empty is True
    assert source.request_count == count_before
    layer.reset_contrast_limits()
    np.testing.assert_allclose(layer.contrast_limits, expected)
    assert source.request_count == count_before


@pytest.mark.parametrize(
    "dtype, initial",
    [
        (np.int16, (-32768.0, 32767.0)),
        (np.uint8, (0.0, 255.0)),
    ],
)
def test_reset_contrast_while_initially_blocked_is_safe_noop(
    dtype, initial, viewer, low_budget
):
    low_budget(10)
    data = zyx_volume().astype(dtype)
    image, _source = make_lazy_image(
        data, name=f"initial_blocked_{np.dtype(dtype).name}", chunks=(1, 2, 2)
    )
    layer = publish_guarded_layer(viewer, image)
    assert is_view_blocked(layer)
    assert tuple(layer.contrast_limits) == initial
    layer.reset_contrast_limits()
    assert tuple(layer.contrast_limits) == initial
    layer.reset_contrast_limits_range()
    assert tuple(layer.contrast_limits_range) == initial

    low_budget(400)
    layer.set_view_slice()
    assert not is_view_blocked(layer)
    if dtype == np.int16:
        np.testing.assert_allclose(layer.contrast_limits, (116.0, 131.0))
    else:
        np.testing.assert_allclose(layer.contrast_limits, (0.0, 255.0))


def test_async_slicing_marshals_presentation_and_contrast_to_main_thread(
    viewer, qtbot, low_budget
):
    from napari.settings import get_settings

    settings = get_settings()
    previous_async = settings.experimental.async_
    low_budget(400)
    image, source = make_lazy_image(zyx_volume(), name="async_guard", chunks=(1, 2, 2))
    settings.experimental.async_ = True
    try:
        layer = publish_guarded_layer(viewer, image)
        guard = display_guard(layer)
        assert guard is not None
        main_thread = threading.current_thread().name
        help_threads: list[str] = []
        contrast_threads: list[str] = []

        def record_help(*_args):
            help_threads.append(threading.current_thread().name)

        def record_contrast(*_args):
            contrast_threads.append(threading.current_thread().name)

        layer.events.help.connect(record_help)
        layer.events.contrast_limits.connect(record_contrast)
        initial_help = layer.help

        qtbot.waitUntil(
            lambda: (
                guard.admitted_count >= 1
                and guard.last_decision is not None
                and guard.last_decision.admitted
                and layer._slice.empty is False
            ),
            timeout=5000,
        )
        admitted_initial = guard.admitted_count

        # Navigate to z=0 (admitted): guard decision and presentation updates
        # are applied from the main-thread response path.
        viewer.dims.point = (0.0, 2.0, 2.0)
        qtbot.waitUntil(
            lambda: (
                guard.admitted_count >= admitted_initial + 1
                and not is_view_blocked(layer)
                and layer._slice.empty is False
            ),
            timeout=5000,
        )
        assert layer._slice.image.raw.max() == 15.0
        # Reset contrast from the admitted z=0 slice (napari computes it from
        # the displayed slice without reading the lazy source).
        layer.reset_contrast_limits()
        qtbot.waitUntil(
            lambda: np.allclose(layer.contrast_limits, (0.0, 15.0)), timeout=5000
        )
        viewer._layer_slicer.wait_until_idle(timeout=5)

        # Denied async request: zero reads, blank view and blocked presentation
        # on the main thread, keeping the last admitted contrast.
        low_budget(10)
        count_before_deny = source.request_count
        denied_before = guard.denied_count
        viewer.dims.point = (2.0, 2.0, 2.0)
        qtbot.waitUntil(
            lambda: (
                guard.denied_count >= denied_before + 1
                and is_view_blocked(layer)
                and layer._slice.empty is True
                and layer.help.startswith("Streaming display blocked:")
            ),
            timeout=5000,
        )
        assert source.request_count == count_before_deny
        assert layer._should_calc_clims is False
        np.testing.assert_allclose(layer.contrast_limits, (0.0, 15.0))

        # Reset while blocked uses the last admitted slice and reads nothing.
        layer.reset_contrast_limits()
        viewer._layer_slicer.wait_until_idle(timeout=5)
        assert layer._slice.empty is True
        np.testing.assert_allclose(layer.contrast_limits, (0.0, 15.0))
        assert source.request_count == count_before_deny

        # Recover to an admitted view: help clears and the slice updates.
        low_budget(400)
        admitted_after_deny = guard.admitted_count
        viewer.dims.point = (1.0, 2.0, 2.0)
        qtbot.waitUntil(
            lambda: (
                guard.admitted_count >= admitted_after_deny + 1
                and not is_view_blocked(layer)
                and layer._slice.empty is False
                and layer.help == initial_help
            ),
            timeout=5000,
        )
        viewer._layer_slicer.wait_until_idle(timeout=5)
        assert source.request_count > count_before_deny
        assert help_threads
        assert all(thread == main_thread for thread in help_threads)
        assert all(thread == main_thread for thread in contrast_threads)
    finally:
        viewer._layer_slicer.wait_until_idle(timeout=5)
        settings.experimental.async_ = previous_async
        guard = (
            display_guard(viewer.layers["async_guard"])
            if "async_guard" in viewer.layers
            else None
        )
        if guard is not None:
            guard.retire()
        image.release_runtime_resources()
