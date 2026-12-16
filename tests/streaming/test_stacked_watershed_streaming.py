"""Ticket 25: streaming stacked watershed parity and structural bounds.

Covers exact eager parity for YX/ZYX, masks/nuclei, min_size, cross-plane
objects, boundary-touching objects, 2-/3-tuple pixel pitches, time series
independence, lazy bounded per-plane reads and publication, seekable staged
reuse, working-unit admission/refusal before reads, blockwise/3D mode refusal,
and 2D flag/singleton behavior.
"""

import numpy as np
import pytest

import panseg.functionals.segmentation.streaming as streaming_module
from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
)
from panseg.core.streaming import (
    StreamingUnsupportedError,
    streaming_mode,
)
from panseg.functionals.dataprocessing import normalize_01
from panseg.functionals.segmentation.streaming import (
    check_dt_watershed_streaming,
    stacked_watershed_streaming_working_set,
)
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.segmentation_tasks import dt_watershed_task
from panseg.tasks.workflow_handler import workflow_handler
from tests.streaming.lazy_source import SliceLoggedSource


@pytest.fixture(autouse=True)
def _clean_dag():
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    yield
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)


def _chunks_for(layout: str, shape: tuple[int, ...]) -> tuple[int, ...]:
    y = max(1, int(shape[-2]) // 2)
    x = max(1, int(shape[-1]) // 2)
    if layout == "YX":
        return (y, x)
    if layout == "ZYX":
        return (1, y, x)
    if layout == "TYX":
        return (1, y, x)
    if layout == "TZYX":
        return (1, 1, y, x)
    raise AssertionError(layout)


def _make_lazy_image(
    data,
    layout,
    *,
    chunks=None,
    name="input",
    semantic_type=SemanticType.PREDICTION,
    t_spacing=None,
):
    data = np.asarray(data)
    source = SliceLoggedSource(data)
    if chunks is None:
        chunks = _chunks_for(layout, data.shape)
    array = source.to_dask(chunks=chunks)
    voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        image_layout=ImageLayout(layout),
        original_voxel_size=voxel_size,
        t_spacing=t_spacing,
    )
    return PanSegImage(array, properties), source


def _make_eager_image(
    data,
    layout,
    *,
    name="input",
    semantic_type=SemanticType.PREDICTION,
    t_spacing=None,
):
    data = np.asarray(data)
    voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        image_layout=ImageLayout(layout),
        original_voxel_size=voxel_size,
        t_spacing=t_spacing,
    )
    return PanSegImage(data, properties)


def _region_volume(region) -> int:
    import math

    return math.prod(max(0, entry.stop - entry.start) for entry in region)


def _assert_bounded_requests(source: SliceLoggedSource, shape: tuple[int, ...]) -> None:
    assert source.request_count > 0
    full_volume = int(np.prod(shape))
    for region in source.requests:
        assert len(region) == len(shape)
        for entry, extent in zip(region, shape):
            assert entry.step in (None, 1)
            assert 0 <= entry.start <= entry.stop <= extent
        assert _region_volume(region) < full_volume


def _eager_parity(data, layout, **kwargs):
    eager_image = _make_eager_image(
        data,
        layout,
        t_spacing=kwargs.pop("t_spacing", None),
    )
    with streaming_mode(False):
        return dt_watershed_task(image=eager_image, **kwargs).get_data()


@pytest.mark.parametrize(
    "stacked,blockwise",
    [(False, False), (True, False), (False, True), (True, True)],
)
@pytest.mark.parametrize("pixel_pitch", [(2, 3), (1.0, 2.0, 3.0)])
def test_streaming_stacked_watershed_yx_parity_and_flag_behavior(
    stacked, blockwise, pixel_pitch
):
    rng = np.random.default_rng(11)
    data = (rng.random((14, 16)) * 0.8 + 0.1).astype("float32")
    lazy, source = _make_lazy_image(data, "YX")

    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=stacked,
            blockwise=blockwise,
            min_size=4,
            pixel_pitch=pixel_pitch,
        )
        assert result.is_lazy
        assert result.image_layout == ImageLayout.YX
        assert result.shape == data.shape
        assert result.lazy_data.chunks == ((14,), (16,))
        assert source.request_count == 0

    expected = _eager_parity(
        data,
        "YX",
        stacked=stacked,
        blockwise=blockwise,
        min_size=4,
        pixel_pitch=pixel_pitch,
    )
    got = result.lazy_data.compute(scheduler="single-threaded")
    assert got.dtype == np.uint64
    assert got.tobytes() == expected.tobytes()
    _assert_bounded_requests(source, data.shape)


@pytest.mark.parametrize("pixel_pitch", [(2, 3), (1.0, 2.0, 3.0)])
def test_streaming_stacked_watershed_zyx_parity_and_bounded_planes(pixel_pitch):
    rng = np.random.default_rng(12)
    data = (rng.random((4, 14, 16)) * 0.8 + 0.1).astype("float32")
    lazy, source = _make_lazy_image(data, "ZYX")

    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            min_size=4,
            pixel_pitch=pixel_pitch,
        )
        assert result.is_lazy
        assert result.image_layout == ImageLayout.ZYX
        assert result.lazy_data.chunks == (
            (1, 1, 1, 1),
            (14,),
            (16,),
        )
        assert source.request_count == 0

    expected = _eager_parity(
        data,
        "ZYX",
        stacked=True,
        min_size=4,
        pixel_pitch=pixel_pitch,
    )
    got = result.lazy_data.compute(scheduler="single-threaded")
    assert got.dtype == np.uint64
    assert got.tobytes() == expected.tobytes()
    _assert_bounded_requests(source, data.shape)
    for region in source.requests:
        assert region[0].stop - region[0].start == 1


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_streaming_stacked_watershed_masked_nuclei_parity_and_background(dtype):
    rng = np.random.default_rng(13)
    data = (rng.random((3, 14, 16)) * 200.0).astype(dtype)
    lazy, source = _make_lazy_image(data, "ZYX")
    threshold = 0.3
    min_size = 3
    pixel_pitch = (1.0, 2.0, 3.0)

    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            min_size=min_size,
            threshold=threshold,
            is_nuclei_image=True,
            pixel_pitch=pixel_pitch,
        )
        assert source.request_count == 0
    expected = _eager_parity(
        data,
        "ZYX",
        stacked=True,
        min_size=min_size,
        threshold=threshold,
        is_nuclei_image=True,
        pixel_pitch=pixel_pitch,
    )
    got = result.lazy_data.compute(scheduler="single-threaded")
    assert got.dtype == np.uint64
    assert got.tobytes() == expected.tobytes()

    # Background 0 appears only outside the per-plane mask.
    normalized = normalize_01(data)
    boundary = 1.0 - normalized
    mask = boundary < threshold
    assert np.all(got[~mask] == 0)
    _assert_bounded_requests(source, data.shape)


def test_streaming_stacked_watershed_cross_plane_object_boundary_and_min_size():
    # One large object touches the top/left volume borders and spans all planes;
    # a tiny object is below min_size and must be filtered in its plane.
    data = np.ones((3, 20, 24), dtype="float32")
    data[:, 0:9, 0:11] = 0.0
    data[1, 17:18, 21:22] = 0.0
    lazy, source = _make_lazy_image(data, "ZYX")

    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            min_size=20,
            pixel_pitch=(1.0, 2.0, 3.0),
        )
    expected = _eager_parity(
        data,
        "ZYX",
        stacked=True,
        min_size=20,
        pixel_pitch=(1.0, 2.0, 3.0),
    )
    got = result.lazy_data.compute(scheduler="single-threaded")
    assert got.tobytes() == expected.tobytes()

    # No label connects across planes: each plane's nonzero label sets are
    # disjoint and globally offset.
    plane_labels = [set(np.unique(got[z])) - {0} for z in range(got.shape[0])]
    for z in range(1, got.shape[0]):
        assert plane_labels[z - 1].isdisjoint(plane_labels[z])
    assert all(plane_labels), "each plane should retain its object"
    _assert_bounded_requests(source, data.shape)


def test_streaming_stacked_watershed_time_series_independent():
    rng = np.random.default_rng(14)
    frame = (rng.random((2, 12, 14)) * 0.8 + 0.1).astype("float32")
    # Identical timepoints must keep independent label spaces (same IDs), not
    # accumulate offsets across time.
    data = np.stack([frame, frame, frame], axis=0)
    lazy, source = _make_lazy_image(data, "TZYX", t_spacing=2.5)

    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            min_size=3,
            pixel_pitch=(1.0, 2.0, 3.0),
        )
        assert result.is_lazy
        assert result.is_timeseries
        assert result.image_layout == ImageLayout.TZYX
        assert result.properties.t_spacing == 2.5
        assert result.name == "input_dt_watershed"
        assert source.request_count == 0
        assert result.lazy_data.chunks[0] == (1, 1, 1)

    expected = _eager_parity(
        data,
        "TZYX",
        stacked=True,
        min_size=3,
        pixel_pitch=(1.0, 2.0, 3.0),
        t_spacing=2.5,
    )
    got = result.lazy_data.compute(scheduler="single-threaded")
    assert got.tobytes() == expected.tobytes()
    for t in range(1, data.shape[0]):
        assert got[t].tobytes() == got[0].tobytes()
    _assert_bounded_requests(source, data.shape)


def test_streaming_stacked_watershed_tyx_ignores_flags():
    rng = np.random.default_rng(15)
    data = (rng.random((2, 12, 14)) * 0.8 + 0.1).astype("float32")
    lazy, source = _make_lazy_image(data, "TYX", t_spacing=1.0)
    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=False,
            blockwise=True,
            min_size=3,
            pixel_pitch=(1.0, 2.0, 3.0),
        )
        assert result.image_layout == ImageLayout.TYX
        assert source.request_count == 0
    expected = _eager_parity(
        data,
        "TYX",
        stacked=False,
        blockwise=True,
        min_size=3,
        pixel_pitch=(1.0, 2.0, 3.0),
        t_spacing=1.0,
    )
    got = result.lazy_data.compute(scheduler="single-threaded")
    assert got.tobytes() == expected.tobytes()
    _assert_bounded_requests(source, data.shape)


def test_streaming_stacked_watershed_incremental_planes_seekable_store_and_sink(
    monkeypatch,
):
    import tempfile

    rng = np.random.default_rng(16)
    data = (rng.random((5, 12, 14)) * 0.8 + 0.1).astype("float32")
    lazy, source = _make_lazy_image(data, "ZYX", chunks=(1, 6, 7))
    expected = _eager_parity(
        data,
        "ZYX",
        stacked=True,
        min_size=3,
        pixel_pitch=(1.0, 2.0, 3.0),
    )

    mkstemp_calls = []
    real_mkstemp = tempfile.mkstemp

    def counting_mkstemp(*args, **kwargs):
        mkstemp_calls.append(True)
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(streaming_module.tempfile, "mkstemp", counting_mkstemp)

    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            min_size=3,
            pixel_pitch=(1.0, 2.0, 3.0),
        )
        # Constructing the lazy graph reads and allocates nothing.
        assert source.request_count == 0
        assert mkstemp_calls == []

        # Consume one bounded plane at a time through a tiny counting sink.
        sink_parts = []
        max_plane_bytes = 0
        previous_requests = 0
        for z in range(data.shape[0]):
            plane = result.lazy_data[z].compute(scheduler="single-threaded")
            plane_bytes = plane.nbytes
            max_plane_bytes = max(max_plane_bytes, plane_bytes)
            sink_parts.append(plane.copy())
            assert plane_bytes == data.shape[1] * data.shape[2] * 8
            assert max_plane_bytes <= data.shape[1] * data.shape[2] * 8
            # Each new Z step requests only its own plane's source regions.
            new_requests = source.requests[previous_requests:]
            previous_requests = source.request_count
            assert new_requests
            for region in new_requests:
                assert region[0].start == z and region[0].stop == z + 1
            assert len(mkstemp_calls) == 1

        got = np.stack(sink_parts, axis=0)
        assert got.tobytes() == expected.tobytes()

        # Repeated bounded reads are served from the seekable staged store and
        # do not re-read or recompute the source.
        reads_before = source.request_count
        again = result.lazy_data[2].compute(scheduler="single-threaded")
        assert source.request_count == reads_before
        assert again.tobytes() == expected[2].tobytes()

    _assert_bounded_requests(source, data.shape)


def test_streaming_stacked_watershed_working_unit_fixed_and_budget_refusal(
    monkeypatch, low_budget
):
    small = np.zeros((3, 12, 14), dtype="float32") + 0.2
    large = np.zeros((9, 12, 14), dtype="float32") + 0.2
    small_image, small_source = _make_lazy_image(small, "ZYX")
    large_image, large_source = _make_lazy_image(large, "ZYX")

    small_ws = check_dt_watershed_streaming(
        {
            "image": small_image,
            "stacked": True,
            "blockwise": False,
            "pixel_pitch": (1.0, 2.0, 3.0),
        }
    )
    large_ws = check_dt_watershed_streaming(
        {
            "image": large_image,
            "stacked": True,
            "blockwise": False,
            "pixel_pitch": (1.0, 2.0, 3.0),
        }
    )
    assert small_ws.total_bytes == large_ws.total_bytes
    assert (
        small_ws.total_bytes
        == stacked_watershed_streaming_working_set((12, 14), np.float32).total_bytes
    )
    assert small_ws.decoded_input > 0
    assert small_ws.task_scratch > 0
    assert small_ws.output_buffers > 0

    mkstemp_calls = []
    real_mkstemp = streaming_module.tempfile.mkstemp

    def counting_mkstemp(*args, **kwargs):
        mkstemp_calls.append(True)
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(streaming_module.tempfile, "mkstemp", counting_mkstemp)

    low_budget(small_ws.total_bytes - 1)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as gui_exc:
            dt_watershed_task(image=small_image, stacked=True)
        assert gui_exc.value.task_name == "dt_watershed_task"
        assert "host memory budget" in gui_exc.value.reason
        registered = workflow_handler.func_registry.get_func("dt_watershed_task")
        with pytest.raises(StreamingUnsupportedError) as headless_exc:
            registered(image=small_image, stacked=True)
        assert headless_exc.value.task_name == "dt_watershed_task"
    assert small_source.request_count == 0
    assert large_source.request_count == 0
    assert mkstemp_calls == []

    low_budget(small_ws.total_bytes)
    with streaming_mode(True):
        result = dt_watershed_task(image=small_image, stacked=True, min_size=2)
        assert result.is_lazy
        assert small_source.request_count == 0
        # A budget lowered after graph construction is rechecked before the
        # staged allocation or any pixel read.
        low_budget(0)
        with pytest.raises(StreamingUnsupportedError) as recheck_exc:
            result.lazy_data[0].compute(scheduler="single-threaded")
        assert recheck_exc.value.task_name == "dt_watershed_task"
        assert small_source.request_count == 0
        assert mkstemp_calls == []

    low_budget(small_ws.total_bytes)
    with streaming_mode(True):
        result = dt_watershed_task(image=small_image, stacked=True, min_size=2)
        result.lazy_data[0].compute(scheduler="single-threaded")
        assert len(mkstemp_calls) == 1
    _assert_bounded_requests(small_source, small.shape)


def test_streaming_stacked_watershed_refuses_blockwise_and_3d_nonstacked_before_reads(
    monkeypatch,
):
    data = np.zeros((3, 12, 14), dtype="float32") + 0.2
    lazy, source = _make_lazy_image(data, "ZYX")
    mkstemp_calls = []
    monkeypatch.setattr(
        streaming_module.tempfile,
        "mkstemp",
        lambda *args, **kwargs: mkstemp_calls.append(True),
    )

    with streaming_mode(True):
        for kwargs in (
            {"stacked": False, "blockwise": True},
            {"stacked": True, "blockwise": True},
        ):
            with pytest.raises(StreamingUnsupportedError) as exc_info:
                dt_watershed_task(image=lazy, **kwargs)
            assert exc_info.value.task_name == "dt_watershed_task"
            assert "blockwise" in exc_info.value.reason.lower()

        with pytest.raises(StreamingUnsupportedError) as exc_info:
            dt_watershed_task(image=lazy, stacked=False, blockwise=False)
        assert exc_info.value.task_name == "dt_watershed_task"
        assert "stacked" in exc_info.value.reason.lower()

        registered = workflow_handler.func_registry.get_func("dt_watershed_task")
        with pytest.raises(StreamingUnsupportedError):
            registered(image=lazy, stacked=False, blockwise=True)

    assert source.request_count == 0
    assert mkstemp_calls == []
    assert workflow_handler.dag.list_tasks == []


def test_streaming_stacked_watershed_singleton_z_is_2d_and_ignores_flags():
    rng = np.random.default_rng(17)
    data = (rng.random((1, 12, 14)) * 0.8 + 0.1).astype("float32")
    lazy, source = _make_lazy_image(data, "ZYX")
    # PanSeg's singleton squeeze rule presents the input as YX.
    assert lazy.image_layout == ImageLayout.YX
    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            blockwise=True,
            min_size=3,
            pixel_pitch=(1.0, 2.0, 3.0),
        )
        assert result.image_layout == ImageLayout.YX
        assert source.request_count == 0
    expected = _eager_parity(
        data[0],
        "YX",
        stacked=False,
        blockwise=False,
        min_size=3,
        pixel_pitch=(1.0, 2.0, 3.0),
    )
    got = result.lazy_data.compute(scheduler="single-threaded")
    assert got.shape == (12, 14)
    assert got.tobytes() == expected.tobytes()
    _assert_bounded_requests(source, data.shape)
