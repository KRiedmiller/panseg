"""Ticket 25: streaming stacked watershed parity and structural bounds.

Covers exact eager parity for YX/ZYX, masks/nuclei, min_size, cross-plane
objects, boundary-touching objects, 2-/3-tuple pixel pitches, time series
independence, lazy bounded per-plane reads and publication, seekable staged
reuse, working-unit admission/refusal before reads, blockwise/3D mode refusal,
and 2D flag/singleton behavior.
"""

import copy
import gc
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
    voxel_size=(1.0, 1.0, 1.0),
    original_voxel_size=None,
    source_file_name=None,
):
    data = np.asarray(data)
    source = SliceLoggedSource(data)
    if chunks is None:
        chunks = _chunks_for(layout, data.shape)
    array = source.to_dask(chunks=chunks)
    voxel_size = VoxelSize(voxels_size=voxel_size)
    if original_voxel_size is None:
        original_voxel_size = voxel_size
    else:
        original_voxel_size = VoxelSize(voxels_size=original_voxel_size)
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        image_layout=ImageLayout(layout),
        original_voxel_size=original_voxel_size,
        source_file_name=source_file_name,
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
    voxel_size=(1.0, 1.0, 1.0),
    original_voxel_size=None,
    source_file_name=None,
):
    data = np.asarray(data)
    voxel_size = VoxelSize(voxels_size=voxel_size)
    if original_voxel_size is None:
        original_voxel_size = voxel_size
    else:
        original_voxel_size = VoxelSize(voxels_size=original_voxel_size)
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        image_layout=ImageLayout(layout),
        original_voxel_size=original_voxel_size,
        source_file_name=source_file_name,
        t_spacing=t_spacing,
    )
    return PanSegImage(data, properties)


def _record_temp_dirs(monkeypatch) -> list[Path]:
    created: list[Path] = []
    real_mkdtemp = streaming_module.tempfile.mkdtemp

    def recording_mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        created.append(Path(path))
        return path

    monkeypatch.setattr(streaming_module.tempfile, "mkdtemp", recording_mkdtemp)
    return created


def _staged_plane_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.name.endswith(".bin")
    )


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
        name=kwargs.pop("name", "input"),
        t_spacing=kwargs.pop("t_spacing", None),
        voxel_size=kwargs.pop("voxel_size", (1.0, 1.0, 1.0)),
        original_voxel_size=kwargs.pop("original_voxel_size", None),
        source_file_name=kwargs.pop("source_file_name", None),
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


@pytest.mark.parametrize(
    "dtype", [np.uint8, np.uint16, np.int16, np.float32, np.float64]
)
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
    created_dirs = _record_temp_dirs(monkeypatch)

    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            min_size=3,
            pixel_pitch=(1.0, 2.0, 3.0),
        )
        # Constructing the lazy graph reads and allocates nothing.
        assert source.request_count == 0
        assert created_dirs == []

        # Consume one bounded plane at a time through a tiny counting sink.
        sink_parts = []
        max_plane_bytes = 0
        previous_requests = 0
        plane_bytes = data.shape[1] * data.shape[2] * 8
        for z in range(data.shape[0]):
            plane = result.lazy_data[z].compute(scheduler="single-threaded")
            max_plane_bytes = max(max_plane_bytes, plane.nbytes)
            sink_parts.append(plane.copy())
            assert plane.nbytes == plane_bytes
            assert max_plane_bytes <= plane_bytes
            # Each new Z step requests only its own plane's source regions.
            new_requests = source.requests[previous_requests:]
            previous_requests = source.request_count
            assert new_requests
            for region in new_requests:
                assert region[0].start == z and region[0].stop == z + 1
            assert len(created_dirs) == 1
            staged_files = _staged_plane_files(created_dirs[0])
            # Per-plane staging grows incrementally: no upfront full-volume
            # file, and only consumed planes exist on disk.
            assert len(staged_files) == z + 1
            assert (
                sum(path.stat().st_size for path in staged_files)
                == (z + 1) * plane_bytes
            )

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
    small_image, small_source = _make_lazy_image(small, "ZYX", chunks=(1, 6, 7))
    large_image, large_source = _make_lazy_image(large, "ZYX", chunks=(1, 6, 7))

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

    created_dirs = _record_temp_dirs(monkeypatch)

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
    assert created_dirs == []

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
        assert created_dirs == []

    low_budget(small_ws.total_bytes)
    with streaming_mode(True):
        result = dt_watershed_task(image=small_image, stacked=True, min_size=2)
        result.lazy_data[0].compute(scheduler="single-threaded")
        assert len(created_dirs) == 1
    _assert_bounded_requests(small_source, small.shape)


def test_streaming_stacked_watershed_refuses_blockwise_and_3d_nonstacked_before_reads(
    monkeypatch,
):
    data = np.zeros((3, 12, 14), dtype="float32") + 0.2
    lazy, source = _make_lazy_image(data, "ZYX")
    created_dirs = _record_temp_dirs(monkeypatch)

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
    assert created_dirs == []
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


def test_streaming_stacked_watershed_z_spanning_chunk_accounting_and_refusal(
    monkeypatch, low_budget
):
    shape = (4, 12, 14)
    data = np.zeros(shape, dtype="float32") + 0.2
    lazy, source = _make_lazy_image(data, "ZYX", chunks=(2, 6, 7))
    plane_voxels = shape[1] * shape[2]
    plane_ws = stacked_watershed_streaming_working_set((shape[1], shape[2]), np.float32)
    image_ws = check_dt_watershed_streaming(
        {
            "image": lazy,
            "stacked": True,
            "blockwise": False,
            "pixel_pitch": (1.0, 2.0, 3.0),
        }
    )
    # A Z-spanning chunk materializes two planes' worth of source data for a
    # single plane request, and admission includes that whole footprint.
    chunk_plane_voxels = 2 * plane_voxels
    assert image_ws.total_bytes > plane_ws.total_bytes
    assert image_ws.decoded_input == (
        plane_voxels * np.dtype(np.float32).itemsize
        + chunk_plane_voxels * np.dtype(np.float32).itemsize
    )

    created_dirs = _record_temp_dirs(monkeypatch)
    # Plane-only budget is insufficient once the chunk footprint is accounted.
    low_budget(plane_ws.total_bytes)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            dt_watershed_task(
                image=lazy,
                stacked=True,
                pixel_pitch=(1.0, 2.0, 3.0),
            )
        assert exc_info.value.task_name == "dt_watershed_task"
        assert "host memory budget" in exc_info.value.reason
    assert source.request_count == 0
    assert created_dirs == []

    # With the chunk-accounted budget, one plane read still materializes the
    # full intersecting Z-spanning chunk footprint; admission covers it.
    low_budget(image_ws.total_bytes)
    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            min_size=2,
            pixel_pitch=(1.0, 2.0, 3.0),
        )
        result.lazy_data[0].compute(scheduler="single-threaded")
        assert created_dirs and created_dirs[0].exists()
        plane_requests = source.requests
        assert plane_requests
        assert all(region[0].stop - region[0].start == 2 for region in plane_requests)
        assert sum(_region_volume(region) for region in plane_requests) == (
            chunk_plane_voxels
        )
        assert image_ws.decoded_input >= sum(
            _region_volume(region) * data.dtype.itemsize
            for region in plane_requests[:4]
        )
        result.release_runtime_resources()

    # Plane-aligned chunks keep the working unit fixed while Z grows.
    aligned_small, small_source = _make_lazy_image(
        np.zeros((3, *shape[1:]), dtype="float32"), "ZYX", chunks=(1, 6, 7)
    )
    aligned_large, large_source = _make_lazy_image(
        np.zeros((9, *shape[1:]), dtype="float32"), "ZYX", chunks=(1, 6, 7)
    )
    small_ws = check_dt_watershed_streaming({"image": aligned_small, "stacked": True})
    large_ws = check_dt_watershed_streaming({"image": aligned_large, "stacked": True})
    assert small_ws.total_bytes == large_ws.total_bytes == plane_ws.total_bytes
    assert small_source.request_count == 0
    assert large_source.request_count == 0


def test_streaming_stacked_watershed_t_spanning_chunk_accounting_and_lowered_budget_refusal(
    monkeypatch, low_budget
):
    rng = np.random.default_rng(27)
    shape = (4, 2, 12, 14)
    data = (rng.random(shape) * 0.8 + 0.1).astype("float32")
    lazy, source = _make_lazy_image(data, "TZYX", chunks=(2, 1, 6, 7), t_spacing=2.5)
    plane_voxels = shape[2] * shape[3]
    t_span = 2
    chunk_plane_voxels = t_span * plane_voxels
    plane_ws = stacked_watershed_streaming_working_set((shape[2], shape[3]), np.float32)
    chunk_ws = stacked_watershed_streaming_working_set(
        (shape[2], shape[3]),
        np.float32,
        source_chunk=(chunk_plane_voxels, np.dtype(np.float32).itemsize),
    )
    # The timepoint view drops T, but frame admission still accounts the full
    # T-spanning source chunk materialized by each plane read.
    timepoint_ws = check_dt_watershed_streaming(
        {
            "image": lazy.timepoint_view(0),
            "stacked": True,
            "blockwise": False,
            "pixel_pitch": (1.0, 2.0, 3.0),
        }
    )
    assert chunk_ws.total_bytes > plane_ws.total_bytes
    assert timepoint_ws.total_bytes == chunk_ws.total_bytes
    assert timepoint_ws.decoded_input == (
        plane_voxels * np.dtype(np.float32).itemsize
        + chunk_plane_voxels * np.dtype(np.float32).itemsize
    )

    created_dirs = _record_temp_dirs(monkeypatch)
    low_budget(chunk_ws.total_bytes)
    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            min_size=3,
            pixel_pitch=(1.0, 2.0, 3.0),
        )
        assert source.request_count == 0
        assert created_dirs == []

        # Lowering the budget after dispatch to the plane-only estimate must
        # still refuse before any T-spanning source chunk is read.
        low_budget(plane_ws.total_bytes)
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            result.lazy_data[0, 0].compute(scheduler="single-threaded")
        assert exc_info.value.task_name == "dt_watershed_task"
        assert "host memory budget" in exc_info.value.reason
        assert source.request_count == 0
        assert created_dirs == []

        # Restoring the T-chunk-accounted budget recovers and reads the full
        # spanning source chunk for every plane request.
        low_budget(chunk_ws.total_bytes)
        got = result.lazy_data.compute(scheduler="single-threaded")
        assert created_dirs and all(path.exists() for path in created_dirs)
        assert source.requests
        assert all(
            region[0].stop - region[0].start == t_span for region in source.requests
        )
        assert sum(_region_volume(region) for region in source.requests[:4]) == (
            chunk_plane_voxels
        )
        result.release_runtime_resources()
    assert all(not path.exists() for path in created_dirs)
    expected = _eager_parity(
        data,
        "TZYX",
        stacked=True,
        min_size=3,
        pixel_pitch=(1.0, 2.0, 3.0),
        t_spacing=2.5,
    )
    assert got.tobytes() == expected.tobytes()


def test_streaming_stacked_watershed_lowered_budget_refuses_staged_plane(
    monkeypatch, low_budget
):
    rng = np.random.default_rng(18)
    data = (rng.random((3, 12, 14)) * 0.8 + 0.1).astype("float32")
    lazy, source = _make_lazy_image(data, "ZYX", chunks=(1, 6, 7))
    ws = stacked_watershed_streaming_working_set((12, 14), np.float32)
    created_dirs = _record_temp_dirs(monkeypatch)
    low_budget(ws.total_bytes)
    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            min_size=3,
            pixel_pitch=(1.0, 2.0, 3.0),
        )
        first = result.lazy_data[0].compute(scheduler="single-threaded")
        assert first.shape == (12, 14)
        requests_before = source.request_count
        assert created_dirs and created_dirs[0].exists()

        # The plane is already staged, but a lowered budget still refuses
        # before serving the staged copy.
        low_budget(0)
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            result.lazy_data[0].compute(scheduler="single-threaded")
        assert exc_info.value.task_name == "dt_watershed_task"
        assert "host memory budget" in exc_info.value.reason
        assert source.request_count == requests_before

        # A budget restored above the working unit can serve the staged copy.
        low_budget(ws.total_bytes)
        again = result.lazy_data[0].compute(scheduler="single-threaded")
        assert again.tobytes() == first.tobytes()
        assert source.request_count == requests_before
        result.release_runtime_resources()
    assert not created_dirs[0].exists()


def test_streaming_nuclei_normalization_two_pass_bounded_shared_seam(monkeypatch):
    rng = np.random.default_rng(19)
    data = (rng.random((3, 12, 14)) * 200.0).astype("float32")
    lazy, source = _make_lazy_image(data, "ZYX", chunks=(1, 6, 7))
    bounds_calls = []
    normalize_calls = []
    real_bounds = streaming_module.compute_normalization_bounds
    real_normalize = streaming_module.normalize_01_with_bounds

    def spy_bounds(values, **kwargs):
        bounds_calls.append(kwargs)
        return real_bounds(values, **kwargs)

    def spy_normalize(values, minimum, maximum, **kwargs):
        normalize_calls.append((minimum, maximum))
        return real_normalize(values, minimum, maximum, **kwargs)

    monkeypatch.setattr(streaming_module, "compute_normalization_bounds", spy_bounds)
    monkeypatch.setattr(streaming_module, "normalize_01_with_bounds", spy_normalize)
    created_dirs = _record_temp_dirs(monkeypatch)
    expected = _eager_parity(
        data,
        "ZYX",
        stacked=True,
        min_size=3,
        threshold=0.3,
        is_nuclei_image=True,
        pixel_pitch=(1.0, 2.0, 3.0),
    )

    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            min_size=3,
            threshold=0.3,
            is_nuclei_image=True,
            pixel_pitch=(1.0, 2.0, 3.0),
        )
        result.lazy_data[0].compute(scheduler="single-threaded")

        # First pass: one bounded chunk reduction over all planes before any
        # plane processing read. Second pass: one plane read for processing.
        n_chunks = 3 * 2 * 2
        first_count = source.request_count
        assert first_count == n_chunks + 4
        bounds_requests = source.requests[:n_chunks]
        assert {region[0].start for region in bounds_requests} == {0, 1, 2}
        assert len(source.requests[n_chunks:]) == 4
        assert all(
            region[0].start == 0 and region[0].stop == 1
            for region in source.requests[n_chunks:]
        )
        full_volume = int(np.prod(data.shape))
        assert all(_region_volume(region) < full_volume for region in source.requests)
        assert len(bounds_calls) == 1
        assert len(normalize_calls) == 1
        assert created_dirs and created_dirs[0].exists()

        # Processing the next plane reuses the cached bounds and does not run
        # a second whole-source reduction.
        result.lazy_data[1].compute(scheduler="single-threaded")
        assert len(bounds_calls) == 1
        assert len(normalize_calls) == 2
        assert source.request_count == first_count + 4

        got = result.lazy_data.compute(scheduler="single-threaded")
        assert got.tobytes() == expected.tobytes()
        assert len(bounds_calls) == 1
        assert len(normalize_calls) == 3
        result.release_runtime_resources()
    assert not created_dirs[0].exists()


@pytest.mark.parametrize(
    "case",
    [
        "all_masked_out",
        "all_mask_true",
        "all_no_foreground",
        "all_segments_filtered",
    ],
)
def test_streaming_stacked_watershed_all_mask_and_all_filtered_edge_parity(case):
    rng = np.random.default_rng(20)
    data = (rng.random((3, 12, 14)) * 200.0).astype("float32")
    options = {
        "stacked": True,
        "min_size": 3,
        "pixel_pitch": (1.0, 2.0, 3.0),
        "is_nuclei_image": True,
    }
    if case == "all_masked_out":
        # boundary >= threshold everywhere: no foreground mask pixels.
        options["threshold"] = 0.0
    elif case == "all_mask_true":
        # threshold above the maximum boundary keeps every pixel in the mask.
        options["threshold"] = 2.0
    elif case == "all_segments_filtered":
        # min_size above every segment triggers the kernel's all-filtered
        # unseeded-minima fallback per plane; streaming must match it exactly.
        options["min_size"] = 1_000_000
    else:
        options["is_nuclei_image"] = False
        options["threshold"] = 0.5
        data = np.full(data.shape, 0.95, dtype="float32")
    lazy, source = _make_lazy_image(data, "ZYX")
    with streaming_mode(True):
        result = dt_watershed_task(image=lazy, **options)
        got = result.lazy_data.compute(scheduler="single-threaded")
        result.release_runtime_resources()
    expected = _eager_parity(data, "ZYX", **options)
    assert got.tobytes() == expected.tobytes()
    if case in ("all_masked_out", "all_no_foreground"):
        assert np.all(got == 0)
    if case == "all_segments_filtered":
        # The fallback still produces a non-empty segmentation in each plane.
        assert all(np.any(got[z] != 0) for z in range(got.shape[0]))
    _assert_bounded_requests(source, data.shape)


@pytest.mark.parametrize("pixel_pitch", [(1.0,), (1.0, 2.0, 3.0, 4.0)])
def test_streaming_stacked_watershed_refuses_invalid_pixel_pitch_before_reads(
    monkeypatch, pixel_pitch
):
    data = np.zeros((3, 8, 10), dtype="float32") + 0.2
    lazy, source = _make_lazy_image(data, "ZYX")
    created_dirs = _record_temp_dirs(monkeypatch)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            dt_watershed_task(
                image=lazy,
                stacked=True,
                pixel_pitch=pixel_pitch,
            )
        assert exc_info.value.task_name == "dt_watershed_task"
        assert "pixel_pitch" in exc_info.value.reason
        with pytest.raises(StreamingUnsupportedError):
            check_dt_watershed_streaming(
                {
                    "image": lazy,
                    "stacked": True,
                    "blockwise": False,
                    "pixel_pitch": pixel_pitch,
                }
            )
        registered = workflow_handler.func_registry.get_func("dt_watershed_task")
        with pytest.raises(StreamingUnsupportedError):
            registered(image=lazy, stacked=True, pixel_pitch=pixel_pitch)
    assert source.request_count == 0
    assert created_dirs == []


def test_streaming_stacked_watershed_preserves_full_metadata(monkeypatch):
    rng = np.random.default_rng(21)
    data = (rng.random((2, 2, 12, 14)) * 0.8 + 0.1).astype("float32")
    metadata = {
        "name": "custom_input",
        "t_spacing": 1.5,
        "voxel_size": (0.5, 1.25, 2.0),
        "original_voxel_size": (1.0, 1.0, 1.0),
        "source_file_name": "source.h5",
    }
    lazy, source = _make_lazy_image(data, "TZYX", **metadata)
    created_dirs = _record_temp_dirs(monkeypatch)
    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            min_size=3,
            pixel_pitch=(1.0, 2.0, 3.0),
        )
        got = result.lazy_data.compute(scheduler="single-threaded")
        assert len(created_dirs) == 2
        assert all(path.exists() for path in created_dirs)
        result.release_runtime_resources()
        assert all(not path.exists() for path in created_dirs)
    expected = _eager_parity(
        data,
        "TZYX",
        stacked=True,
        min_size=3,
        pixel_pitch=(1.0, 2.0, 3.0),
        **metadata,
    )
    assert got.tobytes() == expected.tobytes()
    assert result.name == "custom_input_dt_watershed"
    assert result.image_layout == ImageLayout.TZYX
    assert result.semantic_type == SemanticType.SEGMENTATION
    assert result.voxel_size == VoxelSize(voxels_size=(0.5, 1.25, 2.0))
    assert result.original_voxel_size == VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    assert result.source_file_name == "source.h5"
    assert result.properties.t_spacing == 1.5
    assert result.properties.t_unit == "s"
    assert result.shape == data.shape
    assert result.lazy_data.dtype == np.uint64
    assert "runtime_resources" not in result.properties.model_dump()
    _assert_bounded_requests(source, data.shape)


def test_streaming_stacked_watershed_runtime_resources_refuse_pickle_and_deepcopy():
    rng = np.random.default_rng(28)
    data = (rng.random((3, 12, 14)) * 0.8 + 0.1).astype("float32")
    lazy, _source = _make_lazy_image(data, "ZYX", chunks=(1, 6, 7))
    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            min_size=3,
            pixel_pitch=(1.0, 2.0, 3.0),
        )
        assert result.runtime_resources
        assert "runtime_resources" not in result.properties.model_dump()
        assert "runtime_resources" not in result.properties.model_dump_json()
        derived = result.derive_new(result.lazy_data, name=f"{result.name}_derived")
        assert derived.name == f"{result.name}_derived"
        assert derived.runtime_resources == result.runtime_resources
        shallow = copy.copy(result)
        assert shallow.name == result.name
        assert shallow.properties == result.properties
        assert shallow.lazy_data is result.lazy_data
        assert shallow.runtime_resources == result.runtime_resources
        assert copy.copy(result.lazy_data) is not None

        for operation in (
            lambda: pickle.dumps(result),
            lambda: pickle.dumps(result.lazy_data),
            lambda: pickle.dumps(result.lazy_data.__dask_graph__()),
            lambda: copy.deepcopy(result),
            lambda: copy.deepcopy(result.lazy_data.__dask_graph__()),
        ):
            with pytest.raises(TypeError, match="runtime-only") as exc_info:
                operation()
            assert "cannot be pickled or deep-copied" in str(exc_info.value)

        result.release_runtime_resources()
        derived.release_runtime_resources()
        shallow.release_runtime_resources()


def test_streaming_stacked_watershed_state_shares_releaseable_runtime_adapter(
    monkeypatch,
):
    rng = np.random.default_rng(29)
    data = (rng.random((3, 12, 14)) * 0.8 + 0.1).astype("float32")
    lazy, _source = _make_lazy_image(data, "ZYX", chunks=(1, 6, 7))
    created_dirs = _record_temp_dirs(monkeypatch)
    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            min_size=3,
            pixel_pitch=(1.0, 2.0, 3.0),
        )
        result.lazy_data[0].compute(scheduler="single-threaded")
        assert len(created_dirs) == 1 and created_dirs[0].exists()
        # A second image constructed from the same lazy array attaches the
        # release()-able staged state through the shared RuntimeResources
        # adapter. Releasing one consumer must not close the staged store
        # while the other still holds its lease.
        second = PanSegImage(result.lazy_data, result.properties)
        assert second.runtime_resources == result.runtime_resources
        result.release_runtime_resources()
        assert created_dirs[0].exists()
        second.lazy_data[0].compute(scheduler="single-threaded")
        second.release_runtime_resources()
        assert not created_dirs[0].exists()


def test_headless_streaming_dt_watershed_task_success():
    rng = np.random.default_rng(22)
    data = (rng.random((3, 12, 14)) * 0.8 + 0.1).astype("float32")
    lazy, source = _make_lazy_image(data, "ZYX")
    expected = _eager_parity(
        data,
        "ZYX",
        stacked=True,
        min_size=3,
        pixel_pitch=(1.0, 2.0, 3.0),
    )
    registered = workflow_handler.func_registry.get_func("dt_watershed_task")
    with streaming_mode(True):
        result = registered(
            image=lazy,
            stacked=True,
            min_size=3,
            pixel_pitch=(1.0, 2.0, 3.0),
        )
        assert result.is_lazy
        assert source.request_count == 0
        got = result.lazy_data.compute(scheduler="single-threaded")
        result.release_runtime_resources()
    assert got.tobytes() == expected.tobytes()
    _assert_bounded_requests(source, data.shape)


def test_streaming_stacked_watershed_concurrent_multiple_plane_compute():
    rng = np.random.default_rng(23)
    data = (rng.random((5, 12, 14)) * 0.8 + 0.1).astype("float32")
    lazy, source = _make_lazy_image(data, "ZYX", chunks=(1, 6, 7))
    expected = _eager_parity(
        data,
        "ZYX",
        stacked=True,
        min_size=3,
        pixel_pitch=(1.0, 2.0, 3.0),
    )
    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            min_size=3,
            pixel_pitch=(1.0, 2.0, 3.0),
        )

        def fetch(index):
            return result.lazy_data[index].compute(scheduler="single-threaded")

        requested = [4, 1, 3, 0, 2]
        with ThreadPoolExecutor(max_workers=4) as pool:
            planes = list(pool.map(fetch, requested))
        for index, plane in zip(requested, planes):
            assert plane.tobytes() == expected[index].tobytes()
        # Each plane is computed and read from the source exactly once despite
        # out-of-order concurrent requests; later requests hit the staged store.
        assert source.request_count == 5 * 2 * 2
        requests_before = source.request_count
        again = list(ThreadPoolExecutor(max_workers=3).map(fetch, [2, 4, 0]))
        assert [plane.tobytes() for plane in again] == [
            expected[2].tobytes(),
            expected[4].tobytes(),
            expected[0].tobytes(),
        ]
        assert source.request_count == requests_before
        result.release_runtime_resources()
    _assert_bounded_requests(source, data.shape)


def test_streaming_stacked_watershed_staged_store_cleanup_on_success(monkeypatch):
    rng = np.random.default_rng(24)
    data = (rng.random((3, 12, 14)) * 0.8 + 0.1).astype("float32")
    lazy, _source = _make_lazy_image(data, "ZYX", chunks=(1, 6, 7))
    created_dirs = _record_temp_dirs(monkeypatch)
    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            min_size=3,
            pixel_pitch=(1.0, 2.0, 3.0),
        )
        result.lazy_data.compute(scheduler="single-threaded")
        assert len(created_dirs) == 1
        assert created_dirs[0].exists()
        # Explicit context-manager release cleans the staged intermediate.
        with result:
            assert created_dirs[0].exists()
        assert not created_dirs[0].exists()
        with pytest.raises(RuntimeError, match="released"):
            result.lazy_data[0].compute(scheduler="single-threaded")

    # Explicit release API is idempotent and also cleans after successful use.
    created_dirs.clear()
    with streaming_mode(True):
        result = dt_watershed_task(
            image=lazy,
            stacked=True,
            min_size=3,
            pixel_pitch=(1.0, 2.0, 3.0),
        )
        result.lazy_data[0].compute(scheduler="single-threaded")
        assert len(created_dirs) == 1 and created_dirs[0].exists()
        result.release_runtime_resources()
        result.release_runtime_resources()
    assert not created_dirs[0].exists()


def test_streaming_stacked_watershed_staged_store_cleanup_on_failure_and_cancel(
    monkeypatch,
):
    class _Cancelled(BaseException):
        pass

    rng = np.random.default_rng(25)
    data = (rng.random((4, 12, 14)) * 0.8 + 0.1).astype("float32")
    created_dirs = _record_temp_dirs(monkeypatch)
    real_kernel = streaming_module.distance_transform_watershed

    for error in (RuntimeError("kernel failure"), _Cancelled()):
        calls = {"n": 0}

        def failing_kernel(*args, _error=error, _calls=calls, **kwargs):
            _calls["n"] += 1
            if _calls["n"] == 2:
                raise _error
            return real_kernel(*args, **kwargs)

        monkeypatch.setattr(
            streaming_module, "distance_transform_watershed", failing_kernel
        )
        created_dirs.clear()
        lazy, source = _make_lazy_image(data, "ZYX", chunks=(1, 6, 7))
        with streaming_mode(True):
            result = dt_watershed_task(
                image=lazy,
                stacked=True,
                min_size=3,
                pixel_pitch=(1.0, 2.0, 3.0),
            )
            with pytest.raises(type(error)) as exc_info:
                result.lazy_data[1].compute(scheduler="single-threaded")
            assert exc_info.value is error
            assert len(created_dirs) == 1
            assert not created_dirs[0].exists()
            requests_after_error = source.request_count
            # The failed/cancelled state refuses further work and does not
            # recreate or read anything.
            with pytest.raises(type(error)):
                result.lazy_data[0].compute(scheduler="single-threaded")
            assert source.request_count == requests_after_error
            assert all(not path.exists() for path in created_dirs)


def test_streaming_stacked_watershed_staged_store_cleanup_on_gc(monkeypatch):
    rng = np.random.default_rng(26)
    data = (rng.random((3, 12, 14)) * 0.8 + 0.1).astype("float32")
    lazy, _source = _make_lazy_image(data, "ZYX", chunks=(1, 6, 7))
    created_dirs = _record_temp_dirs(monkeypatch)

    def produce_and_drop():
        with streaming_mode(True):
            result = dt_watershed_task(
                image=lazy,
                stacked=True,
                min_size=3,
                pixel_pitch=(1.0, 2.0, 3.0),
            )
            result.lazy_data[0].compute(scheduler="single-threaded")
            assert len(created_dirs) == 1
            assert created_dirs[0].exists()
            return

    produce_and_drop()
    gc.collect()
    gc.collect()
    assert len(created_dirs) == 1
    assert not created_dirs[0].exists()
