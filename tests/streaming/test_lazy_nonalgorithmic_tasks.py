"""Ticket 24: lazy streaming behavior of non-algorithmic tasks.

Covers cropping, metadata-only voxel/time edits, channel merging and
pointwise image-pair arithmetic: laziness and zero graph-construction reads,
bounded intersecting-chunk reads, mixed chunk grids, ordering/compatibility,
per-timepoint vs still broadcast, clipping/constants/NaNs, bounded
normalization reduction/apply passes, and dispatch refusals before reads.
"""

from collections import Counter

import numpy as np
import pytest

from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
)
from panseg.core.streaming import (
    StreamingCapability,
    StreamingUnsupportedError,
    WorkingSet,
    streaming_mode,
)
from panseg.functionals.dataprocessing import process_images
from panseg.io.voxelsize import VoxelSize
from panseg.tasks import task_tracker, timepoint_map
from panseg.tasks.dataprocessing_tasks import (
    image_cropping_task,
    image_pair_operation_task,
    set_t_spacing_task,
    set_voxel_size_task,
)
from panseg.tasks.io_tasks import merge_channels_task
from panseg.tasks.workflow_handler import Task_message, workflow_handler
from tests.streaming.lazy_source import SliceLoggedSource


@pytest.fixture(autouse=True)
def _clean_workflow_state():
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


def make_lazy_image(
    data,
    layout="YX",
    *,
    chunks=None,
    name="image",
    semantic_type=SemanticType.RAW,
    voxel_size=None,
    t_spacing=None,
):
    data = np.asarray(data)
    source = SliceLoggedSource(data)
    if chunks is None:
        chunks = tuple(max(1, size // 2) for size in data.shape)
    array = source.to_dask(chunks=chunks)
    voxel_size = voxel_size or VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        image_layout=ImageLayout(layout),
        original_voxel_size=voxel_size,
        t_spacing=t_spacing,
    )
    return PanSegImage(array, properties), source


def make_eager_image(
    data,
    layout="YX",
    *,
    name="image",
    semantic_type=SemanticType.RAW,
    voxel_size=None,
    t_spacing=None,
):
    voxel_size = voxel_size or VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        image_layout=ImageLayout(layout),
        original_voxel_size=voxel_size,
        t_spacing=t_spacing,
    )
    return PanSegImage(np.asarray(data), properties)


def _is_full_region(region, shape):
    return all(
        entry.start in (None, 0)
        and entry.stop in (None, extent)
        and entry.step in (None, 1)
        for entry, extent in zip(region, shape)
    )


def _region_key(region):
    return tuple((entry.start, entry.stop) for entry in region)


# --- Cropping ---


def test_streaming_crop_reads_only_intersecting_chunks_and_matches_eager():
    data = np.arange(6 * 8 * 10, dtype=np.float32).reshape(6, 8, 10)
    chunks = (2, 4, 5)
    image, source = make_lazy_image(data, "ZYX", chunks=chunks, name="volume")
    eager = make_eager_image(data, "ZYX", name="volume")
    rectangle = np.array(
        [[1, 1, 1], [1, 1, 5], [1, 5, 5], [1, 5, 1]],
    )
    crop_z = (1, 3)

    with streaming_mode(True):
        cropped = image_cropping_task(image=image, rectangle=rectangle, crop_z=crop_z)
    with streaming_mode(False):
        expected = image_cropping_task(image=eager, rectangle=rectangle, crop_z=crop_z)

    assert source.request_count == 0
    assert cropped.is_lazy
    assert cropped.shape == expected.shape == (2, 4, 4)
    assert cropped.image_layout == expected.image_layout == ImageLayout.ZYX
    assert cropped.name == expected.name == "volume_cropped"
    assert cropped.properties.t_spacing == expected.properties.t_spacing

    computed = cropped.lazy_data.compute(scheduler="single-threaded")
    np.testing.assert_array_equal(computed, expected.get_data())
    assert source.request_count > 0
    for region in source.requests:
        assert not _is_full_region(region, data.shape)
        # z crop (1, 3) intersects only source chunks [0, 2) and [2, 4).
        assert region[0].start in (0, 2) and region[0].stop in (2, 4)
        # spatial axis2 rectangle [1, 5) never touches the [5, 10) chunk.
        assert region[2].start == 0 and region[2].stop == 5


def test_streaming_one_z_crop_squeezes_like_eager_and_reads_one_z_chunk():
    data = np.arange(6 * 8 * 10, dtype=np.float32).reshape(6, 8, 10)
    image, source = make_lazy_image(data, "ZYX", chunks=(2, 4, 5), name="volume")
    eager = make_eager_image(data, "ZYX", name="volume")

    with streaming_mode(True):
        cropped = image_cropping_task(image=image, crop_z=(2, 3))
    with streaming_mode(False):
        expected = image_cropping_task(image=eager, crop_z=(2, 3))

    # Singleton Z behavior is retained: ZYX with one Z becomes YX.
    assert cropped.image_layout == expected.image_layout == ImageLayout.YX
    assert cropped.shape == expected.shape == (8, 10)
    assert cropped.name == expected.name
    assert source.request_count == 0

    np.testing.assert_array_equal(
        cropped.lazy_data.compute(scheduler="single-threaded"),
        expected.get_data(),
    )
    assert source.request_count > 0
    for region in source.requests:
        assert not _is_full_region(region, data.shape)
        # Only the source Z chunk [2, 4) is read for the one-Z crop at z=2.
        assert region[0].start == 2 and region[0].stop == 4


def test_streaming_timeseries_crop_preserves_t_and_matches_eager(tmp_path):
    data = np.arange(3 * 6 * 8 * 10, dtype=np.float32).reshape(3, 6, 8, 10)
    image, source = make_lazy_image(
        data,
        "TZYX",
        chunks=(1, 2, 4, 5),
        name="series",
        t_spacing=2.5,
    )
    eager = make_eager_image(data, "TZYX", name="series", t_spacing=2.5)
    rectangle = np.array(
        [[1, 1, 1], [1, 1, 5], [1, 5, 5], [1, 5, 1]],
    )

    with streaming_mode(True):
        cropped = image_cropping_task(image=image, rectangle=rectangle, crop_z=(1, 3))
    with streaming_mode(False):
        expected = image_cropping_task(image=eager, rectangle=rectangle, crop_z=(1, 3))

    assert source.request_count == 0
    assert cropped.is_lazy
    assert cropped.image_layout == expected.image_layout == ImageLayout.TZYX
    assert cropped.shape == expected.shape == (3, 2, 4, 4)
    assert cropped.name == expected.name == "series_cropped"
    assert cropped.properties.t_spacing == expected.properties.t_spacing == 2.5
    np.testing.assert_array_equal(
        cropped.lazy_data.compute(scheduler="single-threaded"),
        expected.get_data(),
    )
    for region in source.requests:
        assert not _is_full_region(region, data.shape)
        assert region[1].start in (0, 2) and region[1].stop in (2, 4)


def test_streaming_one_z_crop_timeseries_squeezes_z_not_t():
    data = np.zeros((3, 6, 8, 10), dtype=np.float32)
    for t in range(3):
        data[t] = t + 1
    image, source = make_lazy_image(
        data, "TZYX", chunks=(1, 2, 4, 5), name="series", t_spacing=1.5
    )

    with streaming_mode(True):
        cropped = image_cropping_task(image=image, crop_z=(1, 2))

    assert cropped.is_lazy
    assert cropped.image_layout == ImageLayout.TYX
    assert cropped.shape == (3, 8, 10)
    assert cropped.properties.t_spacing == 1.5
    assert source.request_count == 0
    computed = cropped.lazy_data.compute(scheduler="single-threaded")
    np.testing.assert_array_equal(computed, data[:, 1])


def test_streaming_yx_crop_happy_path_reads_only_intersecting_chunks():
    data = np.arange(8 * 10, dtype=np.float32).reshape(8, 10)
    image, source = make_lazy_image(data, "YX", chunks=(4, 5), name="plane")
    eager = make_eager_image(data, "YX", name="plane")
    rectangle = np.array([[1, 1], [1, 5], [5, 5], [5, 1]])

    with streaming_mode(True):
        cropped = image_cropping_task(image=image, rectangle=rectangle)
    with streaming_mode(False):
        expected = image_cropping_task(image=eager, rectangle=rectangle)

    assert source.request_count == 0
    assert cropped.is_lazy
    assert cropped.image_layout == expected.image_layout == ImageLayout.YX
    assert cropped.shape == expected.shape == (4, 4)
    assert cropped.name == expected.name == "plane_cropped"
    np.testing.assert_array_equal(
        cropped.lazy_data.compute(scheduler="single-threaded"),
        expected.get_data(),
    )
    assert source.request_count > 0
    for region in source.requests:
        assert not _is_full_region(region, data.shape)
        # The X crop [1, 5) never touches the [5, 10) source chunk.
        assert region[1].start == 0 and region[1].stop == 5


def test_streaming_tyx_crop_happy_path_preserves_t_without_split_timepoints(
    monkeypatch,
):
    data = np.arange(3 * 8 * 10, dtype=np.float32).reshape(3, 8, 10)
    image, source = make_lazy_image(
        data,
        "TYX",
        chunks=(1, 4, 5),
        name="series",
        t_spacing=2.5,
    )
    eager = make_eager_image(data, "TYX", name="series", t_spacing=2.5)
    rectangle = np.array([[1, 1], [1, 5], [5, 5], [5, 1]])

    def fail_split(*args, **kwargs):
        raise AssertionError("streaming whole-image crop must not split timepoints")

    with monkeypatch.context() as scoped:
        scoped.setattr(PanSegImage, "split_timepoints", fail_split)
        with streaming_mode(True):
            cropped = image_cropping_task(image=image, rectangle=rectangle)
    with streaming_mode(False):
        expected = image_cropping_task(image=eager, rectangle=rectangle)

    assert source.request_count == 0
    assert cropped.is_lazy
    assert cropped.image_layout == expected.image_layout == ImageLayout.TYX
    assert cropped.shape == expected.shape == (3, 4, 4)
    assert cropped.name == expected.name == "series_cropped"
    assert cropped.properties.t_spacing == expected.properties.t_spacing == 2.5
    np.testing.assert_array_equal(
        cropped.lazy_data.compute(scheduler="single-threaded"),
        expected.get_data(),
    )
    for region in source.requests:
        assert not _is_full_region(region, data.shape)
        # The X crop [1, 5) never touches the [5, 10) source chunk.
        assert region[2].start == 0 and region[2].stop == 5


# --- Metadata-only edits ---


def test_streaming_set_voxel_size_is_metadata_only_and_no_frame_split(monkeypatch):
    data = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    image, source = make_lazy_image(
        data, "TYX", chunks=(1, 2, 3), name="series", t_spacing=4.0
    )

    def fail(*args, **kwargs):
        raise AssertionError("metadata-only streaming must not split or read pixels")

    monkeypatch.setattr(PanSegImage, "split_timepoints", fail)
    monkeypatch.setattr(PanSegImage, "materialize_data", fail)
    monkeypatch.setattr(PanSegImage, "get_data", fail)

    with streaming_mode(True):
        result = set_voxel_size_task(image=image, voxel_size=(0.5, 0.25, 0.125))

    assert result.is_lazy
    assert result.lazy_data is image.lazy_data
    assert result.voxel_size == VoxelSize(voxels_size=(0.5, 0.25, 0.125))
    assert result.original_voxel_size == VoxelSize(voxels_size=(0.5, 0.25, 0.125))
    assert result.image_layout == ImageLayout.TYX
    assert result.shape == (3, 4, 5)
    assert result.properties.t_spacing == 4.0
    assert result.name == "series_set_voxel_size"
    assert source.request_count == 0


def test_streaming_set_t_spacing_preserves_spacing_rules_without_reads(
    monkeypatch, caplog
):
    data = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    known, known_source = make_lazy_image(
        data, "TYX", chunks=(1, 2, 3), name="series", t_spacing=10.0
    )
    unknown, unknown_source = make_lazy_image(
        data, "TYX", chunks=(1, 2, 3), name="series", t_spacing=None
    )

    def fail(*args, **kwargs):
        raise AssertionError("metadata-only streaming must not split or read pixels")

    with monkeypatch.context() as scoped:
        scoped.setattr(PanSegImage, "split_timepoints", fail)
        scoped.setattr(PanSegImage, "materialize_data", fail)
        scoped.setattr(PanSegImage, "get_data", fail)

        with streaming_mode(True):
            set_value = set_t_spacing_task(image=known, t_spacing=500.0, t_unit="ms")
            cleared_known = set_t_spacing_task(image=known, t_spacing=None)
            cleared_unknown = set_t_spacing_task(image=unknown, t_spacing=None)

    assert set_value.properties.t_spacing == 0.5
    assert set_value.lazy_data is known.lazy_data
    # Known spacing set to None keeps the shared input spacing and warns.
    assert cleared_known.properties.t_spacing == 10.0
    assert "shared t_spacing" in caplog.text
    assert cleared_known.name == "series_set_t_spacing"
    # Unknown spacing stays unknown with no fallback warning.
    caplog.clear()
    with streaming_mode(True):
        cleared_unknown_again = set_t_spacing_task(image=unknown, t_spacing=None)
    assert cleared_unknown_again.properties.t_spacing is None
    assert "shared t_spacing" not in caplog.text
    assert cleared_unknown.properties.t_spacing is None
    assert known_source.request_count == 0
    assert unknown_source.request_count == 0

    # Eager regression: the same known->None behavior and warning is kept.
    eager = make_eager_image(data, "TYX", name="series", t_spacing=10.0)
    caplog.clear()
    with streaming_mode(False):
        eager_cleared = set_t_spacing_task(image=eager, t_spacing=None)
    assert eager_cleared.properties.t_spacing == 10.0
    assert "shared t_spacing" in caplog.text


def test_metadata_still_image_can_clear_known_spacing_in_streaming():
    data = np.arange(4 * 5, dtype=np.float32).reshape(4, 5)
    image, source = make_lazy_image(
        data, "YX", chunks=(2, 3), name="still", t_spacing=5.0
    )
    with streaming_mode(True):
        result = set_t_spacing_task(image=image, t_spacing=None)
    assert result.properties.t_spacing is None
    assert result.is_lazy
    assert source.request_count == 0


# --- Channel merging ---


def test_streaming_merge_mixed_chunks_order_metadata_and_skips_other_channels():
    left_data = np.arange(4 * 6, dtype=np.float32).reshape(4, 6)
    right_data = np.arange(4 * 6, dtype=np.float32).reshape(4, 6) + 100.0
    left, left_source = make_lazy_image(left_data, "YX", chunks=(2, 3), name="left")
    right, right_source = make_lazy_image(right_data, "YX", chunks=(1, 2), name="right")

    with streaming_mode(True):
        # Lexical keyword key order: image_a (right) before image_b (left).
        merged = merge_channels_task(image_b=left, image_a=right)

    assert left_source.request_count == 0
    assert right_source.request_count == 0
    assert merged.is_lazy
    assert merged.image_layout == ImageLayout.CYX
    assert merged.shape == (2, 4, 6)
    assert merged.voxel_size == left.voxel_size
    assert merged.semantic_type == left.semantic_type

    # Reading one output channel reads only that channel's input source.
    right_source.reset()
    left_source.reset()
    channel0 = merged.lazy_data[0].compute(scheduler="single-threaded")
    np.testing.assert_array_equal(channel0, right_data)
    assert right_source.request_count > 0
    assert left_source.request_count == 0

    right_source.reset()
    left_source.reset()
    channel1 = merged.lazy_data[1].compute(scheduler="single-threaded")
    np.testing.assert_array_equal(channel1, left_data)
    assert left_source.request_count > 0
    assert right_source.request_count == 0

    np.testing.assert_array_equal(
        merged.lazy_data.compute(scheduler="single-threaded"),
        np.stack([right_data, left_data], axis=0),
    )
    for region in right_source.requests + left_source.requests:
        assert not _is_full_region(region, left_data.shape)


def test_streaming_merge_preserves_timeaxis_and_channelaxis_positions():
    data = np.arange(3 * 4 * 6, dtype=np.float32).reshape(3, 4, 6)
    first, first_source = make_lazy_image(
        data,
        "TYX",
        chunks=(1, 2, 3),
        name="first",
        t_spacing=2.0,
    )
    second, second_source = make_lazy_image(
        data + 50.0,
        "TYX",
        chunks=(2, 1, 2),
        name="second",
        t_spacing=2.0,
    )

    with streaming_mode(True):
        merged = merge_channels_task(image_0=first, image_1=second)

    assert merged.is_lazy
    assert merged.image_layout == ImageLayout.TCYX
    assert merged.shape == (3, 2, 4, 6)
    assert merged.properties.t_spacing == 2.0
    assert first_source.request_count == second_source.request_count == 0
    expected = np.stack([data, data + 50.0], axis=1)
    np.testing.assert_array_equal(
        merged.lazy_data.compute(scheduler="single-threaded"), expected
    )


def test_streaming_single_input_merge_is_metadata_only_zero_working_set(low_budget):
    data = np.arange(4 * 6, dtype=np.uint16).reshape(4, 6)
    image, source = make_lazy_image(data, "YX", chunks=(2, 3), name="only")
    low_budget(0)

    with streaming_mode(True):
        merged = merge_channels_task(image_0=image)

    assert merged.is_lazy
    assert merged.lazy_data is image.lazy_data
    assert merged.name == "only_merged"
    assert source.request_count == 0


def test_streaming_merge_working_set_accounts_for_promoted_output_dtype(low_budget):
    base = np.arange(4 * 6)
    left_data = (base % 5).astype(np.uint8).reshape(4, 6)
    right_data = ((base + 1) % 4).astype(np.int8).reshape(4, 6)
    left, left_source = make_lazy_image(left_data, "YX", chunks=(2, 3), name="left")
    right, right_source = make_lazy_image(right_data, "YX", chunks=(2, 3), name="right")
    # One 2x3 chunk is 6 voxels: decoded inputs are 6 bytes each while the
    # mixed uint8/int8 stack promotes to int16 (12 output bytes per block).
    low_budget(17)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            merge_channels_task(image_0=left, image_1=right)
        assert exc_info.value.task_name == "merge_channels_task"
        assert "output_buffers=12" in exc_info.value.reason

    assert left_source.request_count == right_source.request_count == 0
    low_budget(18)
    with streaming_mode(True):
        merged = merge_channels_task(image_0=left, image_1=right)
    assert merged.is_lazy
    assert merged.lazy_data.dtype == np.dtype(np.int16)
    assert left_source.request_count == right_source.request_count == 0


def test_streaming_merge_compatibility_refusals_before_reads():
    data = np.arange(4 * 6, dtype=np.float32).reshape(4, 6)
    left, left_source = make_lazy_image(data, "YX", name="left")
    right, right_source = make_lazy_image(data, "YX", name="right")
    prediction, prediction_source = make_lazy_image(
        data,
        "YX",
        name="prediction",
        semantic_type=SemanticType.PREDICTION,
    )
    mismatched_shape, mismatched_source = make_lazy_image(
        data[:, :5], "YX", name="mismatched"
    )

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc:
            merge_channels_task(image_0=left, image_1=prediction)
        assert exc.value.task_name == "merge_channels_task"
        registered = workflow_handler.func_registry.get_func("merge_channels_task")
        with pytest.raises(StreamingUnsupportedError) as registered_exc:
            registered(image_0=left, image_1=prediction)
        assert registered_exc.value.task_name == "merge_channels_task"
        with pytest.raises(StreamingUnsupportedError) as shape_exc:
            merge_channels_task(image_0=left, image_1=mismatched_shape)
        assert shape_exc.value.task_name == "merge_channels_task"

    assert (
        left_source.request_count
        == right_source.request_count
        == prediction_source.request_count
        == mismatched_source.request_count
        == 0
    )


# --- Pointwise image-pair operations ---


@pytest.mark.parametrize("operation", ["add", "multiply", "subtract", "divide", "max"])
def test_streaming_pair_all_normalization_clip_modes_match_eager(operation):
    data1 = np.linspace(1.0, 5.0, 4 * 6, dtype=np.float32).reshape(4, 6)
    data2 = np.linspace(0.5, 3.0, 4 * 6, dtype=np.float32).reshape(4, 6)
    image1, source1 = make_lazy_image(data1, "YX", chunks=(2, 3), name="one")
    image2, source2 = make_lazy_image(data2, "YX", chunks=(1, 2), name="two")

    for normalize_input in (False, True):
        for clip_output in (False, True):
            for normalize_output in (False, True):
                source1.reset()
                source2.reset()
                with streaming_mode(True):
                    result = image_pair_operation_task(
                        image1=image1,
                        image2=image2,
                        operation=operation,
                        normalize_input=normalize_input,
                        clip_output=clip_output,
                        normalize_output=normalize_output,
                    )
                assert result.is_lazy
                assert result.name == f"one_{operation}_two"
                assert source1.request_count == source2.request_count == 0
                expected = process_images(
                    data1,
                    data2,
                    operation=operation,
                    normalize_input=normalize_input,
                    clip_output=clip_output,
                    normalize_output=normalize_output,
                )
                computed = result.lazy_data.compute(scheduler="single-threaded")
                assert computed.dtype == expected.dtype
                np.testing.assert_allclose(computed, expected, equal_nan=True)
                assert source1.request_count > 0
                assert source2.request_count > 0
                for region in source1.requests + source2.requests:
                    assert not _is_full_region(region, data1.shape)


def test_streaming_pair_chunk_alignment_is_union_of_input_boundaries():
    data1 = np.arange(4 * 6, dtype=np.float32).reshape(4, 6)
    data2 = data1 + 1.0
    image1, _ = make_lazy_image(data1, "YX", chunks=(2, 3))
    image2, _ = make_lazy_image(data2, "YX", chunks=(1, 2))

    with streaming_mode(True):
        result = image_pair_operation_task(
            image1=image1,
            image2=image2,
            operation="add",
            normalize_output=False,
        )

    assert result.lazy_data.chunks == ((1, 1, 1, 1), (2, 1, 1, 2))
    np.testing.assert_array_equal(
        result.lazy_data.compute(scheduler="single-threaded"),
        data1 + data2,
    )


@pytest.mark.parametrize("operation", ["add", "multiply", "subtract", "divide", "max"])
def test_streaming_pair_constants_nans_and_clipping(operation):
    constant1 = np.full((4, 4), 7.0, dtype=np.float32)
    constant2 = np.full((4, 4), 2.0, dtype=np.float32)
    nan_data = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32)
    cases = [
        (constant1, constant2, False, True, True),
        (constant1, constant2, True, True, True),
        (nan_data, nan_data[::-1].copy(), True, True, True),
        (nan_data, nan_data, False, False, True),
        (
            np.array([[10, 20], [30, 40]], dtype=np.uint16),
            np.array([[1, 2], [3, 4]], dtype=np.uint16),
            True,
            True,
            True,
        ),
    ]
    for data1, data2, clip_output, normalize_input, normalize_output in cases:
        chunks1 = tuple(max(1, size // 2) for size in data1.shape)
        chunks2 = tuple(max(1, size // 2) for size in data2.shape)
        image1, source1 = make_lazy_image(data1, "YX", chunks=chunks1, name="one")
        image2, source2 = make_lazy_image(data2, "YX", chunks=chunks2, name="two")
        with streaming_mode(True):
            result = image_pair_operation_task(
                image1=image1,
                image2=image2,
                operation=operation,
                normalize_input=normalize_input,
                clip_output=clip_output,
                normalize_output=normalize_output,
            )
        assert source1.request_count == source2.request_count == 0
        expected = process_images(
            data1,
            data2,
            operation=operation,
            normalize_input=normalize_input,
            clip_output=clip_output,
            normalize_output=normalize_output,
        )
        computed = result.lazy_data.compute(scheduler="single-threaded")
        assert computed.dtype == expected.dtype
        np.testing.assert_allclose(computed, expected, equal_nan=True)


@pytest.mark.parametrize(
    "normalize_input, normalize_output, passes",
    [
        (False, False, 1),
        (True, False, 2),
        (False, True, 2),
        (True, True, 3),
    ],
)
def test_streaming_pair_normalization_reduction_is_bounded(
    normalize_input, normalize_output, passes
):
    data1 = np.linspace(1.0, 8.0, 4 * 6, dtype=np.float32).reshape(4, 6)
    data2 = np.linspace(2.0, 4.0, 4 * 6, dtype=np.float32).reshape(4, 6)
    chunks = (2, 3)
    # 4 source blocks each.
    blocks = 4
    image1, source1 = make_lazy_image(data1, "YX", chunks=chunks, name="one")
    image2, source2 = make_lazy_image(data2, "YX", chunks=chunks, name="two")

    with streaming_mode(True):
        result = image_pair_operation_task(
            image1=image1,
            image2=image2,
            operation="add",
            normalize_input=normalize_input,
            normalize_output=normalize_output,
        )
    assert source1.request_count == source2.request_count == 0
    assert result.is_lazy

    computed = result.lazy_data.compute(scheduler="single-threaded")
    expected = process_images(
        data1,
        data2,
        operation="add",
        normalize_input=normalize_input,
        normalize_output=normalize_output,
    )
    np.testing.assert_allclose(computed, expected)

    # One reduction pass per normalization domain plus one apply pass; every
    # source chunk is read at most `passes` times, never as a full array.
    assert source1.request_count == passes * blocks
    assert source2.request_count == passes * blocks
    counts1 = Counter(_region_key(region) for region in source1.requests)
    counts2 = Counter(_region_key(region) for region in source2.requests)
    assert max(counts1.values()) <= passes
    assert max(counts2.values()) <= passes
    for region in source1.requests + source2.requests:
        assert not _is_full_region(region, data1.shape)


def test_streaming_pair_timeseries_broadcast_and_per_timepoint_normalization():
    ramp = np.arange(4 * 6, dtype=np.float32).reshape(4, 6) / 23.0
    timeseries_data = np.stack([ramp, 2.0 * ramp + 5.0, ramp * 0.5])
    still_data = np.zeros((4, 6), dtype=np.float32)
    timeseries, ts_source = make_lazy_image(
        timeseries_data,
        "TYX",
        chunks=(1, 2, 3),
        name="drift",
        t_spacing=3.0,
    )
    still, still_source = make_lazy_image(
        still_data, "YX", chunks=(2, 3), name="static"
    )

    with streaming_mode(True):
        result = image_pair_operation_task(
            image1=timeseries,
            image2=still,
            operation="add",
            normalize_input=True,
            normalize_output=True,
        )

    assert result.is_lazy
    assert result.is_timeseries
    assert result.image_layout == ImageLayout.TYX
    assert result.shape == timeseries_data.shape
    assert result.name == "drift_add_static"
    assert result.properties.t_spacing == 3.0
    assert ts_source.request_count == still_source.request_count == 0

    computed = result.lazy_data.compute(scheduler="single-threaded")
    expected = np.stack(
        [
            process_images(
                timeseries_data[t],
                still_data,
                operation="add",
                normalize_input=True,
                normalize_output=True,
            )
            for t in range(3)
        ]
    )
    np.testing.assert_allclose(computed, expected)
    for region in ts_source.requests + still_source.requests:
        assert not _is_full_region(region, timeseries_data.shape[-2:])
    assert ts_source.request_count > 0
    assert still_source.request_count > 0


# --- Dispatch refusals and working-set declarations ---


def test_streaming_dispatch_refusals_before_reads():
    data = np.arange(4 * 6, dtype=np.float32).reshape(4, 6)
    image, source = make_lazy_image(data, "YX", chunks=(2, 3), name="image")
    other, other_source = make_lazy_image(data, "YX", chunks=(2, 3), name="other")
    multichannel, multichannel_source = make_lazy_image(
        np.zeros((2, 4, 6), dtype=np.float32),
        "CYX",
        chunks=(1, 2, 3),
        name="multi",
    )
    volume, volume_source = make_lazy_image(
        np.zeros((4, 4, 4), dtype=np.float32),
        "ZYX",
        chunks=(2, 2, 2),
        name="volume",
    )

    with streaming_mode(True):
        # Pair unsupported operation and mismatched paired frame shapes.
        with pytest.raises(StreamingUnsupportedError) as op_exc:
            image_pair_operation_task(image1=image, image2=other, operation="invalid")
        assert op_exc.value.task_name == "image_pair_operation_task"
        short, short_source = make_lazy_image(
            data[:4, :5], "YX", chunks=(2, 3), name="short"
        )
        with pytest.raises(StreamingUnsupportedError) as shape_exc:
            image_pair_operation_task(image1=image, image2=short, operation="add")
        assert shape_exc.value.task_name == "image_pair_operation_task"

        # Crop multichannel and invalid rectangle.
        with pytest.raises(StreamingUnsupportedError) as crop_c_exc:
            image_cropping_task(image=multichannel)
        assert crop_c_exc.value.task_name == "image_cropping_task"
        assert "multichannel" in crop_c_exc.value.reason
        with pytest.raises(StreamingUnsupportedError) as crop_param_exc:
            image_cropping_task(
                image=volume,
                rectangle=np.array([[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]),
            )
        assert crop_param_exc.value.task_name == "image_cropping_task"

        # Metadata-only invalid parameters.
        with pytest.raises(StreamingUnsupportedError) as voxel_exc:
            set_voxel_size_task(image=image, voxel_size=(-1, 1, 1))
        assert voxel_exc.value.task_name == "set_voxel_size_task"
        with pytest.raises(StreamingUnsupportedError) as spacing_exc:
            set_t_spacing_task(image=image, t_spacing=0.0)
        assert spacing_exc.value.task_name == "set_t_spacing_task"
        with pytest.raises(StreamingUnsupportedError) as unit_exc:
            set_t_spacing_task(image=image, t_spacing=1.0, t_unit="lightyears")
        assert unit_exc.value.task_name == "set_t_spacing_task"

    assert (
        source.request_count
        == other_source.request_count
        == multichannel_source.request_count
        == short_source.request_count
        == volume_source.request_count
        == 0
    )


def test_streaming_pair_working_set_sizes_widened_divide_output_dtype(low_budget):
    data = np.arange(4 * 6, dtype=np.uint16).reshape(4, 6)
    image1, source1 = make_lazy_image(data, "YX", chunks=(2, 3), name="one")
    image2, source2 = make_lazy_image(data + 1, "YX", chunks=(2, 3), name="two")
    # 6-voxel blocks: decoded_input=12+12, output_buffers=6*8(float64)=48.
    low_budget(71)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            image_pair_operation_task(
                image1=image1,
                image2=image2,
                operation="divide",
                normalize_output=False,
            )
        assert exc_info.value.task_name == "image_pair_operation_task"
        assert "output_buffers=48" in exc_info.value.reason
    assert source1.request_count == source2.request_count == 0

    low_budget(72)
    with streaming_mode(True):
        result = image_pair_operation_task(
            image1=image1,
            image2=image2,
            operation="divide",
            normalize_output=False,
        )
    assert result.lazy_data.dtype == np.dtype(np.float64)
    assert source1.request_count == source2.request_count == 0


@pytest.mark.parametrize(
    "normalize_output,expected_total",
    [(False, 96), (True, 120)],
)
def test_streaming_pair_working_set_sizes_normalized_uint16_intermediates(
    low_budget, normalize_output, expected_total
):
    data = np.arange(4 * 6, dtype=np.uint16).reshape(4, 6)
    image1, source1 = make_lazy_image(data, "YX", chunks=(2, 3), name="one")
    image2, source2 = make_lazy_image(data + 1, "YX", chunks=(2, 3), name="two")
    low_budget(expected_total - 1)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            image_pair_operation_task(
                image1=image1,
                image2=image2,
                operation="add",
                normalize_input=True,
                normalize_output=normalize_output,
            )
        assert exc_info.value.task_name == "image_pair_operation_task"
        assert "task_scratch" in exc_info.value.reason
    assert source1.request_count == source2.request_count == 0

    low_budget(expected_total)
    with streaming_mode(True):
        result = image_pair_operation_task(
            image1=image1,
            image2=image2,
            operation="add",
            normalize_input=True,
            normalize_output=normalize_output,
        )
    assert result.lazy_data.dtype == np.dtype(np.float32)
    assert source1.request_count == source2.request_count == 0


def test_streaming_pair_working_set_uses_paired_frame_layout_for_timeseries_broadcast(
    low_budget,
):
    timeseries_data = np.arange(4 * 4 * 6, dtype=np.float32).reshape(4, 4, 6)
    still_data = np.zeros((4, 6), dtype=np.float32)
    timeseries, ts_source = make_lazy_image(
        timeseries_data, "TYX", chunks=(1, 2, 3), name="series", t_spacing=2.0
    )
    still, still_source = make_lazy_image(
        still_data, "YX", chunks=(2, 2), name="static"
    )
    # Paired frames are YX: TS spatial chunks (2, 3) and still chunks (2, 2)
    # align to a (2, 2) = 4-voxel union block. decoded_input=24+16=40,
    # output_buffers=4*4=16; total=56.
    low_budget(55)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            image_pair_operation_task(
                image1=timeseries,
                image2=still,
                operation="add",
                normalize_output=False,
            )
        assert exc_info.value.task_name == "image_pair_operation_task"
        assert "output_buffers=16" in exc_info.value.reason
    assert ts_source.request_count == still_source.request_count == 0

    low_budget(56)
    with streaming_mode(True):
        result = image_pair_operation_task(
            image1=timeseries,
            image2=still,
            operation="add",
            normalize_output=False,
        )
    assert result.is_lazy and result.is_timeseries
    assert ts_source.request_count == still_source.request_count == 0


def test_streaming_pair_working_set_drops_time_chunk_factor_for_timeseries_pair(
    low_budget,
):
    data1 = np.arange(4 * 4 * 6, dtype=np.float32).reshape(4, 4, 6)
    data2 = data1 + 1.0
    image1, source1 = make_lazy_image(
        data1, "TYX", chunks=(2, 4, 3), name="one", t_spacing=2.0
    )
    image2, source2 = make_lazy_image(
        data2, "TYX", chunks=(2, 4, 3), name="two", t_spacing=2.0
    )
    # Paired frames are YX with chunks (4, 3) = 12 voxels; T chunk size 2 is
    # not part of a frame block. decoded_input=2*(12*4)=96,
    # output_buffers=12*4=48; total=144.
    low_budget(143)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            image_pair_operation_task(
                image1=image1,
                image2=image2,
                operation="add",
                normalize_output=False,
            )
        assert exc_info.value.task_name == "image_pair_operation_task"
        assert "output_buffers=48" in exc_info.value.reason
    assert source1.request_count == source2.request_count == 0

    low_budget(144)
    with streaming_mode(True):
        result = image_pair_operation_task(
            image1=image1,
            image2=image2,
            operation="add",
            normalize_output=False,
        )
    assert result.is_lazy and result.is_timeseries
    assert source1.request_count == source2.request_count == 0


def test_streaming_pair_working_set_accounts_for_clip_intermediate(low_budget):
    data = np.arange(4 * 6, dtype=np.uint16).reshape(4, 6)
    image1, source1 = make_lazy_image(data, "YX", chunks=(2, 3), name="one")
    image2, source2 = make_lazy_image(data + 1, "YX", chunks=(2, 3), name="two")
    # 6-voxel blocks: decoded_input=12+12=24, pre-clip scratch=6*2=12,
    # clipped uint16 output_buffers=6*2=12; total=48.
    low_budget(47)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            image_pair_operation_task(
                image1=image1,
                image2=image2,
                operation="add",
                clip_output=True,
                normalize_output=False,
            )
        assert exc_info.value.task_name == "image_pair_operation_task"
        assert "task_scratch=12" in exc_info.value.reason
    assert source1.request_count == source2.request_count == 0

    low_budget(48)
    with streaming_mode(True):
        result = image_pair_operation_task(
            image1=image1,
            image2=image2,
            operation="add",
            clip_output=True,
            normalize_output=False,
        )
    assert result.lazy_data.dtype == np.dtype(np.uint16)
    assert source1.request_count == source2.request_count == 0


def test_streaming_whole_image_contract_rejects_unsupported_results(monkeypatch):
    data = np.arange(3 * 4 * 6, dtype=np.float32).reshape(3, 4, 6)
    image, source = make_lazy_image(
        data, "TYX", chunks=(1, 2, 3), name="series", t_spacing=2.0
    )

    @task_tracker(streaming=StreamingCapability(check=lambda kwargs: WorkingSet()))
    @timepoint_map(streaming_whole_image=True)
    def whole_contract_probe_task(image: PanSegImage, mode: str) -> object:
        if mode == "tuple":
            return (
                image.derive_new(image.lazy_data, name="out_a"),
                image.derive_new(image.lazy_data, name="out_b"),
            )
        if mode == "list":
            return [image.derive_new(image.lazy_data, name="out_a")]
        if mode == "still":
            return image.timepoint_view(0)
        if mode == "wrong_length":
            return image.derive_new(
                image.lazy_data[:2], name="short_series", image_layout=ImageLayout.TYX
            )
        if mode == "none":
            return None
        if mode == "non_image":
            return 42
        if mode == "task_message":
            try:
                raise ValueError("failed")
            except ValueError:
                return Task_message("failed", name="whole_contract_probe_task")
        return image.derive_new(image.lazy_data, name="series_ok")

    def fail_split(*args, **kwargs):
        raise AssertionError("streaming whole-image path must not split timepoints")

    registered = workflow_handler.func_registry.get_func("whole_contract_probe_task")
    with monkeypatch.context() as scoped:
        scoped.setattr(PanSegImage, "split_timepoints", fail_split)
        with streaming_mode(True):
            for mode, message in [
                ("tuple", "single image output"),
                ("list", "single image output"),
                ("still", "must preserve the timeseries"),
                ("wrong_length", "must preserve the timeseries length 3"),  # got 2
                ("non_image", "must return a single PanSegImage"),
            ]:
                # Headless path raises the contract validation error.
                with pytest.raises(ValueError, match=message):
                    registered(image=image, mode=mode)
                # GUI path translates generic validation errors to Task_message.
                gui_bad = whole_contract_probe_task(image=image, mode=mode)
                assert isinstance(gui_bad, Task_message)
                assert message in gui_bad.message
            message = registered(image=image, mode="task_message")
            none_headless = registered(image=image, mode="none")
            none_gui = whole_contract_probe_task(image=image, mode="none")
            ok = registered(image=image, mode="ok")

    assert none_headless is None
    assert none_gui is None
    assert isinstance(message, Task_message)
    assert message.message == "failed"
    assert ok.is_lazy and ok.is_timeseries
    assert ok.shape == data.shape
    assert ok.image_layout == ImageLayout.TYX
    assert source.request_count == 0


def test_streaming_capability_wraps_unknown_chunk_metadata_into_refusal():
    data = np.arange(3 * 6, dtype=np.uint16).reshape(3, 6)
    image, source = make_lazy_image(data, "YX", chunks=(2, 3), name="image")
    unknown_array = image.lazy_data[image.lazy_data[:, 0] > 1]
    unknown = image.derive_new(unknown_array, name="unknown")

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as crop_exc:
            image_cropping_task(image=unknown)
        assert crop_exc.value.task_name == "image_cropping_task"
        assert "cannot estimate" in crop_exc.value.reason
        with pytest.raises(StreamingUnsupportedError) as pair_exc:
            image_pair_operation_task(image1=unknown, image2=image, operation="add")
        assert pair_exc.value.task_name == "image_pair_operation_task"
        assert "cannot estimate" in pair_exc.value.reason
        with pytest.raises(StreamingUnsupportedError) as merge_exc:
            merge_channels_task(image_0=unknown, image_1=unknown)
        assert merge_exc.value.task_name == "merge_channels_task"
        assert "cannot estimate" in merge_exc.value.reason
    assert source.request_count == 0


def test_streaming_low_budget_admits_metadata_and_refuses_pixel_units(
    low_budget,
):
    data = np.arange(4 * 6, dtype=np.float32).reshape(4, 6)
    image, source = make_lazy_image(data, "YX", chunks=(2, 3), name="image")
    other, other_source = make_lazy_image(data + 1.0, "YX", chunks=(2, 3), name="other")
    low_budget(0)

    with streaming_mode(True):
        # Metadata-only tasks need no pixel working unit and still succeed.
        voxel = set_voxel_size_task(image=image, voxel_size=(2.0, 2.0, 2.0))
        spacing = set_t_spacing_task(image=image, t_spacing=5.0)
        assert voxel.is_lazy and spacing.is_lazy

        with pytest.raises(StreamingUnsupportedError) as crop_exc:
            image_cropping_task(image=image)
        assert crop_exc.value.task_name == "image_cropping_task"

        with pytest.raises(StreamingUnsupportedError) as pair_exc:
            image_pair_operation_task(image1=image, image2=other, operation="add")
        assert pair_exc.value.task_name == "image_pair_operation_task"

        with pytest.raises(StreamingUnsupportedError) as merge_exc:
            merge_channels_task(image_0=image, image_1=other)
        assert merge_exc.value.task_name == "merge_channels_task"

    assert source.request_count == other_source.request_count == 0
