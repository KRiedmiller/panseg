"""Ticket 26: shared spatial resampling planner/evaluator and streaming rescale tasks.

Covers bit-exact SciPy legacy-grid parity for orders 0/1 and awkward factors
and dtypes, anchor-chunk block partitioning and exact clipped footprints,
unequal/small chunk grids, label nearest-only enforcement, streaming
dispatch refusals before reads, identity metadata paths, bounded working-set
admission, and CZYX/TZYX metadata preservation through the timepoint executor.
"""

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import zoom

from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
)
from panseg.core.streaming import StreamingUnsupportedError, streaming_mode
from panseg.functionals.dataprocessing import (
    apply_resample_block,
    plan_spatial_resample,
    resample_lazy_array,
)
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.dataprocessing_tasks import (
    image_rescale_to_shape_task,
    image_rescale_to_voxel_size_task,
)
from panseg.tasks.workflow_handler import workflow_handler
from tests.streaming.lazy_source import SliceLoggedSource

DTYPES = ["uint8", "uint16", "int16", "float32", "float64"]
ORDERS = [0, 1]
LAYOUTS = [("YX", 2), ("ZYX", 3)]
BASE_FACTORS = [0.25, 1 / 3, 0.5, 0.7, 2 / 3, 1.3, 1.5, 2.5]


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
    original_voxel_size=None,
    t_spacing=None,
    t_unit="s",
):
    data = np.asarray(data)
    source = SliceLoggedSource(data)
    if chunks is None:
        chunks = tuple(max(1, size // 2) for size in data.shape)
    array = source.to_dask(chunks=chunks)
    if voxel_size is None:
        voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    if original_voxel_size is None:
        original_voxel_size = voxel_size
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        image_layout=ImageLayout(layout),
        original_voxel_size=original_voxel_size,
        t_spacing=t_spacing,
        t_unit=t_unit,
    )
    return PanSegImage(array, properties), source


def make_eager_image(
    data,
    layout="YX",
    *,
    name="image",
    semantic_type=SemanticType.RAW,
    voxel_size=None,
    original_voxel_size=None,
    t_spacing=None,
    t_unit="s",
):
    if voxel_size is None:
        voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    if original_voxel_size is None:
        original_voxel_size = voxel_size
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        image_layout=ImageLayout(layout),
        original_voxel_size=original_voxel_size,
        t_spacing=t_spacing,
        t_unit=t_unit,
    )
    return PanSegImage(np.asarray(data), properties)


def deterministic_data(shape, dtype, seed=0):
    rng = np.random.default_rng(seed)
    dtype = np.dtype(dtype)
    if dtype.kind in "ui":
        high = min(200, int(np.iinfo(dtype).max))
        return rng.integers(0, high, size=shape).astype(dtype)
    return rng.random(shape).astype(dtype)


def uneven_chunks(shape):
    return tuple(
        tuple(part for part in (max(1, size // 2), size - max(1, size // 2)) if part)
        for size in shape
    )


def factor_sets(shape):
    return [
        *[(factor,) * len(shape) for factor in BASE_FACTORS],
        tuple(2.5 / size for size in shape),
        tuple([0.25, 1 / 3, 0.5, 0.7][: len(shape)]),
    ]


def evaluate_plan(data, plan):
    output = np.empty(plan.output_shape, dtype=np.asarray(data).dtype)
    for block in plan.blocks:
        crop = tuple(slice(*ranges) for ranges in block.input_crop_ranges)
        output_slice = tuple(slice(*ranges) for ranges in block.output_ranges)
        output[output_slice] = apply_resample_block(
            np.asarray(data)[crop],
            block,
            plan,
            output_dtype=np.asarray(data).dtype,
        )
    return output


def assert_blocks_cover_without_overlap(plan):
    covered = np.zeros(plan.output_shape, dtype=int)
    for block in plan.blocks:
        slices = tuple(slice(*ranges) for ranges in block.output_ranges)
        covered[slices] += 1
    assert np.all(covered == 1)


def expected_axis_crop(axis_plan, output_slice, order):
    if axis_plan.output_size == 1:
        min_coordinate = max_coordinate = 0.0
    else:
        min_coordinate = output_slice.start * axis_plan.step
        max_coordinate = (output_slice.stop - 1) * axis_plan.step
    crop_start = max(0, int(math.floor(min_coordinate)))
    if order == 0:
        crop_stop = min(axis_plan.input_size, int(math.ceil(max_coordinate)) + 1)
    else:
        crop_stop = min(
            axis_plan.input_size, int(math.floor(max_coordinate)) + order + 1
        )
    return slice(crop_start, crop_stop)


def assert_zoom_parity(data, factors, order):
    plan = plan_spatial_resample(
        data.shape,
        factors,
        order,
        spatial_chunks=uneven_chunks(data.shape),
    )
    result = evaluate_plan(data, plan)
    expected = zoom(data, zoom=factors, order=order)
    assert result.shape == expected.shape
    assert result.dtype == expected.dtype == data.dtype
    np.testing.assert_array_equal(result, expected)


# --- Planner grid, validation and block partition ---


def test_planner_uses_scipy_banker_rounding_and_legacy_coordinates():
    plan = plan_spatial_resample((5, 10), (2.5, 0.25), order=1)
    assert plan.output_shape == (12, 2)
    assert [axis.input_size for axis in plan.axes] == [5, 10]
    assert [axis.output_size for axis in plan.axes] == [12, 2]
    assert plan.axes[0].step == (5 - 1) / (12 - 1)
    assert plan.axes[1].step == (10 - 1) / (2 - 1)
    np.testing.assert_array_equal(
        plan.axes[0].coordinates(slice(0, 12)),
        np.arange(12) * ((5 - 1) / (12 - 1)),
    )
    np.testing.assert_array_equal(
        plan.axes[1].coordinates(slice(0, 2)),
        np.arange(2) * ((10 - 1) / (2 - 1)),
    )

    identity = plan_spatial_resample((4, 6), (1.0, 1.0), order=1)
    assert identity.output_shape == (4, 6)
    assert identity.axes[0].step == 1.0
    assert identity.axes[1].step == 1.0
    np.testing.assert_array_equal(
        identity.axes[0].coordinates(slice(0, 4)), np.arange(4)
    )

    singleton = plan_spatial_resample((5, 5), (0.2, 0.2), order=1)
    assert singleton.output_shape == (1, 1)
    assert [axis.step for axis in singleton.axes] == [0.0, 0.0]
    np.testing.assert_array_equal(
        singleton.axes[0].coordinates(slice(0, 1)), np.zeros(1)
    )


@pytest.mark.parametrize(
    "input_shape,factors,order",
    [
        ((5, 7), (-1.0, 1.0), 1),
        ((5, 7), (1.0, float("nan")), 1),
        ((5, 7), (float("inf"), 1.0), 1),
        ((5, 7), (0.0, 1.0), 1),
        ((3, 7), (0.1, 1.0), 1),  # positive factor rounds N*factor to 0
        ((5, 7), (1.0, 1.0), 2),
        ((5, 7), (1.0, 1.0), 5),
    ],
)
def test_planner_rejects_invalid_factors_orders_and_zero_length_outputs(
    input_shape, factors, order
):
    with pytest.raises(ValueError):
        plan_spatial_resample(input_shape, factors, order)


def test_planner_partition_skips_empty_chunks_and_blocks_cover_without_overlap():
    plan = plan_spatial_resample(
        (10, 10),
        (0.25, 0.25),
        order=0,
        spatial_chunks=((3, 3, 4), (3, 3, 4)),
    )
    assert plan.output_shape == (2, 2)
    for axis in plan.axes:
        blocks = axis.blocks
        assert [(b.output_start, b.output_stop) for b in blocks] == [(0, 1), (1, 2)]
        # Anchors land in source chunk 0 (index 0) and chunk 2 (index 9);
        # source chunk 1 receives no output samples and is skipped.
        assert [b.anchor_chunk for b in blocks] == [0, 2]
        assert [b.crop_start for b in blocks] == [0, 9]
        assert [b.crop_stop for b in blocks] == [1, 10]
    assert len(plan.blocks) == 4
    covered = np.zeros(plan.output_shape, dtype=int)
    for block in plan.blocks:
        ys = slice(*block.output_ranges[0])
        xs = slice(*block.output_ranges[1])
        covered[ys, xs] += 1
    assert np.all(covered == 1)

    # Upsampling splits output samples across source anchor chunks.
    plan_up = plan_spatial_resample(
        (4,),
        (1.5,),
        order=1,
        spatial_chunks=((2, 2),),
    )
    assert plan_up.output_shape == (6,)
    blocks = plan_up.axes[0].blocks
    assert [(b.output_start, b.output_stop) for b in blocks] == [(0, 4), (4, 6)]
    assert [b.anchor_chunk for b in blocks] == [0, 1]
    assert [b.crop_start for b in blocks] == [0, 2]
    assert [b.crop_stop for b in blocks] == [3, 4]
    assert plan_up.axes[0].anchors == (0, 0, 0, 0, 1, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"spatial_chunks": ((10,), (14,))},
        {"spatial_chunks": ((2, 3), (2, 2))},
        {"output_block_chunks": ((10,),)},
        {"output_block_chunks": ((6, 5), (14,))},
        {"output_block_chunks": ((0, 10), (14,))},
        {"output_block_chunks": ((), (14,))},
    ],
)
def test_planner_rejects_invalid_source_and_output_chunk_partitions(kwargs):
    with pytest.raises(ValueError):
        plan_spatial_resample((5, 7), (2.0, 2.0), 1, **kwargs)


@pytest.mark.parametrize("order", ORDERS)
def test_planner_explicit_output_block_chunks_cover_output_and_match_zoom(order):
    data = deterministic_data((5, 7), "float32", seed=14)

    # A single writer-unit output block covering the whole resampled output.
    full_plan = plan_spatial_resample(
        (5, 7),
        (2.0, 2.0),
        order,
        output_block_chunks=((10,), (14,)),
    )
    assert full_plan.output_shape == (10, 14)
    assert len(full_plan.blocks) == 1
    assert full_plan.blocks[0].output_ranges == ((0, 10), (0, 14))
    assert full_plan.blocks[0].input_crop_ranges == ((0, 5), (0, 7))
    assert_blocks_cover_without_overlap(full_plan)
    np.testing.assert_array_equal(
        evaluate_plan(data, full_plan), zoom(data, 2.0, order=order)
    )

    # Writer-unit output chunks that differ from both the input and source grid.
    plan = plan_spatial_resample(
        (5, 7),
        (2.0, 2.0),
        order,
        spatial_chunks=((2, 3), (2, 2, 3)),
        output_block_chunks=((3, 4, 3), (5, 4, 5)),
    )
    assert plan.output_shape == (10, 14)
    assert [
        (block.output_start, block.output_stop) for block in plan.axes[0].blocks
    ] == [(0, 3), (3, 7), (7, 10)]
    assert [
        (block.output_start, block.output_stop) for block in plan.axes[1].blocks
    ] == [(0, 5), (5, 9), (9, 14)]
    assert len(plan.blocks) == 9
    assert_blocks_cover_without_overlap(plan)

    # Source-anchor ownership remains independent of the explicit output blocks:
    # y block [3, 7) spans source anchor chunks 0 and 1.
    assert plan.axes[0].anchors == (0, 0, 0, 0, 0, 1, 1, 1, 1, 1)
    assert plan.axes[0].blocks[1].anchor_chunk == 0
    assert set(plan.axes[0].anchors[3:7]) == {0, 1}

    for axis_plan in plan.axes:
        for axis_block in axis_plan.blocks:
            assert axis_block.input_crop == expected_axis_crop(
                axis_plan, axis_block.output_slice, order
            )
    result = evaluate_plan(data, plan)
    expected = zoom(data, 2.0, order=order)
    assert result.dtype == expected.dtype == data.dtype
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("order", ORDERS)
def test_order_zero_and_one_fractional_edge_crop_footprint_and_parity(order):
    # N=2, factor=1.3 -> M=round(2.6)=3, step=0.5, coordinates (0, 0.5, 1).
    # With source chunks (1, 1), output interval [0, 2) has fractional maximum
    # coordinate 0.5. Order 0 needs crop stop ceil(0.5)+1=2 (not floor+1=1)
    # because map_coordinates constant mode validates the continuous coordinate.
    data = deterministic_data((2, 3), "float32", seed=16)
    plan = plan_spatial_resample(
        (2, 3),
        (1.3, 1.0),
        order,
        spatial_chunks=((1, 1), (3,)),
    )
    assert plan.output_shape == (3, 3)
    assert plan.axes[0].anchors == (0, 0, 1)
    assert [
        (
            block.output_start,
            block.output_stop,
            block.crop_start,
            block.crop_stop,
        )
        for block in plan.axes[0].blocks
    ] == [(0, 2, 0, 2), (2, 3, 1, 2)]
    assert_blocks_cover_without_overlap(plan)
    result = evaluate_plan(data, plan)
    expected = zoom(data, zoom=(1.3, 1.0), order=order)
    assert result.dtype == expected.dtype == data.dtype
    np.testing.assert_array_equal(result, expected)


# --- Bit-exact planner/evaluator parity ---


@pytest.mark.parametrize("layout,ndim", LAYOUTS)
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_planner_evaluator_bit_exact_zoom_parity(layout, ndim, order, dtype):
    shape = (5, 7) if ndim == 2 else (4, 5, 7)
    data = deterministic_data(shape, dtype, seed=11 + ndim + order)
    for factors in factor_sets(shape):
        assert_zoom_parity(data, factors, order)


@pytest.mark.parametrize("dtype", DTYPES)
def test_special_edge_rounding_shapes_match_zoom(dtype):
    data_5 = deterministic_data((5, 5), dtype, seed=21)
    for order in ORDERS:
        assert_zoom_parity(data_5, (2.5, 2.5), order)  # 5 -> 12 banker's rounding
        assert_zoom_parity(data_5, (2.4, 1 / 5), order)

    data_10 = deterministic_data((10, 10), dtype, seed=22)
    for order in ORDERS:
        assert_zoom_parity(data_10, (0.1, 0.1), order)  # 10 -> 1


@pytest.mark.parametrize("layout,ndim", LAYOUTS)
@pytest.mark.parametrize("order", ORDERS)
def test_lazy_resample_matches_zoom_and_stays_lazy(layout, ndim, order):
    shape = (5, 7) if ndim == 2 else (4, 5, 7)
    data = deterministic_data(shape, "float32", seed=31 + ndim + order)
    factors_list = factor_sets(shape)
    for factors in factors_list:
        source = SliceLoggedSource(data)
        array = source.to_dask(chunks=uneven_chunks(shape))
        result = resample_lazy_array(array, factors, order)
        assert source.request_count == 0
        assert isinstance(result, type(array))
        expected = zoom(data, zoom=factors, order=order)
        computed = result.compute(scheduler="single-threaded")
        assert computed.shape == expected.shape
        assert computed.dtype == expected.dtype == data.dtype
        np.testing.assert_array_equal(computed, expected)


# --- Task streaming parity, metadata and layouts ---


@pytest.mark.parametrize("layout", ["YX", "ZYX", "CYX", "CZYX"])
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("task_kind", ["shape", "voxel"])
def test_streaming_rescale_tasks_match_eager_tasks(layout, order, task_kind):
    if layout == "YX":
        shape = (5, 7)
        chunks = ((2, 3), (2, 2, 3))
        new_shape = (1, 13, 4)
    elif layout == "ZYX":
        shape = (4, 5, 7)
        chunks = ((2, 2), (2, 3), (2, 2, 3))
        new_shape = (3, 6, 8)
    elif layout == "CYX":
        shape = (2, 5, 7)
        chunks = ((1, 1), (2, 3), (2, 2, 3))
        new_shape = (2, 13, 4)
    else:
        shape = (2, 4, 5, 7)
        chunks = ((1, 1), (2, 2), (2, 3), (2, 2, 3))
        new_shape = (3, 6, 8)

    data = deterministic_data(shape, "float32", seed=41)
    voxel_size = VoxelSize(voxels_size=(2.0, 1.0, 1.0))
    lazy, source = make_lazy_image(
        data,
        layout,
        chunks=chunks,
        voxel_size=voxel_size,
        original_voxel_size=voxel_size,
        name="image",
    )
    eager = make_eager_image(
        data,
        layout,
        voxel_size=voxel_size,
        original_voxel_size=voxel_size,
        name="image",
    )
    with streaming_mode(True):
        if task_kind == "shape":
            streamed = image_rescale_to_shape_task(
                image=lazy, new_shape=new_shape, order=order
            )
        else:
            streamed = image_rescale_to_voxel_size_task(
                image=lazy,
                new_voxels_size=(2.0, 2.0, 2.0),
                new_unit="um",
                order=order,
            )
    assert source.request_count == 0
    assert streamed.is_lazy
    with streaming_mode(False):
        if task_kind == "shape":
            expected = image_rescale_to_shape_task(
                image=eager, new_shape=new_shape, order=order
            )
        else:
            expected = image_rescale_to_voxel_size_task(
                image=eager,
                new_voxels_size=(2.0, 2.0, 2.0),
                new_unit="um",
                order=order,
            )
    assert streamed.shape == expected.shape
    assert streamed.image_layout == expected.image_layout == ImageLayout(layout)
    assert streamed.dtype == expected.dtype == data.dtype
    assert streamed.semantic_type == expected.semantic_type
    assert streamed.voxel_size == expected.voxel_size
    assert streamed.name == expected.name
    computed = streamed.lazy_data.compute(scheduler="single-threaded")
    np.testing.assert_array_equal(computed, expected.get_data())
    assert source.request_count > 0


def test_streaming_tzyx_runs_frame_by_frame_and_preserves_metadata():
    shape = (3, 4, 5, 7)
    data = deterministic_data(shape, "float32", seed=51)
    chunks = ((1, 1, 1), (2, 2), (2, 3), (2, 2, 3))
    lazy, source = make_lazy_image(
        data,
        "TZYX",
        chunks=chunks,
        name="series",
        t_spacing=2.5,
    )
    eager = make_eager_image(
        data,
        "TZYX",
        name="series",
        t_spacing=2.5,
    )
    with streaming_mode(True):
        streamed = image_rescale_to_voxel_size_task(
            image=lazy,
            new_voxels_size=(2.0, 2.0, 2.0),
            new_unit="um",
            order=1,
        )
    assert source.request_count == 0
    assert streamed.is_lazy
    assert streamed.is_timeseries
    assert streamed.image_layout == ImageLayout.TZYX
    assert streamed.shape[0] == 3
    assert streamed.properties.t_spacing == 2.5
    assert streamed.properties.t_unit == "s"
    assert streamed.semantic_type == SemanticType.RAW
    with streaming_mode(False):
        expected = image_rescale_to_voxel_size_task(
            image=eager,
            new_voxels_size=(2.0, 2.0, 2.0),
            new_unit="um",
            order=1,
        )
    assert streamed.shape == expected.shape == (3, 2, 2, 4)
    computed = streamed.lazy_data.compute(scheduler="single-threaded")
    np.testing.assert_array_equal(computed, expected.get_data())


def test_streaming_tzyx_shape_task_uses_executor_without_mixing_time():
    shape = (2, 4, 5, 7)
    data = deterministic_data(shape, "int16", seed=52)
    lazy, source = make_lazy_image(
        data,
        "TZYX",
        chunks=((1, 1), (2, 2), (2, 3), (2, 2, 3)),
        name="series",
        t_spacing=3.0,
    )
    eager = make_eager_image(data, "TZYX", name="series", t_spacing=3.0)
    with streaming_mode(True):
        streamed = image_rescale_to_shape_task(image=lazy, new_shape=(3, 6, 8), order=0)
    assert source.request_count == 0
    with streaming_mode(False):
        expected = image_rescale_to_shape_task(
            image=eager, new_shape=(3, 6, 8), order=0
        )
    assert streamed.shape == (2, 3, 6, 8) == expected.shape
    assert streamed.image_layout == ImageLayout.TZYX
    assert streamed.properties.t_spacing == 3.0
    assert streamed.semantic_type == SemanticType.RAW
    computed = streamed.lazy_data.compute(scheduler="single-threaded")
    np.testing.assert_array_equal(computed, expected.get_data())


def test_streaming_tczyx_keeps_channels_and_time_in_separate_planes():
    shape = (2, 3, 4, 5, 7)
    data = deterministic_data(shape, "float32", seed=53)
    chunks = ((1, 1), (1, 1, 1), (2, 2), (2, 3), (2, 2, 3))
    lazy, source = make_lazy_image(
        data,
        "TCZYX",
        chunks=chunks,
        name="series",
        t_spacing=1.25,
    )
    eager = make_eager_image(data, "TCZYX", name="series", t_spacing=1.25)
    with streaming_mode(True):
        streamed = image_rescale_to_shape_task(image=lazy, new_shape=(3, 6, 8), order=1)
    assert source.request_count == 0
    assert streamed.is_lazy
    assert streamed.shape == (2, 3, 3, 6, 8)
    assert streamed.image_layout == ImageLayout.TCZYX
    assert streamed.properties.t_spacing == 1.25
    with streaming_mode(False):
        expected = image_rescale_to_shape_task(
            image=eager, new_shape=(3, 6, 8), order=1
        )
    assert streamed.shape == expected.shape
    computed = streamed.lazy_data.compute(scheduler="single-threaded")
    np.testing.assert_array_equal(computed, expected.get_data())


def test_streaming_shape_task_preserves_invalid_voxel_size_when_absent():
    data = deterministic_data((5, 7), "uint8", seed=61)
    invalid_voxel_size = VoxelSize()
    lazy, source = make_lazy_image(
        data,
        "YX",
        chunks=((2, 3), (2, 2, 3)),
        voxel_size=invalid_voxel_size,
        original_voxel_size=invalid_voxel_size,
    )
    eager = make_eager_image(
        data,
        "YX",
        voxel_size=invalid_voxel_size,
        original_voxel_size=invalid_voxel_size,
    )
    with streaming_mode(True):
        streamed = image_rescale_to_shape_task(
            image=lazy, new_shape=(1, 13, 4), order=1
        )
    assert source.request_count == 0
    assert not streamed.has_valid_voxel_size()
    assert streamed.voxel_size == VoxelSize()
    with streaming_mode(False):
        expected = image_rescale_to_shape_task(
            image=eager, new_shape=(1, 13, 4), order=1
        )
    assert streamed.shape == expected.shape
    np.testing.assert_array_equal(
        streamed.lazy_data.compute(scheduler="single-threaded"),
        expected.get_data(),
    )


def test_streaming_voxel_task_without_input_voxel_size_refuses_before_reads():
    data = deterministic_data((5, 7), "uint8", seed=62)
    lazy, source = make_lazy_image(
        data,
        "YX",
        chunks=((2, 3), (2, 2, 3)),
        voxel_size=VoxelSize(),
        original_voxel_size=VoxelSize(),
    )
    with streaming_mode(True), pytest.raises(StreamingUnsupportedError) as exc_info:
        image_rescale_to_voxel_size_task(
            image=lazy, new_voxels_size=(2.0, 2.0, 2.0), new_unit="um"
        )
    assert exc_info.value.task_name == "image_rescale_to_voxel_size_task"
    assert source.request_count == 0


# --- Labels and dispatch refusals ---


def test_streaming_label_order_zero_parity_and_non_nearest_rejection():
    data = np.array(
        [
            [0, 1, 1, 2, 2, 0, 0],
            [0, 1, 3, 3, 2, 0, 4],
            [5, 5, 3, 0, 0, 4, 4],
            [5, 0, 0, 0, 6, 6, 6],
            [0, 7, 7, 0, 0, 6, 0],
        ],
        dtype="uint16",
    )
    lazy, source = make_lazy_image(
        data,
        "YX",
        chunks=((2, 3), (2, 2, 3)),
        semantic_type=SemanticType.SEGMENTATION,
        voxel_size=VoxelSize(),
        original_voxel_size=VoxelSize(),
    )
    eager = make_eager_image(
        data,
        "YX",
        semantic_type=SemanticType.SEGMENTATION,
        voxel_size=VoxelSize(),
        original_voxel_size=VoxelSize(),
    )
    with streaming_mode(True):
        streamed = image_rescale_to_shape_task(
            image=lazy, new_shape=(1, 13, 4), order=0
        )
        assert source.request_count == 0
        assert streamed.is_lazy
        assert streamed.semantic_type == SemanticType.SEGMENTATION
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            image_rescale_to_shape_task(image=lazy, new_shape=(1, 13, 4), order=1)
        assert exc_info.value.task_name == "image_rescale_to_shape_task"
        assert "label" in exc_info.value.reason
        assert source.request_count == 0
    with streaming_mode(False):
        expected = image_rescale_to_shape_task(
            image=eager, new_shape=(1, 13, 4), order=0
        )
    computed = streamed.lazy_data.compute(scheduler="single-threaded")
    assert computed.dtype == np.dtype("uint16")
    np.testing.assert_array_equal(computed, expected.get_data())


@pytest.mark.parametrize("order", [2, 3, 4, 5])
def test_streaming_rejects_orders_two_to_five_before_reads(order):
    data = deterministic_data((5, 7), "float32", seed=71)
    lazy, source = make_lazy_image(data, "YX", chunks=((2, 3), (2, 2, 3)))
    with streaming_mode(True), pytest.raises(StreamingUnsupportedError) as exc_info:
        image_rescale_to_shape_task(image=lazy, new_shape=(1, 13, 4), order=order)
    assert exc_info.value.task_name == "image_rescale_to_shape_task"
    assert "order" in exc_info.value.reason
    assert source.request_count == 0


def test_streaming_voxel_task_rejects_higher_orders_before_reads():
    data = deterministic_data((5, 7), "float32", seed=72)
    lazy, source = make_lazy_image(data, "YX", chunks=((2, 3), (2, 2, 3)))
    with streaming_mode(True), pytest.raises(StreamingUnsupportedError) as exc_info:
        image_rescale_to_voxel_size_task(
            image=lazy,
            new_voxels_size=(2.0, 2.0, 2.0),
            new_unit="um",
            order=2,
        )
    assert exc_info.value.task_name == "image_rescale_to_voxel_size_task"
    assert source.request_count == 0


@pytest.mark.parametrize("new_shape", [(1, -5, 7), (1, 0, 7), (1, 1, 0)])
def test_streaming_rejects_invalid_factors_and_zero_length_output_before_reads(
    new_shape,
):
    data = deterministic_data((5, 7), "float32", seed=73)
    lazy, source = make_lazy_image(data, "YX", chunks=((2, 3), (2, 2, 3)))
    with streaming_mode(True), pytest.raises(StreamingUnsupportedError) as exc_info:
        image_rescale_to_shape_task(image=lazy, new_shape=new_shape)
    assert exc_info.value.task_name == "image_rescale_to_shape_task"
    assert source.request_count == 0


# --- Identity all-ones path ---


def test_streaming_all_ones_shape_factors_return_metadata_only_identity(low_budget):
    data = deterministic_data((5, 7), "float32", seed=81)
    voxel_size = VoxelSize(voxels_size=(2.0, 3.0, 4.0))
    lazy, source = make_lazy_image(
        data,
        "YX",
        chunks=((2, 3), (2, 2, 3)),
        voxel_size=voxel_size,
        original_voxel_size=voxel_size,
    )
    low_budget(0)
    with streaming_mode(True):
        identity = image_rescale_to_shape_task(image=lazy, new_shape=(1, 5, 7), order=1)
    assert source.request_count == 0
    assert identity.is_lazy
    assert identity.lazy_data is lazy.lazy_data
    assert identity.shape == lazy.shape
    assert identity.voxel_size == voxel_size
    assert identity.semantic_type == lazy.semantic_type
    assert identity.image_layout == lazy.image_layout


def test_streaming_all_ones_voxel_factors_return_metadata_only_identity(low_budget):
    data = deterministic_data((2, 5, 7), "float32", seed=82)
    chunks = ((1, 1), (2, 3), (2, 2, 3))
    lazy, source = make_lazy_image(data, "CYX", chunks=chunks, name="image")
    low_budget(0)
    new_voxel_size = (1.0, 1.0, 1.0)
    with streaming_mode(True):
        identity = image_rescale_to_voxel_size_task(
            image=lazy,
            new_voxels_size=new_voxel_size,
            new_unit="um",
            order=1,
        )
    assert source.request_count == 0
    assert identity.is_lazy
    assert identity.lazy_data is lazy.lazy_data
    assert identity.shape == lazy.shape
    assert identity.voxel_size == VoxelSize(voxels_size=new_voxel_size, unit="um")
    assert identity.semantic_type == lazy.semantic_type
    assert identity.image_layout == lazy.image_layout


def test_streaming_all_ones_timeseries_stays_lazy_without_reads(low_budget):
    data = deterministic_data((2, 4, 5, 7), "float32", seed=83)
    voxel_size = VoxelSize(voxels_size=(2.0, 3.0, 4.0))
    lazy, source = make_lazy_image(
        data,
        "TZYX",
        chunks=((1, 1), (2, 2), (2, 3), (2, 2, 3)),
        name="series",
        voxel_size=voxel_size,
        original_voxel_size=voxel_size,
        t_spacing=1.5,
    )
    low_budget(0)
    with streaming_mode(True):
        identity = image_rescale_to_shape_task(image=lazy, new_shape=(4, 5, 7), order=0)
    assert source.request_count == 0
    assert identity.is_lazy
    assert identity.dtype == data.dtype
    assert identity.shape == (2, 4, 5, 7)
    assert identity.image_layout == ImageLayout.TZYX
    assert identity.semantic_type == lazy.semantic_type
    assert identity.voxel_size == voxel_size
    assert identity.properties.t_spacing == 1.5
    assert identity.properties.t_unit == "s"
    # The accepted timeseries metadata path is a zero-read lazy restack of the
    # unchanged per-frame lazy views, so reads happen only on compute.
    np.testing.assert_array_equal(
        identity.lazy_data.compute(scheduler="single-threaded"),
        data,
    )
    assert source.request_count > 0


def test_streaming_all_ones_tc_series_preserves_channels_and_time(low_budget):
    data = deterministic_data((2, 2, 3, 4, 5), "uint16", seed=84)
    chunks = ((1, 1), (1, 1), (2, 1), (2, 2), (2, 1, 2))
    lazy, source = make_lazy_image(
        data,
        "TCZYX",
        chunks=chunks,
        name="series",
        t_spacing=2.5,
    )
    low_budget(0)
    with streaming_mode(True):
        identity = image_rescale_to_shape_task(image=lazy, new_shape=(3, 4, 5), order=1)
    assert source.request_count == 0
    assert identity.is_lazy
    assert identity.shape == (2, 2, 3, 4, 5)
    assert identity.dtype == data.dtype
    assert identity.image_layout == ImageLayout.TCZYX
    assert identity.properties.t_spacing == 2.5
    assert identity.properties.t_unit == "s"
    assert identity.semantic_type == lazy.semantic_type
    np.testing.assert_array_equal(
        identity.lazy_data.compute(scheduler="single-threaded"),
        data,
    )


# --- Structural footprint and block-boundary proofs ---


def test_streaming_output_block_reads_only_its_exact_footprint_crop():
    data = deterministic_data((5, 7), "float32", seed=91)
    source = SliceLoggedSource(data)
    array = source.to_dask(chunks=(1, 1))
    lazy = PanSegImage(
        array,
        ImageProperties(
            name="image",
            semantic_type=SemanticType.RAW,
            voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
            image_layout=ImageLayout.YX,
            original_voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
        ),
    )
    with streaming_mode(True):
        streamed = image_rescale_to_shape_task(image=lazy, new_shape=(1, 4, 4), order=1)
    assert source.request_count == 0
    plan = plan_spatial_resample(
        (5, 7),
        (4 / 5, 4 / 7),
        1,
        spatial_chunks=((1,) * 5, (1,) * 7),
    )
    expected = zoom(data, zoom=(4 / 5, 4 / 7), order=1)
    for block in plan.blocks:
        source.reset()
        output_slice = tuple(slice(*ranges) for ranges in block.output_ranges)
        computed_block = streamed.lazy_data[output_slice].compute(
            scheduler="single-threaded"
        )
        np.testing.assert_array_equal(computed_block, expected[output_slice])
        assert source.request_count == math.prod(block.crop_shape)
        read_pixels = set()
        for region in source.requests:
            for y in range(region[0].start, region[0].stop):
                for x in range(region[1].start, region[1].stop):
                    read_pixels.add((y, x))
        crop_y, crop_x = block.input_crop_ranges
        expected_pixels = {
            (y, x)
            for y in range(crop_y[0], crop_y[1])
            for x in range(crop_x[0], crop_x[1])
        }
        assert read_pixels == expected_pixels


def test_streaming_blocks_span_multiple_source_chunks_and_keep_global_shape():
    data = deterministic_data((5, 7), "float32", seed=92)
    lazy, source = make_lazy_image(
        data,
        "YX",
        chunks=((2, 3), (2, 2, 3)),
        name="image",
    )
    with streaming_mode(True):
        streamed = image_rescale_to_shape_task(
            image=lazy, new_shape=(1, 13, 14), order=1
        )
    assert source.request_count == 0
    plan = plan_spatial_resample(
        (5, 7),
        (13 / 5, 2.0),
        1,
        spatial_chunks=((2, 3), (2, 2, 3)),
    )
    # Upsampled crops span multiple source chunks, and the output shape is
    # the single global rounded shape rather than per-block re-rounded sizes.
    source_y_boundaries = (0, 2, 5)
    source_x_boundaries = (0, 2, 4, 7)
    assert any(
        sum(crop.start < boundary < crop.stop for boundary in source_y_boundaries[1:-1])
        or sum(
            crop.start < boundary < crop.stop for boundary in source_x_boundaries[1:-1]
        )
        for block in plan.blocks
        for crop in block.input_crops
    )
    assert streamed.shape == plan.output_shape == (13, 14)
    expected = zoom(data, zoom=(13 / 5, 2.0), order=1)
    computed = streamed.lazy_data.compute(scheduler="single-threaded")
    np.testing.assert_array_equal(computed, expected)
    assert source.request_count > 0
    for region in source.requests:
        assert not (
            region[0].start == 0
            and region[0].stop == 5
            and region[1].start == 0
            and region[1].stop == 7
        )


def test_order_one_crop_includes_halo_pixel_across_chunk_boundary():
    plan = plan_spatial_resample(
        (5, 7),
        (0.7, 0.7),
        order=1,
        spatial_chunks=((2, 3), (2, 2, 3)),
    )
    # A block whose interior linear sample needs the next source pixel must
    # include it in its crop even when that pixel sits in the next chunk.
    block = max(
        plan.blocks,
        key=lambda candidate: (
            candidate.input_crop_ranges[0][1] - candidate.input_crop_ranges[0][0]
        ),
    )
    output_start, output_stop = block.output_ranges[0]
    max_coordinate = (output_stop - 1) * plan.axes[0].step
    assert block.input_crop_ranges[0] == (
        int(math.floor(output_start * plan.axes[0].step)),
        min(5, int(math.floor(max_coordinate)) + 1 + 1),
    )


def test_streaming_working_set_checks_largest_crop_plus_output_block(low_budget):
    data = deterministic_data((2, 5, 7), "uint16", seed=93)
    chunks = ((1, 1), (2, 3), (2, 2, 3))
    lazy, source = make_lazy_image(data, "CYX", chunks=chunks, name="image")
    factors = (13 / 5, 4 / 7)
    plan = plan_spatial_resample(
        (5, 7),
        factors,
        1,
        spatial_chunks=((2, 3), (2, 2, 3)),
    )
    largest = max(
        plan.blocks,
        key=lambda block: math.prod(block.crop_shape) + math.prod(block.output_shape),
    )
    total_bytes = (
        math.prod(largest.crop_shape) + math.prod(largest.output_shape)
    ) * np.dtype(data.dtype).itemsize

    low_budget(total_bytes - 1)
    with streaming_mode(True), pytest.raises(StreamingUnsupportedError) as exc_info:
        image_rescale_to_shape_task(image=lazy, new_shape=(2, 13, 4), order=1)
    assert exc_info.value.task_name == "image_rescale_to_shape_task"
    assert "exceeds the host memory budget" in exc_info.value.reason
    assert source.request_count == 0

    low_budget(total_bytes)
    with streaming_mode(True):
        admitted = image_rescale_to_shape_task(
            image=lazy, new_shape=(2, 13, 4), order=1
        )
    assert admitted.is_lazy
    assert source.request_count == 0


_RSS_GUARD_SCRIPT = r"""
import resource
import sys

import dask.array as da

from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
)
from panseg.core.streaming import streaming_mode
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.dataprocessing_tasks import image_rescale_to_shape_task

extent_z = int(sys.argv[1])
plane = 512
chunks = (1, plane, plane)
array = da.zeros((extent_z, plane, plane), chunks=chunks, dtype="float32")
properties = ImageProperties(
    name="series",
    semantic_type=SemanticType.RAW,
    voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
    image_layout=ImageLayout.ZYX,
    original_voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
)
image = PanSegImage(array, properties)
with streaming_mode(True):
    out = image_rescale_to_shape_task(
        image=image,
        new_shape=(extent_z, 768, 768),
        order=1,
    )
assert out.is_lazy
assert out.shape == (extent_z, 768, 768)
for z_index in range(extent_z):
    block = out.lazy_data[z_index].compute(scheduler="single-threaded")
    assert block.shape == (768, 768)
    del block
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
if sys.platform != "darwin":
    peak *= 1024
print(peak)
"""


def _fresh_process_peak_rss_bytes(extent_z: int) -> int:
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(root) if not pythonpath else f"{root}{os.pathsep}{pythonpath}"
    )
    completed = subprocess.run(
        [sys.executable, "-c", _RSS_GUARD_SCRIPT, str(extent_z)],
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return int(completed.stdout.strip().splitlines()[-1])


@pytest.mark.slow
def test_streaming_spatial_resample_peak_rss_bounded_as_extent_grows():
    small_extent = 8
    large_extent = 32
    small_peak = _fresh_process_peak_rss_bytes(small_extent)
    large_peak = _fresh_process_peak_rss_bytes(large_extent)

    # Fixed source chunk/work unit per z plane: crop 512x512 + output 768x768
    # at float32, independent of the z extent.
    working_plan = plan_spatial_resample(
        (1, 512, 512),
        (1.0, 1.5, 1.5),
        1,
        spatial_chunks=((1,), (512,), (512,)),
    )
    working_bytes = (working_plan.crop_voxels + working_plan.output_voxels) * np.dtype(
        "float32"
    ).itemsize
    noise_margin = 16 * 1024 * 1024
    growth_bytes = large_peak - small_peak
    assert growth_bytes < working_bytes + noise_margin, (
        f"peak RSS grew by {growth_bytes / 1e6:.2f} MB from Z={small_extent} to "
        f"Z={large_extent}; working block is {working_bytes / 1e6:.2f} MB "
        f"(noise margin {noise_margin / 1e6:.2f} MB)"
    )
