"""Ticket 28: streaming Gaussian smoothing parity, structure and admission.

Covers the lazy task path over YX/ZYX/TYX/TZYX frames, global sigma planning
and exact halo blocks, bounded reads and lazy graphs, fixed chunk width with
growing Z, working-unit admission/refusal, dispatch refusals before reads, and
one slow fresh-process peak-RSS guard.
"""

import math
import os
import subprocess
import sys

import dask.array as da
import numpy as np
import pytest
from vigra import gaussianSmoothing

import panseg.functionals.dataprocessing.dataprocessing as dataprocessing_module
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
from panseg.core.timepoint_executor import BoundedTimepointExecutor
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.dataprocessing_tasks import gaussian_smoothing_task
from panseg.tasks.workflow_handler import workflow_handler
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
    reject_full_read=True,
):
    data = np.asarray(data)
    source = SliceLoggedSource(data, reject_full_read=reject_full_read)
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
    data = np.asarray(data)
    voxel_size = voxel_size or VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        image_layout=ImageLayout(layout),
        original_voxel_size=voxel_size,
        t_spacing=t_spacing,
    )
    return PanSegImage(data, properties)


def fixture_data(shape, *, seed=0, dtype=np.float32):
    data = np.random.default_rng(seed).random(shape)
    if dtype is np.uint16:
        return (data * 60000).astype(dtype)
    return data.astype(dtype)


def eager_vigra_reference(data, sigma, frame_shape=None):
    data = np.asarray(data)
    shape = data.shape if frame_shape is None else frame_shape
    max_sigma = (np.array(shape) - 1) / 3
    sigma_array = np.minimum(max_sigma, np.ones(max_sigma.ndim) * sigma)
    return gaussianSmoothing(data.astype("float32"), sigma_array)


@pytest.mark.parametrize(
    "layout, shape, chunks",
    [
        ("YX", (11, 13), (4, 5)),
        ("ZYX", (5, 11, 13), (2, 4, 5)),
    ],
)
@pytest.mark.parametrize("sigma", [0, 0.1, 0.3, 0.5, 1, 3, 10])
def test_streaming_gaussian_task_parity_is_element_exact(layout, shape, chunks, sigma):
    data = fixture_data(shape, seed=11 + len(shape))
    image, source = make_lazy_image(data, layout, chunks=chunks, name="input")

    with streaming_mode(True):
        result = gaussian_smoothing_task(image=image, sigma=sigma)

    assert source.request_count == 0
    assert result.is_lazy
    assert result.shape == shape
    assert result.image_layout == ImageLayout(layout)
    assert result.name == "input_smoothed"
    assert result.lazy_data.dtype == np.float32

    computed = result.lazy_data.compute(scheduler="single-threaded")
    expected = eager_vigra_reference(data, sigma)
    np.testing.assert_array_equal(computed, expected)
    assert source.request_count > 0


def test_streaming_gaussian_inf_sigma_clamps_to_global_shape_maximum():
    data = fixture_data((3, 9, 11), seed=12)
    image, source = make_lazy_image(data, "ZYX", chunks=(1, 4, 5), name="input")
    with streaming_mode(True):
        result = gaussian_smoothing_task(image=image, sigma=math.inf)
    assert source.request_count == 0
    computed = result.lazy_data.compute(scheduler="single-threaded")
    np.testing.assert_array_equal(
        computed,
        eager_vigra_reference(data, math.inf),
    )


@pytest.mark.parametrize(
    "layout, shape, chunks",
    [
        ("YX", (17, 13), (5, 4)),
        ("ZYX", (4, 13, 11), (2, 5, 4)),
    ],
)
def test_streaming_gaussian_integer_input_casts_to_float32(layout, shape, chunks):
    data = fixture_data(shape, seed=13, dtype=np.uint16)
    image, source = make_lazy_image(data, layout, chunks=chunks, name="input")

    with streaming_mode(True):
        result = gaussian_smoothing_task(image=image, sigma=1.0)

    assert source.request_count == 0
    assert result.lazy_data.dtype == np.float32
    computed = result.lazy_data.compute(scheduler="single-threaded")
    np.testing.assert_array_equal(computed, eager_vigra_reference(data, 1.0))


def test_streaming_gaussian_chunks_smaller_than_halo_parity():
    data = fixture_data((8, 9), seed=14)
    image, source = make_lazy_image(data, "YX", chunks=(2, 2), name="input")
    with streaming_mode(True):
        result = gaussian_smoothing_task(image=image, sigma=3)
    assert source.request_count == 0
    np.testing.assert_array_equal(
        result.lazy_data.compute(scheduler="single-threaded"),
        eager_vigra_reference(data, 3),
    )

    data_3d = fixture_data((4, 9, 8), seed=15)
    image_3d, source_3d = make_lazy_image(
        data_3d, "ZYX", chunks=(1, 2, 2), name="volume"
    )
    with streaming_mode(True):
        result_3d = gaussian_smoothing_task(image=image_3d, sigma=10)
    assert source_3d.request_count == 0
    np.testing.assert_array_equal(
        result_3d.lazy_data.compute(scheduler="single-threaded"),
        eager_vigra_reference(data_3d, 10),
    )


@pytest.mark.parametrize(
    "shape, chunks, sigma",
    [
        ((1, 9), (1, 4), 1),
        ((9, 1), (4, 1), 3),
        ((1, 1), (1, 1), 3),
    ],
)
def test_streaming_gaussian_narrow_and_singleton_yx_axes(shape, chunks, sigma):
    data = fixture_data(shape, seed=16)
    image, source = make_lazy_image(
        data,
        "YX",
        chunks=chunks,
        name="input",
        reject_full_read=shape != (1, 1),
    )
    with streaming_mode(True):
        result = gaussian_smoothing_task(image=image, sigma=sigma)
    assert source.request_count == 0
    np.testing.assert_array_equal(
        result.lazy_data.compute(scheduler="single-threaded"),
        eager_vigra_reference(data, sigma),
    )


def test_streaming_gaussian_narrow_z_sigma_10_no_per_block_reclamp():
    data = fixture_data((2, 16, 16), seed=17)
    data[1] += 4.0
    image, source = make_lazy_image(data, "ZYX", chunks=(1, 4, 4), name="volume")
    with streaming_mode(True):
        result = gaussian_smoothing_task(image=image, sigma=10)

    assert source.request_count == 0
    computed = result.lazy_data.compute(scheduler="single-threaded")
    expected = eager_vigra_reference(data, 10)
    np.testing.assert_array_equal(computed, expected)

    sigma_without_z = (np.array(data.shape) - 1) / 3
    sigma_without_z = np.minimum(sigma_without_z, np.ones(3) * 10)
    sigma_without_z[0] = 0.0
    wrong = gaussianSmoothing(data.astype("float32"), sigma_without_z)
    assert not np.array_equal(wrong, expected)


@pytest.mark.parametrize(
    "layout, shape, chunks, frame_shape",
    [
        ("TYX", (3, 11, 13), (1, 4, 5), (11, 13)),
        ("TZYX", (3, 4, 12, 12), (1, 1, 4, 4), (4, 12, 12)),
    ],
)
def test_streaming_gaussian_time_series_runs_through_bounded_executor(
    monkeypatch, layout, shape, chunks, frame_shape
):
    data = fixture_data(shape, seed=18)
    time_axis = layout.index("T")
    image, source = make_lazy_image(
        data, layout, chunks=chunks, name="series", t_spacing=3.5
    )

    calls = []
    original_run = BoundedTimepointExecutor.run

    def spy_run(self, frame_fn, kwargs, **run_kwargs):
        calls.append(
            (
                self.task_name,
                self.max_in_flight,
                kwargs["image"].image_layout.value,
                kwargs["image"].shape,
            )
        )
        return original_run(self, frame_fn, kwargs, **run_kwargs)

    def fail_split(*args, **kwargs):
        raise AssertionError("streaming Gaussian must not split timepoints eagerly")

    monkeypatch.setattr(BoundedTimepointExecutor, "run", spy_run)
    monkeypatch.setattr(PanSegImage, "split_timepoints", fail_split)

    with streaming_mode(True):
        result = gaussian_smoothing_task(image=image, sigma=1.0)

    assert calls == [("gaussian_smoothing_task", 1, layout, shape)]
    assert source.request_count == 0
    assert result.is_lazy
    assert result.is_timeseries
    assert result.image_layout == ImageLayout(layout)
    assert result.shape == shape
    assert result.name == "series_smoothed"
    assert result.properties.t_spacing == 3.5

    computed = result.lazy_data.compute(scheduler="single-threaded")
    expected = np.stack(
        [
            eager_vigra_reference(data[t], 1.0, frame_shape=frame_shape)
            for t in range(shape[time_axis])
        ]
    )
    np.testing.assert_array_equal(computed, expected)
    assert source.request_count > 0
    for region in source.requests:
        time_slice = region[time_axis]
        assert time_slice.stop - time_slice.start == 1


def test_streaming_gaussian_only_padded_blocks_are_mapped_and_graph_lazy(monkeypatch):
    data = fixture_data((24, 24), seed=19)
    source = SliceLoggedSource(data)
    array = source.to_dask(chunks=(8, 8))
    properties = ImageProperties(
        name="input",
        semantic_type=SemanticType.RAW,
        voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
        image_layout=ImageLayout.YX,
        original_voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
    )
    image = PanSegImage(array, properties)

    seen_blocks = []
    original_apply = dataprocessing_module.apply_gaussian

    def logging_apply(block, sigma_array):
        seen_blocks.append((tuple(block.shape), np.array(sigma_array, copy=True)))
        return original_apply(block, sigma_array)

    monkeypatch.setattr(dataprocessing_module, "apply_gaussian", logging_apply)

    with streaming_mode(True):
        result = gaussian_smoothing_task(image=image, sigma=0.5)

    # Graph construction is lazy: no source read and no block evaluator call.
    assert source.request_count == 0
    assert seen_blocks == []
    assert result.is_lazy
    assert result.lazy_data.chunks == ((8, 8, 8), (8, 8, 8))

    computed = result.lazy_data.compute(scheduler="single-threaded")
    np.testing.assert_array_equal(computed, eager_vigra_reference(data, 0.5))

    # Global sigma_eff=0.5 gives halo 2 per side; an interior 8x8 output block
    # therefore receives a 12x12 padded block, and no block spans the image.
    expected_sigma = np.array([0.5, 0.5])
    assert seen_blocks
    assert any(shape == (12, 12) for shape, _ in seen_blocks)
    for shape, sigma_array in seen_blocks:
        assert all(extent <= 12 for extent in shape)
        assert shape != (24, 24)
        np.testing.assert_array_equal(sigma_array, expected_sigma)
    for region in source.requests:
        assert not all(
            entry.start in (0, None) and entry.stop == extent
            for entry, extent in zip(region, data.shape)
        )


def test_streaming_gaussian_chunk_width_fixed_while_z_grows():
    small = fixture_data((8, 16, 16), seed=20)
    large = fixture_data((32, 16, 16), seed=21)
    chunks = (4, 8, 8)
    small_image, small_source = make_lazy_image(
        small, "ZYX", chunks=chunks, name="small"
    )
    large_image, large_source = make_lazy_image(
        large, "ZYX", chunks=chunks, name="large"
    )

    with streaming_mode(True):
        small_result = gaussian_smoothing_task(image=small_image, sigma=0.5)
        large_result = gaussian_smoothing_task(image=large_image, sigma=0.5)

    assert small_source.request_count == large_source.request_count == 0
    assert small_result.lazy_data.chunks == ((4, 4), (8, 8), (8, 8))
    assert large_result.lazy_data.chunks == ((4,) * 8, (8, 8), (8, 8))
    assert set(small_result.lazy_data.chunks[0]) == {4}
    assert set(large_result.lazy_data.chunks[0]) == {4}
    assert small_result.lazy_data.chunks[1:] == large_result.lazy_data.chunks[1:]

    capability = workflow_handler.func_registry.get_streaming_capability(
        "gaussian_smoothing_task"
    )
    assert capability is not None
    small_working_set = capability.check({"image": small_image, "sigma": 0.5})
    large_working_set = capability.check({"image": large_image, "sigma": 0.5})
    assert small_working_set == large_working_set
    assert small_working_set.unit_name == "one padded Gaussian block and output"


@pytest.mark.parametrize(
    "dtype, expected_total",
    [(np.float32, 832), (np.uint16, 544)],
)
def test_streaming_gaussian_working_set_is_padded_block_plus_output(
    low_budget, dtype, expected_total
):
    data = fixture_data((24, 24), seed=22, dtype=dtype)
    image, source = make_lazy_image(data, "YX", chunks=(8, 8), name="input")
    capability = workflow_handler.func_registry.get_streaming_capability(
        "gaussian_smoothing_task"
    )
    assert capability is not None
    working_set = capability.check({"image": image, "sigma": 0.5})
    itemsize = np.dtype(dtype).itemsize
    # Output 8x8, padded 12x12 (halo 2 per side).
    assert working_set.decoded_input == 64 * itemsize
    assert working_set.halos == (144 - 64) * itemsize
    assert working_set.output_buffers == 64 * int(np.dtype(np.float32).itemsize)
    assert working_set.total_bytes == expected_total

    low_budget(expected_total - 1)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            gaussian_smoothing_task(image=image, sigma=0.5)
        assert exc_info.value.task_name == "gaussian_smoothing_task"
        assert "decoded_input=" in exc_info.value.reason
        assert "halos=" in exc_info.value.reason
        assert "output_buffers=" in exc_info.value.reason
    assert source.request_count == 0

    low_budget(expected_total)
    with streaming_mode(True):
        result = gaussian_smoothing_task(image=image, sigma=0.5)
    assert result.is_lazy
    assert source.request_count == 0
    np.testing.assert_array_equal(
        result.lazy_data.compute(scheduler="single-threaded"),
        eager_vigra_reference(data, 0.5),
    )


def test_streaming_gaussian_dispatch_refusals_before_reads():
    data = fixture_data((6, 8), seed=23)
    image, source = make_lazy_image(data, "YX", chunks=(3, 4), name="image")
    multichannel, multichannel_source = make_lazy_image(
        fixture_data((2, 6, 8), seed=24),
        "CYX",
        chunks=(1, 3, 4),
        name="multi",
    )
    volume_multi, volume_multi_source = make_lazy_image(
        fixture_data((2, 4, 6, 8), seed=25),
        "CZYX",
        chunks=(1, 2, 3, 4),
        name="volume_multi",
    )
    registered = workflow_handler.func_registry.get_func("gaussian_smoothing_task")

    with streaming_mode(True):
        for sigma in (-0.1, np.nan, -math.inf):
            with pytest.raises(StreamingUnsupportedError) as sigma_exc:
                gaussian_smoothing_task(image=image, sigma=sigma)
            assert sigma_exc.value.task_name == "gaussian_smoothing_task"
            assert "sigma" in sigma_exc.value.reason

            with pytest.raises(StreamingUnsupportedError) as registered_exc:
                registered(image=image, sigma=sigma)
            assert registered_exc.value.task_name == "gaussian_smoothing_task"

        for multi in (multichannel, volume_multi):
            with pytest.raises(StreamingUnsupportedError) as multi_exc:
                gaussian_smoothing_task(image=multi, sigma=1.0)
            assert multi_exc.value.task_name == "gaussian_smoothing_task"
            assert "multichannel" in multi_exc.value.reason

            with pytest.raises(StreamingUnsupportedError) as registered_multi_exc:
                registered(image=multi, sigma=1.0)
            assert registered_multi_exc.value.task_name == "gaussian_smoothing_task"
            assert "multichannel" in registered_multi_exc.value.reason

    assert (
        source.request_count
        == multichannel_source.request_count
        == volume_multi_source.request_count
        == 0
    )


def test_gaussian_task_eager_numpy_path_unchanged():
    data = fixture_data((11, 13), seed=26)
    image = make_eager_image(data, "YX", name="input")

    with streaming_mode(False):
        eager_result = gaussian_smoothing_task(image=image, sigma=1.0)
    assert not eager_result.is_lazy
    np.testing.assert_array_equal(
        eager_result.get_data(), eager_vigra_reference(data, 1.0)
    )

    # NumPy-backed data keeps eager loading even when the workflow mode is
    # streaming; only lazy data selects the lazy sibling.
    with streaming_mode(True):
        streaming_numpy_result = gaussian_smoothing_task(image=image, sigma=0.5)
    assert not streaming_numpy_result.is_lazy
    np.testing.assert_array_equal(
        streaming_numpy_result.get_data(), eager_vigra_reference(data, 0.5)
    )


def test_gaussian_streaming_check_handles_unknown_chunks_as_refusal():
    data = fixture_data((6, 8), seed=27)
    image, source = make_lazy_image(data, "YX", chunks=(3, 4), name="image")
    unknown_array = image.lazy_data[image.lazy_data[:, 0] > 0.5]
    unknown = image.derive_new(unknown_array, name="unknown")

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            gaussian_smoothing_task(image=unknown, sigma=0.5)
        assert exc_info.value.task_name == "gaussian_smoothing_task"
        assert "cannot estimate" in exc_info.value.reason
    assert source.request_count == 0


_RSS_CHILD_SCRIPT = r"""
import importlib.util
import resource
import sys

import dask.array as da
import numpy as np

z_extent = int(sys.argv[1])
source_path = sys.argv[2]
sigma = float(sys.argv[3])

spec = importlib.util.spec_from_file_location(
    "gaussian_dataprocessing", source_path
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

chunks = (32, 64, 64)
source = da.ones((z_extent, 128, 128), chunks=chunks, dtype=np.uint16)
smoothed = module.image_gaussian_smoothing_lazy(source, sigma=sigma)
starts = [np.cumsum((0,) + axis) for axis in smoothed.chunks]
for i in range(len(smoothed.chunks[0])):
    for j in range(len(smoothed.chunks[1])):
        for k in range(len(smoothed.chunks[2])):
            value = smoothed[
                starts[0][i] : starts[0][i + 1],
                starts[1][j] : starts[1][j + 1],
                starts[2][k] : starts[2][k + 1],
            ].compute(scheduler="single-threaded")
            del value
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
"""


@pytest.mark.slow
def test_streaming_gaussian_fresh_process_peak_rss_holds_working_unit():
    source_path = str(os.path.abspath(dataprocessing_module.__file__))
    env = os.environ.copy()

    def child_peak_kib(z_extent):
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                _RSS_CHILD_SCRIPT,
                str(z_extent),
                source_path,
                "0.5",
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        return int(lines[-1])

    small_peak = child_peak_kib(64) * 1024
    large_peak = child_peak_kib(256) * 1024
    # One padded block: output (32, 64, 64), halo 2 per side -> padded
    # (36, 68, 68). Source uint16 padded bytes + float32 output bytes.
    working_unit = (36 * 68 * 68) * 2 + (32 * 64 * 64) * 4
    noise_margin = 2_500_000
    growth = large_peak - small_peak
    assert growth < working_unit + noise_margin, (
        f"peak RSS grew by {growth} bytes from Z=64 to Z=256 "
        f"(working unit {working_unit} bytes)"
    )
