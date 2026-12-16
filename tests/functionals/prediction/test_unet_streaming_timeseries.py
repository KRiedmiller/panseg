"""Ticket 31: streaming U-Net across timepoints, budgets, retries and progress."""

import gc
import math
import threading
import time
import warnings
import weakref
from pathlib import Path

import dask
import dask.array as da
import numpy as np
import pytest
import torch

import panseg.functionals.prediction.streaming as streaming_module
from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
)
from panseg.core.streaming import (
    DEFAULT_DEVICE_AVAILABLE_MEMORY_FRACTION,
    DEVICE_BUDGET_ENV_VAR,
    DeviceWorkingSet,
    StreamingUnsupportedError,
    check_device_working_set,
    device_memory_budget,
    host_memory_budget,
    streaming_mode,
)
from panseg.functionals.prediction import unet_prediction
from panseg.functionals.prediction.prediction import resolve_native_unet_plan
from panseg.functionals.prediction.streaming import (
    check_unet_prediction_streaming,
    is_streaming_unet_output,
    unet_prediction_streaming,
    unet_prediction_streaming_timeseries,
    unet_streaming_device_working_set,
    unet_streaming_working_set,
)
from panseg.functionals.prediction.utils.slice_builder import patch_starts
from panseg.functionals.segmentation import gasp
from panseg.functionals.segmentation.gasp_streaming import streaming_gasp
from panseg.functionals.training.model import UNet2D, UNet3D
from panseg.io.voxelsize import VoxelSize
from panseg.tasks import workflow_handler as workflow_handler_module
from panseg.tasks.prediction_tasks import unet_prediction_task
from panseg.tasks.workflow_handler import workflow_handler
from tests.streaming.lazy_source import SliceLoggedSource

MODEL_CONFIG = """model:
  name: {name}
  in_channels: {in_channels}
  out_channels: {out_channels}
  final_sigmoid: true
  layer_order: gcr
  f_maps: [8, 16]
  num_groups: 4
"""


@pytest.fixture(autouse=True)
def _clean_state():
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    yield
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)


class _Tracker:
    total = 0
    progress = 0


def _write_model(path: Path, model, name: str, in_channels: int, out_channels: int):
    path.mkdir(parents=True, exist_ok=True)
    config = path / "config_train.yml"
    config.write_text(
        MODEL_CONFIG.format(
            name=name,
            in_channels=in_channels,
            out_channels=out_channels,
        )
    )
    weights = path / "weights.pytorch"
    torch.save(model.state_dict(), weights)
    return config, weights


def _lazy_image(
    raw: np.ndarray,
    layout: str,
    chunks: tuple[int, ...],
    *,
    name: str = "image",
    voxel_size=(2.0, 3.0, 4.0),
    t_spacing: float | None = None,
    source_file_name: str | None = None,
):
    source = SliceLoggedSource(raw)
    voxel = VoxelSize(voxels_size=voxel_size, unit="um")
    properties = ImageProperties(
        name=name,
        semantic_type=SemanticType.RAW,
        voxel_size=voxel,
        image_layout=ImageLayout(layout),
        original_voxel_size=voxel,
        t_spacing=t_spacing,
        source_file_name=source_file_name,
    )
    return PanSegImage(source.to_dask(chunks=chunks), properties), source


def _scaled_channels(raw: np.ndarray, axis: int = 0) -> np.ndarray:
    scales = np.linspace(1.5, 4.5, raw.shape[axis], dtype=np.float32)
    shape = [1] * raw.ndim
    shape[axis] = raw.shape[axis]
    return raw * scales.reshape(shape)


def _bounded_requests(source: SliceLoggedSource, shape: tuple[int, ...]) -> None:
    assert source.request_count > 0
    full_volume = math.prod(shape)
    for region in source.requests:
        assert len(region) == len(shape)
        for entry, extent in zip(region, shape):
            assert entry.step in (None, 1)
            assert 0 <= entry.start <= entry.stop <= extent
        volume = math.prod(max(0, entry.stop - entry.start) for entry in region)
        assert volume < full_volume


@pytest.mark.parametrize(
    (
        "model_name",
        "model_factory",
        "in_channels",
        "out_channels",
        "layout",
        "frame_shape",
        "patch",
        "halo",
    ),
    [
        (
            "UNet2D",
            lambda: UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4),
            1,
            2,
            "TYX",
            (17, 19),
            (1, 8, 8),
            (0, 2, 2),
        ),
        (
            "UNet2D",
            lambda: UNet2D(2, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4),
            2,
            2,
            "TCYX",
            (13, 15),
            (1, 8, 8),
            (0, 2, 2),
        ),
        (
            "UNet3D",
            lambda: UNet3D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4),
            1,
            2,
            "TZYX",
            (5, 11, 15),
            (4, 8, 8),
            (1, 2, 2),
        ),
        (
            "UNet3D",
            lambda: UNet3D(2, 3, final_sigmoid=True, f_maps=[8, 16], num_groups=4),
            2,
            3,
            "TCZYX",
            (3, 9, 11),
            (2, 8, 8),
            (1, 2, 2),
        ),
    ],
    ids=["tyx", "tcyx", "tzyx", "tczyx"],
)
def test_streaming_timeseries_matches_eager_and_preserves_metadata(
    tmp_path,
    model_name,
    model_factory,
    in_channels,
    out_channels,
    layout,
    frame_shape,
    patch,
    halo,
):
    torch.manual_seed(7)
    model = model_factory()
    config, weights = _write_model(
        tmp_path, model, model_name, in_channels, out_channels
    )
    n_timepoints = 3
    if layout.startswith("TC"):
        shape = (n_timepoints, in_channels) + frame_shape
    else:
        shape = (n_timepoints,) + frame_shape
    raw = np.random.default_rng(11).random(shape).astype(np.float32)
    if "C" in layout:
        raw = _scaled_channels(raw, axis=layout.index("C"))
    chunks = tuple(max(1, extent // 2) for extent in raw.shape)
    image, source = _lazy_image(
        raw,
        layout,
        chunks,
        name="series",
        voxel_size=(0.5, 0.25, 0.125),
        t_spacing=2.5,
        source_file_name="series_source.ome.tif",
    )

    eager_results = unet_prediction_task(
        image=image.derive_new(raw, name="eager_series"),
        model_name=None,
        model_id=None,
        patch=patch,
        patch_halo=halo,
        device="cpu",
        config_path=config,
        model_weights_path=weights,
        disable_tqdm=True,
    )
    with streaming_mode(True):
        results = unet_prediction_task(
            image=image,
            model_name=None,
            model_id=None,
            patch=patch,
            patch_halo=halo,
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
        )
    assert source.request_count == 0
    assert len(results) == len(eager_results) == out_channels
    output_layout = "T" + layout.replace("C", "").replace("T", "")
    for index, (result, eager_result) in enumerate(zip(results, eager_results)):
        assert result.is_lazy
        assert result.semantic_type == SemanticType.PREDICTION
        assert result.image_layout == eager_result.image_layout
        assert result.image_layout.value == output_layout
        assert result.shape == eager_result.shape
        assert result.voxel_size == eager_result.voxel_size
        assert result.original_voxel_size == eager_result.original_voxel_size
        assert result.properties.t_spacing == 2.5
        assert result.source_file_name == eager_result.source_file_name
        assert result.source_file_name == "series_source.ome.tif"
        assert result.name == f"series__prediction_{index}"
        with pytest.raises(ValueError, match="lazy"):
            result.get_data()
        np.testing.assert_allclose(
            result.lazy_data.compute(),
            eager_result.get_data(),
            rtol=1e-5,
            atol=1e-5,
        )
    _bounded_requests(source, raw.shape)


def test_streaming_timeseries_marker_preserved_across_timepoint_views(tmp_path):
    torch.manual_seed(18)
    model = UNet2D(1, 1, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 1)
    raw = np.random.default_rng(19).random((2, 10, 12)).astype(np.float32)
    image, source = _lazy_image(raw, "TYX", (1, 4, 4), name="series")
    with streaming_mode(True):
        result = unet_prediction_task(
            image=image,
            model_name=None,
            model_id=None,
            patch=(1, 6, 6),
            patch_halo=(0, 2, 2),
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
        )
    prediction = result if not isinstance(result, list) else result[0]
    assert source.request_count == 0
    assert is_streaming_unet_output(prediction.lazy_data)
    assert not is_streaming_unet_output(prediction.lazy_data[0])
    frames = prediction.split_timepoints()
    assert len(frames) == 2
    for frame in frames:
        assert is_streaming_unet_output(frame.lazy_data)
        assert not is_streaming_unet_output(frame.lazy_data * 2)
    frame_boundary = prediction.timepoint_view(0).lazy_data
    assert is_streaming_unet_output(frame_boundary)
    superpixels = ((np.indices(raw.shape[1:]).sum(axis=0) // 4) % 9).astype(np.int64)
    output = streaming_gasp(
        frame_boundary,
        superpixels,
        beta=0.5,
        post_minsize=0,
        streaming_enabled=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        computed = np.asarray(output)
        expected = gasp(
            np.asarray(frame_boundary),
            superpixels=superpixels,
            beta=0.5,
            post_minsize=0,
        )
    assert computed.shape == raw.shape[1:]
    np.testing.assert_array_equal(computed, expected)
    for resource in getattr(output, "_panseg_runtime_resources", ()):
        resource.release()


def test_per_timepoint_statistics_are_independent(tmp_path, monkeypatch):
    torch.manual_seed(17)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    frames = np.stack(
        [
            np.random.default_rng(seed).random((10, 12)).astype(np.float32) * scale
            for seed, scale in ((1, 0.5), (2, 3.0), (3, 9.0))
        ]
    )
    image, source = _lazy_image(frames, "TYX", (1, 4, 4))
    stats_calls = []
    original_stats = streaming_module._stats_body

    def recording_stats(source_arg):
        result = original_stats(source_arg)
        stats_calls.append(result)
        return result

    monkeypatch.setattr(streaming_module, "_stats_body", recording_stats)
    eager = unet_prediction_task(
        image=image.derive_new(frames, name="eager"),
        model_name=None,
        model_id=None,
        patch=(1, 6, 6),
        patch_halo=(0, 2, 2),
        device="cpu",
        config_path=config,
        model_weights_path=weights,
        disable_tqdm=True,
    )
    with streaming_mode(True):
        results = unet_prediction_task(
            image=image,
            model_name=None,
            model_id=None,
            patch=(1, 6, 6),
            patch_halo=(0, 2, 2),
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
        )
    assert source.request_count == 0
    computed = dask.compute(*(result.lazy_data for result in results))
    assert len(stats_calls) == 3
    means = [float(mean) for mean, _std in stats_calls]
    assert len({round(mean, 3) for mean in means}) == 3
    for computed_result, eager_result in zip(computed, eager):
        np.testing.assert_allclose(
            computed_result, eager_result.get_data(), rtol=1e-5, atol=1e-5
        )
    _bounded_requests(source, frames.shape)


def test_timeseries_working_set_is_fixed_as_time_and_extent_grow(tmp_path):
    torch.manual_seed(19)
    model = UNet3D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet3D", 1, 2)
    patch = (2, 8, 8)
    halo = (1, 2, 2)

    def working_set_for(shape):
        raw = np.zeros(shape, dtype=np.float32)
        # Fixed source chunk shapes keep the source-chunk term fixed while T
        # and spatial extent grow.
        image, _ = _lazy_image(raw, "TZYX", (1, 2, 4, 4))
        working = check_unet_prediction_streaming(
            {
                "image": image,
                "model_name": None,
                "model_id": None,
                "config_path": config,
                "model_weights_path": weights,
                "patch": patch,
                "patch_halo": halo,
                "device": "cpu",
            }
        )
        plan = resolve_native_unet_plan(
            shape[1:],
            "ZYX",
            model,
            {"in_channels": 1, "out_channels": 2},
            patch=patch,
            patch_halo=halo,
            device="cpu",
            log_plan=False,
        )
        return working, unet_streaming_device_working_set(
            plan, device="cpu", batch_size=1
        ).bytes

    small = working_set_for((2, 4, 16, 16))
    larger_t = working_set_for((6, 4, 16, 16))
    larger_z = working_set_for((2, 12, 16, 16))
    for current in (larger_t, larger_z):
        assert current[0] is not None
        assert current[0].total_bytes == small[0].total_bytes
        assert current[0].components() == small[0].components()
        assert current[1] == small[1]
    assert small[0].total_bytes > 0


def test_executor_bounds_frame_graph_work_and_releases_frame_results(
    tmp_path, monkeypatch
):
    torch.manual_seed(21)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(22).random((4, 10, 12)).astype(np.float32)
    image, source = _lazy_image(raw, "TYX", (1, 4, 4), name="series")

    lock = threading.Lock()
    active = 0
    max_active = 0
    frame_calls = []
    original_build = streaming_module._build_frame_graph

    def slow_build(run, frame_raw, *, frame_index=0):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
            frame_calls.append(frame_index)
        try:
            time.sleep(0.002)
            return original_build(run, frame_raw, frame_index=frame_index)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(streaming_module, "_build_frame_graph", slow_build)

    released_results = []
    original_add = workflow_handler_module._StreamingTimepointOutputAccumulator.add

    def recording_add(self, index, result):
        original_add(self, index, result)
        released_results.extend((index, weakref.ref(output)) for output in result)

    monkeypatch.setattr(
        workflow_handler_module._StreamingTimepointOutputAccumulator,
        "add",
        recording_add,
    )
    with streaming_mode(True):
        results = unet_prediction_task(
            image=image,
            model_name=None,
            model_id=None,
            patch=(1, 6, 6),
            patch_halo=(0, 2, 2),
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
        )
    assert source.request_count == 0
    assert frame_calls == [0, 1, 2, 3]
    assert max_active == 1
    gc.collect()
    # Every per-timepoint result is absorbed as lazy pieces and released before
    # the run finishes.
    assert all(ref() is None for _index, ref in released_results)
    computed = dask.compute(*(result.lazy_data for result in results))
    assert computed[0].shape == raw.shape
    _bounded_requests(source, raw.shape)


def test_host_and_device_admission_are_separate_and_refuse_before_reads_or_model(
    tmp_path, monkeypatch
):
    torch.manual_seed(23)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(24).random((2, 10, 12)).astype(np.float32)
    image, source = _lazy_image(raw, "TYX", (1, 4, 4))
    patch = (1, 6, 6)
    halo = (0, 2, 2)
    args = {
        "image": image,
        "model_name": None,
        "model_id": None,
        "patch": patch,
        "patch_halo": halo,
        "device": "cpu",
        "config_path": config,
        "model_weights_path": weights,
        "disable_tqdm": True,
    }
    working_set = check_unet_prediction_streaming(dict(args))
    assert working_set is not None
    plan = resolve_native_unet_plan(
        raw.shape[1:],
        "YX",
        model,
        {"in_channels": 1, "out_channels": 2},
        patch=patch,
        patch_halo=halo,
        device="cpu",
        log_plan=False,
    )
    device_unit = unet_streaming_device_working_set(
        plan, device="cpu", batch_size=1
    ).bytes
    calls = []

    def forbidden_model(*args, **kwargs):
        calls.append("model")
        raise AssertionError("model construction must follow admission")

    monkeypatch.setattr(
        streaming_module, "create_native_unet_from_metadata", forbidden_model
    )
    monkeypatch.setattr(
        "panseg.functionals.prediction.streaming.load_native_unet_weights",
        lambda *args, **kwargs: calls.append("weights"),
    )

    # Device budget below the minimum working unit refuses before reads/model,
    # even when the host budget is generous.
    monkeypatch.setenv("PANSEG_STREAMING_BUDGET_BYTES", str(10**9))
    monkeypatch.setenv(DEVICE_BUDGET_ENV_VAR, str(device_unit - 1))
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            unet_prediction_task(**args)
    assert exc_info.value.task_name == "unet_prediction_task"
    assert "device memory budget" in exc_info.value.reason
    assert source.request_count == 0
    assert calls == []

    # Host budget below the working unit refuses independently when the device
    # budget is sufficient.
    monkeypatch.setenv(DEVICE_BUDGET_ENV_VAR, str(device_unit * 4))
    monkeypatch.setenv(
        "PANSEG_STREAMING_BUDGET_BYTES", str(working_set.total_bytes - 1)
    )
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            unet_prediction_task(**args)
    assert "host memory budget" in exc_info.value.reason
    assert source.request_count == 0
    assert calls == []

    # Core device admission never consults the host budget and vice versa.
    device_set = DeviceWorkingSet(device="cpu", bytes=device_unit)
    monkeypatch.setenv("PANSEG_STREAMING_BUDGET_BYTES", "0")
    check_device_working_set("probe", device_set, budget_bytes=device_unit)
    monkeypatch.setenv("PANSEG_STREAMING_BUDGET_BYTES", str(10**9))
    monkeypatch.setenv(DEVICE_BUDGET_ENV_VAR, str(device_unit - 1))
    assert device_memory_budget("cpu") == device_unit - 1
    assert host_memory_budget() == 10**9
    with pytest.raises(StreamingUnsupportedError):
        check_device_working_set("probe", device_set, budget_bytes=device_unit - 1)


def test_device_budget_retry_keeps_spatial_plan_and_discards_partial_work(
    tmp_path, monkeypatch
):
    torch.manual_seed(25)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(26).random((4, 8, 8)).astype(np.float32)
    image, source = _lazy_image(raw, "ZYX", (1, 4, 4))
    patch = (1, 2, 2)
    halo = (0, 1, 1)
    plan = resolve_native_unet_plan(
        raw.shape,
        "ZYX",
        model,
        {"in_channels": 1, "out_channels": 2},
        patch=patch,
        patch_halo=halo,
        device="cpu",
        log_plan=False,
    )
    unit = unet_streaming_device_working_set(plan, device="cpu", batch_size=1).bytes
    monkeypatch.setenv(DEVICE_BUDGET_ENV_VAR, str(unit * 4))
    tracker = _Tracker()
    forward_shapes = []
    original_forward = UNet2D.forward

    def recording_forward(self, x):
        forward_shapes.append(int(x.shape[0]))
        return original_forward(self, x)

    monkeypatch.setattr(UNet2D, "forward", recording_forward)
    checked_batches = []
    original_check = streaming_module._check_device_batch

    def recording_check(*args, **kwargs):
        checked_batches.append(int(args[6]))
        return original_check(*args, **kwargs)

    monkeypatch.setattr(streaming_module, "_check_device_batch", recording_check)
    attempt_plans = []
    original_attempt = streaming_module._evaluate_output_group_attempt

    def recording_attempt(*args, **kwargs):
        attempt_plans.append(
            (int(args[-1]), tuple(descriptor[0] for descriptor in args[1]))
        )
        return original_attempt(*args, **kwargs)

    monkeypatch.setattr(
        streaming_module, "_evaluate_output_group_attempt", recording_attempt
    )
    with streaming_mode(True):
        lazy = unet_prediction_streaming(
            raw=image.lazy_data,
            input_layout="ZYX",
            model_name=None,
            model_id=None,
            patch=patch,
            patch_halo=halo,
            single_batch_mode=False,
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            tracker=tracker,
            disable_tqdm=True,
        )
    assert source.request_count == 0
    assert tracker.progress == 0
    assert tracker.total > 0
    assert forward_shapes == []
    # Lower the device budget after graph construction: each output group
    # retries with a smaller batch while keeping the same spatial patch plan.
    monkeypatch.setenv(DEVICE_BUDGET_ENV_VAR, str(unit * 2))
    result = np.asarray(lazy.compute())
    eager = unet_prediction(
        raw=raw,
        input_layout="ZYX",
        model_name=None,
        model_id=None,
        patch=patch,
        patch_halo=halo,
        device="cpu",
        config_path=config,
        model_weights_path=weights,
        disable_tqdm=True,
    )
    np.testing.assert_allclose(result, eager, rtol=1e-5, atol=1e-5)
    assert forward_shapes
    assert max(forward_shapes) <= 2
    assert 4 in checked_batches and 2 in checked_batches
    # A group retried from batch 4 to batch 2 with the identical patch starts
    # and spatial plan.
    plans_by_batch = {}
    for batch, starts in attempt_plans:
        plans_by_batch.setdefault(batch, []).append(starts)
    assert any(plan in plans_by_batch.get(2, []) for plan in plans_by_batch.get(4, []))
    assert tracker.progress == tracker.total
    _bounded_requests(source, raw.shape)


def test_oom_retry_discards_unfinished_results_and_failed_attempts_do_not_tick_progress(
    tmp_path, monkeypatch
):
    torch.manual_seed(27)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(28).random((2, 8, 8)).astype(np.float32)
    image, source = _lazy_image(raw, "ZYX", (1, 4, 4))
    patch = (1, 4, 4)
    halo = (0, 2, 2)
    plan = resolve_native_unet_plan(
        raw.shape,
        "ZYX",
        model,
        {"in_channels": 1, "out_channels": 2},
        patch=patch,
        patch_halo=halo,
        device="cpu",
        log_plan=False,
    )
    unit = unet_streaming_device_working_set(plan, device="cpu", batch_size=1).bytes
    monkeypatch.setenv(DEVICE_BUDGET_ENV_VAR, str(unit * 2))

    live_results = []
    lock = threading.Lock()
    original_batch = streaming_module._predict_patch_batch_body
    original_single = streaming_module._predict_patch_body
    original_forward = streaming_module.run_model_forward
    forward_calls = []
    fail_once = {"done": False}

    def tracking_batch(*args, **kwargs):
        results = original_batch(*args, **kwargs)
        with lock:
            live_results.extend(weakref.ref(result) for result in results)
        return results

    def tracking_single(*args, **kwargs):
        result = original_single(*args, **kwargs)
        with lock:
            live_results.append(weakref.ref(result))
        return result

    def ooming_forward(*args, **kwargs):
        tensor = args[1]
        batch = int(tensor.shape[0])
        forward_calls.append(batch)
        if batch > 1 and not fail_once["done"]:
            fail_once["done"] = True
            raise RuntimeError("CUDA out of memory")
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(streaming_module, "_predict_patch_batch_body", tracking_batch)
    monkeypatch.setattr(streaming_module, "_predict_patch_body", tracking_single)
    monkeypatch.setattr(streaming_module, "run_model_forward", ooming_forward)
    tracker = _Tracker()
    observed_live_at_retry = []
    original_check = streaming_module._check_device_batch

    def check_and_record(*args, **kwargs):
        if fail_once["done"] and not observed_live_at_retry:
            # Refcount-cleared results from the failed attempt are gone before
            # the retry starts.
            gc.collect()
            with lock:
                observed_live_at_retry.append(
                    sum(ref() is not None for ref in live_results)
                )
        return original_check(*args, **kwargs)

    monkeypatch.setattr(streaming_module, "_check_device_batch", check_and_record)
    with streaming_mode(True):
        lazy = unet_prediction_streaming(
            raw=image.lazy_data,
            input_layout="ZYX",
            model_name=None,
            model_id=None,
            patch=patch,
            patch_halo=halo,
            single_batch_mode=False,
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            tracker=tracker,
            disable_tqdm=True,
        )
    # Compute one bounded output group so the retry happens inside one task.
    result = np.asarray(lazy[:, 0:1, :, :].compute())
    eager = unet_prediction(
        raw=raw,
        input_layout="ZYX",
        model_name=None,
        model_id=None,
        patch=patch,
        patch_halo=halo,
        device="cpu",
        config_path=config,
        model_weights_path=weights,
        disable_tqdm=True,
    )
    np.testing.assert_allclose(result, eager[:, 0:1], rtol=1e-5, atol=1e-5)
    assert forward_calls[0] == 2
    assert any(call == 1 for call in forward_calls)
    assert all(call <= 2 for call in forward_calls)
    assert tracker.progress == 1
    assert observed_live_at_retry == [0]
    _bounded_requests(source, raw.shape)


def test_minimum_working_unit_oom_refuses_without_geometry_change(
    tmp_path, monkeypatch
):
    torch.manual_seed(29)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(30).random((4, 8, 8)).astype(np.float32)
    image, source = _lazy_image(raw, "ZYX", (1, 4, 4))
    patch = (1, 6, 6)
    halo = (0, 2, 2)

    def always_oom(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(streaming_module, "run_model_forward", always_oom)
    with streaming_mode(True):
        lazy = unet_prediction_streaming(
            raw=image.lazy_data,
            input_layout="ZYX",
            model_name=None,
            model_id=None,
            patch=patch,
            patch_halo=halo,
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
        )
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        lazy.compute()
    assert exc_info.value.task_name == "unet_prediction_task"
    assert "batch size 1" in exc_info.value.reason
    assert "spatial plan" in exc_info.value.reason
    assert f"{patch}" in exc_info.value.reason
    assert f"{halo}" in exc_info.value.reason
    _bounded_requests(source, raw.shape)


def test_progress_reports_completed_work_only_for_lazy_output(tmp_path, monkeypatch):
    torch.manual_seed(31)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(32).random((2, 12, 12)).astype(np.float32)
    image, source = _lazy_image(raw, "TYX", (1, 4, 4), name="series")
    tracker = _Tracker()
    with streaming_mode(True):
        results = unet_prediction_task(
            image=image,
            model_name=None,
            model_id=None,
            patch=(1, 6, 6),
            patch_halo=(0, 2, 2),
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
            _tracker=tracker,
        )
    assert source.request_count == 0
    assert tracker.total == 2
    assert tracker.progress == 0
    # Computing one bounded timepoint's output updates progress only when that
    # timepoint's completed work was actually produced.
    results[0].lazy_data[0:1].compute()
    assert tracker.progress == 1
    dask.compute(*(result.lazy_data for result in results))
    assert tracker.progress == tracker.total == 2


def test_shared_gate_bounds_parallel_timeseries_working_units(
    tmp_path, monkeypatch, low_budget
):
    torch.manual_seed(33)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(34).random((4, 8, 8)).astype(np.float32)

    class Activity:
        def __init__(self):
            self.lock = threading.Lock()
            self.active = 0
            self.max_active = 0

        def enter(self):
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)

        def exit(self):
            with self.lock:
                self.active -= 1

    activity = Activity()
    for name in ("_stats_body", "_predict_patch_body", "_evaluate_output_block_body"):
        original = getattr(streaming_module, name)

        def wrapped(*args, _original=original, **kwargs):
            activity.enter()
            try:
                time.sleep(0.001)
                return _original(*args, **kwargs)
            finally:
                activity.exit()

        monkeypatch.setattr(streaming_module, name, wrapped)

    image, source = _lazy_image(raw, "TYX", (1, 2, 2), name="series")
    patch = (1, 4, 4)
    halo = (0, 1, 1)
    working_set = check_unet_prediction_streaming(
        {
            "image": image,
            "model_name": None,
            "model_id": None,
            "config_path": config,
            "model_weights_path": weights,
            "patch": patch,
            "patch_halo": halo,
            "device": "cpu",
        }
    )
    assert working_set is not None
    low_budget(working_set.total_bytes)
    forward_calls = []
    original_forward = UNet2D.forward

    def counting_forward(self, x):
        forward_calls.append((tuple(x.shape)))
        return original_forward(self, x)

    monkeypatch.setattr(UNet2D, "forward", counting_forward)
    with streaming_mode(True):
        results = unet_prediction_task(
            image=image,
            model_name=None,
            model_id=None,
            patch=patch,
            patch_halo=halo,
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
        )
    computed = dask.compute(*(result.lazy_data for result in results))
    assert len(computed) == 2
    assert activity.max_active == 1
    assert forward_calls
    plan = resolve_native_unet_plan(
        raw.shape[1:],
        "YX",
        model,
        {"in_channels": 1, "out_channels": 2},
        patch=patch,
        patch_halo=halo,
        device="cpu",
        log_plan=False,
    )
    expected_per_frame = len(patch_starts(plan.domain_shape, plan.patch, plan.stride))
    assert len(forward_calls) >= raw.shape[0]
    assert len(forward_calls) < 2 * expected_per_frame * raw.shape[0]
    _bounded_requests(source, raw.shape)


def test_direct_streaming_function_supports_timeseries_layout(tmp_path):
    torch.manual_seed(37)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(38).random((2, 10, 12)).astype(np.float32)
    image, source = _lazy_image(raw, "TYX", (1, 4, 4))
    tracker = _Tracker()
    with streaming_mode(True):
        lazy = unet_prediction_streaming(
            raw=image.lazy_data,
            input_layout="TYX",
            model_name=None,
            model_id=None,
            patch=(1, 6, 6),
            patch_halo=(0, 2, 2),
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            tracker=tracker,
            disable_tqdm=True,
        )
    assert source.request_count == 0
    assert tracker.progress == 0
    assert lazy.shape == (2, 2, 1, 10, 12)
    computed = np.asarray(lazy.compute())
    for index in range(raw.shape[0]):
        eager = unet_prediction(
            raw=raw[index],
            input_layout="YX",
            model_name=None,
            model_id=None,
            patch=(1, 6, 6),
            patch_halo=(0, 2, 2),
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
        )
        np.testing.assert_allclose(computed[index], eager, rtol=1e-5, atol=1e-5)
    assert tracker.progress == tracker.total == 2
    _bounded_requests(source, raw.shape)


def test_timeseries_channel_mismatch_refused_before_reads(tmp_path):
    torch.manual_seed(35)
    model = UNet3D(2, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet3D", 2, 2)
    raw = np.random.default_rng(36).random((2, 1, 4, 8, 8)).astype(np.float32)
    image, source = _lazy_image(raw, "TCZYX", (1, 1, 2, 4, 4))
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            unet_prediction_task(
                image=image,
                model_name=None,
                model_id=None,
                patch=(2, 4, 4),
                patch_halo=(1, 1, 1),
                device="cpu",
                config_path=config,
                model_weights_path=weights,
            )
    assert exc_info.value.task_name == "unet_prediction_task"
    assert "channel" in exc_info.value.reason
    assert source.request_count == 0


def test_single_channel_timeseries_collapses_to_single_image_like_eager(tmp_path):
    torch.manual_seed(39)
    model = UNet2D(1, 1, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 1)
    raw = np.random.default_rng(40).random((2, 8, 8)).astype(np.float32)
    image, source = _lazy_image(
        raw,
        "TYX",
        (1, 4, 4),
        name="single",
        t_spacing=1.5,
        source_file_name="single_source.tif",
    )
    common = {
        "model_name": None,
        "model_id": None,
        "patch": (1, 4, 4),
        "patch_halo": (0, 1, 1),
        "device": "cpu",
        "config_path": config,
        "model_weights_path": weights,
        "disable_tqdm": True,
    }
    eager_result = unet_prediction_task(
        image=image.derive_new(raw, name="eager_single"), **common
    )
    assert isinstance(eager_result, PanSegImage)
    assert not isinstance(eager_result, list)

    with streaming_mode(True):
        result = unet_prediction_task(image=image, **common)
    assert isinstance(result, PanSegImage)
    assert not isinstance(result, list)
    assert source.request_count == 0
    assert result.image_layout == ImageLayout.TYX
    assert result.shape == eager_result.shape
    assert result.name == "single__prediction_0"
    assert result.properties.t_spacing == 1.5
    assert result.source_file_name == "single_source.tif"
    np.testing.assert_allclose(
        result.lazy_data.compute(), eager_result.get_data(), rtol=1e-5, atol=1e-5
    )

    with streaming_mode(True):
        direct = unet_prediction_streaming_timeseries(image=image, **common)
    assert isinstance(direct, PanSegImage)
    np.testing.assert_allclose(
        direct.lazy_data.compute(), eager_result.get_data(), rtol=1e-5, atol=1e-5
    )

    with streaming_mode(True):
        direct_raw = unet_prediction_streaming(
            raw=raw,
            input_layout="TYX",
            **common,
        )
    assert isinstance(direct_raw, da.Array)
    assert direct_raw.shape == (2, 1, 1, 8, 8)
    direct_raw_computed = np.asarray(direct_raw.compute())
    np.testing.assert_allclose(
        direct_raw_computed[:, 0, 0], eager_result.get_data(), rtol=1e-5, atol=1e-5
    )
    _bounded_requests(source, raw.shape)


def test_direct_input_image_preserves_singleton_axes():
    raw = np.zeros((1, 1, 1, 4, 4), dtype=np.float32)
    lazy = da.from_array(raw, chunks=(1, 1, 1, 2, 2))
    properties = ImageProperties(
        name="singleton",
        semantic_type=SemanticType.RAW,
        voxel_size=VoxelSize(),
        image_layout=ImageLayout.TCZYX,
        original_voxel_size=VoxelSize(),
    )
    view = streaming_module._DirectInputImage(lazy, properties)
    assert view.shape == (1, 1, 1, 4, 4)
    assert view.image_layout is ImageLayout.TCZYX
    assert view.is_timeseries
    frame = view.timepoint_view(0)
    assert isinstance(frame, streaming_module._DirectInputImage)
    assert frame.shape == (1, 1, 4, 4)
    assert frame.image_layout is ImageLayout.CZYX
    assert not frame.is_timeseries


def test_device_working_set_coefficient_cuda_safety_fraction_and_batch_cap(
    monkeypatch,
):
    torch.manual_seed(41)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    plan = resolve_native_unet_plan(
        (4, 8, 8),
        "ZYX",
        model,
        {"in_channels": 1, "out_channels": 2},
        patch=(1, 2, 2),
        patch_halo=(0, 1, 1),
        device="cpu",
        log_plan=False,
    )
    model_input = tuple(p + 2 * h for p, h in zip(plan.patch, plan.patch_halo))
    tensor_bytes = (
        math.prod(model_input) * (plan.in_channels + plan.out_channels) * 4 * 2
    )
    per_patch = tensor_bytes * streaming_module.DEVICE_WORKING_SET_ACTIVATION_FACTOR
    unit = unet_streaming_device_working_set(plan, device="cpu", batch_size=1).bytes
    assert streaming_module.DEVICE_WORKING_SET_ACTIVATION_FACTOR >= 2
    assert unit == per_patch
    assert (
        unet_streaming_device_working_set(plan, device="cpu", batch_size=3).bytes
        == 3 * per_patch
    )

    monkeypatch.delenv(DEVICE_BUDGET_ENV_VAR, raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda device=None: (100_000, 200_000),
    )
    assert device_memory_budget("cuda:0") == math.floor(
        100_000 * DEFAULT_DEVICE_AVAILABLE_MEMORY_FRACTION
    )
    monkeypatch.setenv(DEVICE_BUDGET_ENV_VAR, "12345")
    assert device_memory_budget("cuda:0") == 12345

    monkeypatch.delenv(DEVICE_BUDGET_ENV_VAR, raising=False)
    assert (
        streaming_module._initial_batch_size(
            plan,
            single_batch_mode=False,
            device="cuda",
            device_budget=unit * streaming_module.MAX_STREAMING_BATCH_SIZE,
            calibrated_budget=False,
        )
        == streaming_module.UNCALIBRATED_CUDA_MAX_BATCH_SIZE
    )
    calibrated = streaming_module._initial_batch_size(
        plan,
        single_batch_mode=False,
        device="cuda",
        device_budget=unit * streaming_module.MAX_STREAMING_BATCH_SIZE,
        calibrated_budget=True,
    )
    assert 1 < calibrated <= streaming_module.MAX_STREAMING_BATCH_SIZE


@pytest.mark.parametrize("expected_batch", [1, 2])
def test_host_budget_constrains_active_batch_independently_of_device(
    tmp_path, monkeypatch, expected_batch
):
    torch.manual_seed(42)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    patch = (1, 2, 2)
    halo = (0, 1, 1)
    raw = np.random.default_rng(43).random((4, 4)).astype(np.float32)
    image, source = _lazy_image(raw, "YX", (2, 2))
    plan = resolve_native_unet_plan(
        raw.shape,
        "YX",
        model,
        {"in_channels": 1, "out_channels": 2},
        patch=patch,
        patch_halo=halo,
        device="cpu",
        log_plan=False,
    )
    source_chunk = streaming_module._source_chunk_metadata(image.lazy_data, "YX", plan)
    working_sets = [
        unet_streaming_working_set(
            plan, source_chunk=source_chunk, batch_size=batch_size
        )
        for batch_size in range(1, streaming_module.MAX_STREAMING_BATCH_SIZE + 1)
    ]
    expected_working_set = working_sets[expected_batch - 1]
    if expected_batch > 1:
        assert expected_working_set.total_bytes > working_sets[0].total_bytes
    unit = unet_streaming_device_working_set(plan, device="cpu", batch_size=1).bytes
    kwargs = {
        "image": image,
        "model_name": None,
        "model_id": None,
        "patch": patch,
        "patch_halo": halo,
        "single_batch_mode": False,
        "device": "cpu",
        "config_path": config,
        "model_weights_path": weights,
        "disable_tqdm": True,
    }
    monkeypatch.setenv(DEVICE_BUDGET_ENV_VAR, str(unit * 4))
    monkeypatch.setenv(
        "PANSEG_STREAMING_BUDGET_BYTES",
        str(expected_working_set.total_bytes),
    )
    assert (
        check_unet_prediction_streaming(kwargs).total_bytes
        == working_sets[0].total_bytes
    )

    forward_shapes = []
    original_forward = UNet2D.forward

    def recording_forward(self, x):
        forward_shapes.append(int(x.shape[0]))
        return original_forward(self, x)

    monkeypatch.setattr(UNet2D, "forward", recording_forward)
    with streaming_mode(True):
        lazy = unet_prediction_streaming(
            raw=image.lazy_data,
            input_layout="YX",
            model_name=None,
            model_id=None,
            patch=patch,
            patch_halo=halo,
            single_batch_mode=False,
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
        )
    forward_shapes.clear()
    result = np.asarray(lazy.compute())
    eager = unet_prediction(
        raw=raw,
        input_layout="YX",
        model_name=None,
        model_id=None,
        patch=patch,
        patch_halo=halo,
        device="cpu",
        config_path=config,
        model_weights_path=weights,
        disable_tqdm=True,
    )
    np.testing.assert_allclose(result, eager, rtol=1e-5, atol=1e-5)
    assert forward_shapes and max(forward_shapes) == expected_batch
    assert all(batch <= expected_batch for batch in forward_shapes)
    _bounded_requests(source, raw.shape)


def test_explicit_device_budget_controls_execution_and_retry_over_environment(
    tmp_path, monkeypatch
):
    torch.manual_seed(44)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    patch = (1, 2, 2)
    halo = (0, 1, 1)
    raw = np.random.default_rng(45).random((4, 4)).astype(np.float32)
    image, source = _lazy_image(raw, "YX", (2, 2))
    plan = resolve_native_unet_plan(
        raw.shape,
        "YX",
        model,
        {"in_channels": 1, "out_channels": 2},
        patch=patch,
        patch_halo=halo,
        device="cpu",
        log_plan=False,
    )
    unit = unet_streaming_device_working_set(plan, device="cpu", batch_size=1).bytes
    max_batch = streaming_module.MAX_STREAMING_BATCH_SIZE
    explicit_budget = unit * max_batch
    forward_shapes = []
    original_forward = streaming_module.run_model_forward
    oom_enabled = {"value": False}

    def recording_forward(*args, **kwargs):
        tensor = args[1]
        batch = int(tensor.shape[0])
        forward_shapes.append(batch)
        if oom_enabled["value"] and batch > 1:
            raise RuntimeError("CUDA out of memory")
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(streaming_module, "run_model_forward", recording_forward)
    eager = unet_prediction(
        raw=raw,
        input_layout="YX",
        model_name=None,
        model_id=None,
        patch=patch,
        patch_halo=halo,
        device="cpu",
        config_path=config,
        model_weights_path=weights,
        disable_tqdm=True,
    )

    # A lower valid environment budget must not override the explicit one.
    monkeypatch.setenv(DEVICE_BUDGET_ENV_VAR, str(unit))
    with streaming_mode(True):
        lazy = unet_prediction_streaming(
            raw=image.lazy_data,
            input_layout="YX",
            model_name=None,
            model_id=None,
            patch=patch,
            patch_halo=halo,
            single_batch_mode=False,
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
            device_budget_bytes=explicit_budget,
        )
    np.testing.assert_allclose(np.asarray(lazy.compute()), eager, rtol=1e-5, atol=1e-5)
    assert forward_shapes == [max_batch]

    # Malformed environment must neither override the explicit budget nor leak
    # as a raw ValueError during an OOM retry.
    forward_shapes.clear()
    oom_enabled["value"] = True
    monkeypatch.setenv(DEVICE_BUDGET_ENV_VAR, "not-a-number")
    tracker = _Tracker()
    with streaming_mode(True):
        lazy = unet_prediction_streaming(
            raw=image.lazy_data,
            input_layout="YX",
            model_name=None,
            model_id=None,
            patch=patch,
            patch_halo=halo,
            single_batch_mode=False,
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            tracker=tracker,
            disable_tqdm=True,
            device_budget_bytes=explicit_budget,
        )
    np.testing.assert_allclose(np.asarray(lazy.compute()), eager, rtol=1e-5, atol=1e-5)
    assert max_batch in forward_shapes and 1 in forward_shapes
    assert max(forward_shapes) <= max_batch
    assert tracker.progress == tracker.total == 1
    _bounded_requests(source, raw.shape)


def test_malformed_device_budget_env_is_structured_at_compute(tmp_path, monkeypatch):
    torch.manual_seed(46)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(47).random((4, 4)).astype(np.float32)
    image, _source = _lazy_image(raw, "YX", (2, 2))
    monkeypatch.delenv(DEVICE_BUDGET_ENV_VAR, raising=False)
    with streaming_mode(True):
        lazy = unet_prediction_streaming(
            raw=image.lazy_data,
            input_layout="YX",
            model_name=None,
            model_id=None,
            patch=(1, 2, 2),
            patch_halo=(0, 1, 1),
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
        )
    monkeypatch.setenv(DEVICE_BUDGET_ENV_VAR, "invalid")
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        lazy.compute()
    assert exc_info.value.task_name == "unet_prediction_task"
    assert "device budget" in exc_info.value.reason


def test_device_budget_retry_through_timeseries_task_path_and_shared_gate(
    tmp_path, monkeypatch
):
    torch.manual_seed(48)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    patch = (1, 2, 2)
    halo = (0, 1, 1)
    raw = np.random.default_rng(49).random((2, 4, 4)).astype(np.float32)
    image, source = _lazy_image(raw, "TYX", (1, 2, 2), name="series", t_spacing=2.0)
    plan = resolve_native_unet_plan(
        raw.shape[1:],
        "YX",
        model,
        {"in_channels": 1, "out_channels": 2},
        patch=patch,
        patch_halo=halo,
        device="cpu",
        log_plan=False,
    )
    unit = unet_streaming_device_working_set(plan, device="cpu", batch_size=1).bytes
    monkeypatch.setenv(DEVICE_BUDGET_ENV_VAR, str(unit * 2))
    monkeypatch.setenv("PANSEG_STREAMING_BUDGET_BYTES", str(10**9))

    gate_activity = {"active": 0, "max": 0}
    lock = threading.Lock()
    for name in ("_predict_patch_body", "_stats_body"):
        original = getattr(streaming_module, name)

        def wrapped(*args, _original=original, **kwargs):
            with lock:
                gate_activity["active"] += 1
                gate_activity["max"] = max(
                    gate_activity["max"], gate_activity["active"]
                )
            try:
                time.sleep(0.0005)
                return _original(*args, **kwargs)
            finally:
                with lock:
                    gate_activity["active"] -= 1

        monkeypatch.setattr(streaming_module, name, wrapped)

    forward_shapes = []
    original_forward = UNet2D.forward

    def recording_forward(self, x):
        forward_shapes.append(int(x.shape[0]))
        return original_forward(self, x)

    monkeypatch.setattr(UNet2D, "forward", recording_forward)
    checked_batches = []
    original_check = streaming_module._check_device_batch

    def recording_check(*args, **kwargs):
        checked_batches.append(int(args[6]))
        return original_check(*args, **kwargs)

    monkeypatch.setattr(streaming_module, "_check_device_batch", recording_check)
    tracker = _Tracker()
    with streaming_mode(True):
        results = unet_prediction_task(
            image=image,
            model_name=None,
            model_id=None,
            patch=patch,
            patch_halo=halo,
            single_batch_mode=False,
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
            _tracker=tracker,
        )
    assert source.request_count == 0
    assert tracker.total == 2 and tracker.progress == 0
    assert forward_shapes == []
    forward_shapes.clear()
    checked_batches.clear()
    monkeypatch.setenv(DEVICE_BUDGET_ENV_VAR, str(unit))
    computed = dask.compute(*(result.lazy_data for result in results))
    eager = unet_prediction_task(
        image=image.derive_new(raw, name="eager_series"),
        model_name=None,
        model_id=None,
        patch=patch,
        patch_halo=halo,
        single_batch_mode=False,
        device="cpu",
        config_path=config,
        model_weights_path=weights,
        disable_tqdm=True,
    )
    for result, eager_result in zip(computed, eager):
        np.testing.assert_allclose(
            result, eager_result.get_data(), rtol=1e-5, atol=1e-5
        )
    assert forward_shapes
    assert max(forward_shapes) <= 1
    assert 2 in checked_batches and 1 in checked_batches
    assert tracker.progress == tracker.total == 2
    assert gate_activity["max"] == 1
    _bounded_requests(source, raw.shape)


def test_mid_group_retry_failure_clears_partial_cache(tmp_path, monkeypatch):
    torch.manual_seed(50)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    patch = (1, 2, 2)
    halo = (0, 1, 1)
    raw = np.random.default_rng(51).random((12, 12)).astype(np.float32)
    image, source = _lazy_image(raw, "YX", (4, 4))
    plan = resolve_native_unet_plan(
        raw.shape,
        "YX",
        model,
        {"in_channels": 1, "out_channels": 2},
        patch=patch,
        patch_halo=halo,
        device="cpu",
        log_plan=False,
    )
    unit = unet_streaming_device_working_set(plan, device="cpu", batch_size=1).bytes
    monkeypatch.setenv(DEVICE_BUDGET_ENV_VAR, str(unit * 2))
    monkeypatch.setenv("PANSEG_STREAMING_BUDGET_BYTES", str(10**9))

    live_results = []
    lock = threading.Lock()
    original_batch = streaming_module._predict_patch_batch_body
    original_forward = streaming_module.run_model_forward
    forward_calls = []
    fail_state = {"failed": False}

    def tracking_batch(*args, **kwargs):
        results = original_batch(*args, **kwargs)
        with lock:
            live_results.extend(weakref.ref(result) for result in results)
        return results

    def oom_second_batch(*args, **kwargs):
        tensor = args[1]
        batch = int(tensor.shape[0])
        forward_calls.append(batch)
        if batch > 1 and forward_calls.count(2) >= 2:
            fail_state["failed"] = True
            raise RuntimeError("CUDA out of memory")
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(streaming_module, "_predict_patch_batch_body", tracking_batch)
    monkeypatch.setattr(streaming_module, "run_model_forward", oom_second_batch)
    observed_live_at_retry = []
    original_attempt = streaming_module._evaluate_output_group_attempt

    def recording_attempt(*args, **kwargs):
        if fail_state["failed"] and int(args[-1]) == 1 and not observed_live_at_retry:
            gc.collect()
            with lock:
                observed_live_at_retry.append(
                    sum(ref() is not None for ref in live_results)
                )
        return original_attempt(*args, **kwargs)

    monkeypatch.setattr(
        streaming_module, "_evaluate_output_group_attempt", recording_attempt
    )
    tracker = _Tracker()
    with streaming_mode(True):
        lazy = unet_prediction_streaming(
            raw=image.lazy_data,
            input_layout="YX",
            model_name=None,
            model_id=None,
            patch=patch,
            patch_halo=halo,
            single_batch_mode=False,
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            tracker=tracker,
            disable_tqdm=True,
        )
    result = np.asarray(lazy[:, 0:1, 0:6, 0:6].compute())
    eager = unet_prediction(
        raw=raw,
        input_layout="YX",
        model_name=None,
        model_id=None,
        patch=patch,
        patch_halo=halo,
        device="cpu",
        config_path=config,
        model_weights_path=weights,
        disable_tqdm=True,
    )
    np.testing.assert_allclose(result, eager[:, 0:1, 0:6, 0:6], rtol=1e-5, atol=1e-5)
    assert 2 in forward_calls and 1 in forward_calls
    assert observed_live_at_retry == [0]
    assert tracker.total == 4
    assert tracker.progress == 1
    _bounded_requests(source, raw.shape)


def test_progress_coordinator_deduplicates_distinct_groups_and_frame_progress():
    tracker = _Tracker()
    coordinator = streaming_module._ProgressCoordinator(
        tracker, mode="timepoints", groups_per_frame=3, frame_count=2
    )
    coordinator.configure_total()
    assert tracker.total == 2
    coordinator.group_completed(0, ("g", 0))
    coordinator.group_completed(0, ("g", 0))
    assert tracker.progress == 0
    # Distinct groups out of order tick only once all are complete.
    coordinator.group_completed(0, ("g", 2))
    coordinator.group_completed(0, ("g", 1))
    assert tracker.progress == 1
    coordinator.group_completed(0, ("g", 0))
    coordinator.group_completed(0, ("g", 1))
    coordinator.group_completed(0, ("g", 2))
    assert tracker.progress == 1
    coordinator.group_completed(1, ("g", 2))
    coordinator.group_completed(1, ("g", 0))
    assert tracker.progress == 1
    coordinator.group_completed(1, ("g", 1))
    assert tracker.progress == 2
    coordinator.group_completed(1, ("unexpected", 0))
    assert tracker.progress == 2

    group_tracker = _Tracker()
    groups = streaming_module._ProgressCoordinator(
        group_tracker, mode="groups", groups_per_frame=2, frame_count=1
    )
    groups.configure_total()
    groups.group_completed(0, "a")
    groups.group_completed(0, "a")
    assert group_tracker.progress == 1
    groups.group_completed(0, "b")
    assert group_tracker.progress == 2
    groups.group_completed(0, "a")
    groups.group_completed(0, "b")
    groups.group_completed(0, "extra")
    assert group_tracker.progress == 2 == group_tracker.total


def test_progress_does_not_tick_early_on_recomputed_partial_group(
    tmp_path, monkeypatch
):
    torch.manual_seed(52)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(53).random((2, 12, 6)).astype(np.float32)
    image, source = _lazy_image(raw, "TYX", (1, 4, 4), name="series", t_spacing=1.0)
    tracker = _Tracker()
    with streaming_mode(True):
        results = unet_prediction_task(
            image=image,
            model_name=None,
            model_id=None,
            patch=(1, 2, 2),
            patch_halo=(0, 1, 1),
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
            _tracker=tracker,
        )
    assert tracker.total == 2 and tracker.progress == 0
    output = results[0].lazy_data
    # Recomputing the same partial group must not complete the timepoint.
    output[0, ..., 0:6, 0:6].compute()
    assert tracker.progress == 0
    output[0, ..., 0:6, 0:6].compute()
    assert tracker.progress == 0
    # Completing the other distinct group (out of order) ticks the frame once.
    output[0, ..., 6:12, :].compute()
    assert tracker.progress == 1
    output[0, ..., 0:6, 0:6].compute()
    assert tracker.progress == 1
    _bounded_requests(source, raw.shape)


def test_restacked_name_multi_parent_markers_do_not_cascade():
    class Parent:
        def __init__(self, name):
            self.name = name

    inputs = {"short": Parent("a"), "overlapping": Parent("a_t0x")}
    assert (
        workflow_handler_module._restacked_name("a_t0x_t0_out", inputs) == "a_t0x_out"
    )
    assert workflow_handler_module._restacked_name("a_t0_out", inputs) == "a_out"


def test_direct_timeseries_uses_bounded_executor_admission_and_release(
    tmp_path, monkeypatch
):
    torch.manual_seed(54)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(55).random((2, 4, 4)).astype(np.float32)
    image, source = _lazy_image(raw, "TYX", (1, 2, 2))
    instances = []
    base_executor = streaming_module.BoundedTimepointExecutor

    class RecordingExecutor(base_executor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.admitted = []
            self.released = []
            original_admit = self.admission_check
            original_release = self.release

            def recording_admit(index, frame_kwargs):
                self.admitted.append(index)
                if original_admit is not None:
                    return original_admit(index, frame_kwargs)
                return None

            def recording_release(result):
                self.released.append(type(result).__name__)
                if original_release is not None:
                    return original_release(result)
                return None

            self.admission_check = recording_admit
            self.release = recording_release
            instances.append(self)

    monkeypatch.setattr(streaming_module, "BoundedTimepointExecutor", RecordingExecutor)
    frame_calls = []
    active = 0
    max_active = 0
    lock = threading.Lock()
    original_build = streaming_module._build_frame_graph

    def recording_build(run, frame_raw, *, frame_index=0):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
            frame_calls.append(frame_index)
        try:
            return original_build(run, frame_raw, frame_index=frame_index)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(streaming_module, "_build_frame_graph", recording_build)
    tracker = _Tracker()
    with streaming_mode(True):
        lazy = unet_prediction_streaming(
            raw=image.lazy_data,
            input_layout="TYX",
            model_name=None,
            model_id=None,
            patch=(1, 2, 2),
            patch_halo=(0, 1, 1),
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            tracker=tracker,
            disable_tqdm=True,
        )
    assert len(instances) == 1
    executor = instances[0]
    assert executor.max_in_flight == 1
    assert executor.admitted == [0, 1]
    assert executor.released == ["list", "list"]
    assert frame_calls == [0, 1]
    assert max_active == 1
    assert source.request_count == 0
    assert tracker.total == 2 and tracker.progress == 0
    lazy.compute()
    assert tracker.progress == tracker.total == 2
    _bounded_requests(source, raw.shape)


def test_timeseries_admission_failure_does_not_leak_stale_frame_indices(
    tmp_path, monkeypatch
):
    torch.manual_seed(56)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(57).random((3, 4, 4)).astype(np.float32)
    image, source = _lazy_image(raw, "TYX", (1, 2, 2), name="series", t_spacing=1.0)
    build_indices = []
    original_build = streaming_module._build_frame_graph

    def recording_build(run, frame_raw, *, frame_index=0):
        build_indices.append(frame_index)
        return original_build(run, frame_raw, frame_index=frame_index)

    monkeypatch.setattr(streaming_module, "_build_frame_graph", recording_build)
    fail_state = {"armed": True}
    original_check = streaming_module.check_working_set

    def failing_check(task_name, working_set, *, context=None):
        if (
            fail_state["armed"]
            and context is not None
            and "admitted timepoint 1" in context
        ):
            fail_state["armed"] = False
            raise StreamingUnsupportedError(task_name, "admission failed")
        return original_check(task_name, working_set, context=context)

    monkeypatch.setattr(streaming_module, "check_working_set", failing_check)
    observations = []
    base_executor = streaming_module.BoundedTimepointExecutor

    class ObservingExecutor(base_executor):
        def run(self, frame_fn, kwargs, **run_kwargs):
            original_admission = self.admission_check
            attempts = []

            def recording_admission(index, frame_kwargs):
                attempts.append(index)
                try:
                    if original_admission is not None:
                        original_admission(index, frame_kwargs)
                finally:
                    # The admitted index must travel with the frame kwargs,
                    # including when the admission callback rejects the frame.
                    assert frame_kwargs.get("_frame_index") == index

            frame_indices = []

            def recording_frame_fn(**frame_kwargs):
                frame_indices.append(frame_kwargs["_frame_index"])
                return frame_fn(**frame_kwargs)

            self.admission_check = recording_admission
            try:
                outcome = super().run(recording_frame_fn, kwargs, **run_kwargs)
            finally:
                self.admission_check = original_admission
                observations.append(
                    {
                        "attempts": list(attempts),
                        "frame_indices": list(frame_indices),
                    }
                )
            return outcome

    monkeypatch.setattr(streaming_module, "BoundedTimepointExecutor", ObservingExecutor)
    kwargs = {
        "image": image,
        "model_name": None,
        "model_id": None,
        "patch": (1, 2, 2),
        "patch_halo": (0, 1, 1),
        "device": "cpu",
        "config_path": config,
        "model_weights_path": weights,
        "disable_tqdm": True,
    }
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError, match="admission failed"):
            unet_prediction_task(**kwargs)
    assert build_indices == [0]
    assert source.request_count == 0
    assert observations[-1] == {"attempts": [0, 1], "frame_indices": [0]}

    build_indices.clear()
    observations.clear()
    tracker = _Tracker()
    with streaming_mode(True):
        results = unet_prediction_task(**kwargs, _tracker=tracker)
    assert build_indices == [0, 1, 2]
    assert source.request_count == 0
    assert observations[-1] == {
        "attempts": [0, 1, 2],
        "frame_indices": [0, 1, 2],
    }

    direct_kwargs = {
        "raw": image.lazy_data,
        "input_layout": "TYX",
        "model_name": None,
        "model_id": None,
        "patch": (1, 2, 2),
        "patch_halo": (0, 1, 1),
        "device": "cpu",
        "config_path": config,
        "model_weights_path": weights,
        "disable_tqdm": True,
    }
    fail_state["armed"] = True
    build_indices.clear()
    observations.clear()
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError, match="admission failed"):
            unet_prediction_streaming(**direct_kwargs)
    assert build_indices == [0]
    assert source.request_count == 0
    assert observations[-1] == {"attempts": [0, 1], "frame_indices": [0]}

    build_indices.clear()
    observations.clear()
    with streaming_mode(True):
        direct = unet_prediction_streaming(**direct_kwargs)
    assert direct.shape == (3, 2, 1, 4, 4)
    assert build_indices == [0, 1, 2]
    assert source.request_count == 0
    assert observations[-1] == {
        "attempts": [0, 1, 2],
        "frame_indices": [0, 1, 2],
    }
    dask.compute(*(result.lazy_data for result in results))
    assert tracker.progress == tracker.total == 3
    assert np.asarray(direct.compute()).shape == (3, 2, 1, 4, 4)
    _bounded_requests(source, raw.shape)
