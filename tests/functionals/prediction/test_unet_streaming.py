"""Streaming native U-Net prediction: eager parity and structural bounds."""

import math
from pathlib import Path

import dask
import dask.array as da
import numpy as np
import pytest
import torch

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
from panseg.functionals.prediction import unet_prediction
from panseg.functionals.prediction.prediction import resolve_native_unet_plan
from panseg.functionals.prediction.streaming import unet_prediction_streaming
from panseg.functionals.prediction.utils.slice_builder import patch_starts
from panseg.functionals.training.model import (
    UNet2D,
    UNet2DProbabilities,
    UNet3D,
    UNet3DProbabilities,
)
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.prediction_tasks import biio_prediction_task, unet_prediction_task
from panseg.tasks.workflow_handler import workflow_handler
from tests.streaming.lazy_source import SliceLoggedSource


@pytest.fixture(autouse=True)
def _clean_dag():
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    yield
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)


MODEL_CONFIG = """model:
  name: {name}
  in_channels: {in_channels}
  out_channels: {out_channels}
  final_sigmoid: {final_sigmoid}
  layer_order: gcr
  f_maps: [8, 16]
  num_groups: 4
"""


def _write_model(tmp_path: Path, model, name: str, in_channels: int, out_channels: int):
    config = tmp_path / "config_train.yml"
    config.write_text(
        MODEL_CONFIG.format(
            name=name,
            in_channels=in_channels,
            out_channels=out_channels,
            final_sigmoid=str(getattr(model, "final_sigmoid", True)).lower(),
        )
    )
    weights = tmp_path / "weights.pytorch"
    torch.save(model.state_dict(), weights)
    return config, weights


def _lazy_image(
    raw: np.ndarray,
    layout: str,
    chunks: tuple[int, ...],
    *,
    name: str = "image",
    voxel_size: tuple[float, float, float] = (2.0, 3.0, 4.0),
) -> tuple[PanSegImage, SliceLoggedSource]:
    source = SliceLoggedSource(raw)
    voxel = VoxelSize(voxels_size=voxel_size, unit="um")
    properties = ImageProperties(
        name=name,
        semantic_type=SemanticType.RAW,
        voxel_size=voxel,
        image_layout=ImageLayout(layout),
        original_voxel_size=voxel,
    )
    return PanSegImage(source.to_dask(chunks=chunks), properties), source


def _scaled_channels(raw: np.ndarray) -> np.ndarray:
    """Give input channels clearly different normalization statistics."""
    scales = np.linspace(1.5, 4.5, raw.shape[0], dtype=np.float32)
    return raw * scales.reshape((-1,) + (1,) * (raw.ndim - 1))


def _region_volume(region: tuple[slice, ...]) -> int:
    return math.prod(max(0, entry.stop - entry.start) for entry in region)


def _assert_bounded_requests(source: SliceLoggedSource, shape: tuple[int, ...]) -> None:
    assert source.request_count > 0
    full_volume = math.prod(shape)
    for region in source.requests:
        assert len(region) == len(shape)
        for entry, extent in zip(region, shape):
            assert entry.step in (None, 1)
            assert 0 <= entry.start <= entry.stop <= extent
        # Every read is a bounded source tile, never a whole-input read.
        assert _region_volume(region) < full_volume


@pytest.mark.parametrize(
    (
        "model_name",
        "model_factory",
        "in_channels",
        "out_channels",
        "layout",
        "raw_shape",
        "patch",
        "halo",
    ),
    [
        (
            "UNet2D",
            lambda: UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4),
            1,
            2,
            "YX",
            (17, 19),
            (1, 8, 8),
            (0, 2, 2),
        ),
        (
            "UNet3D",
            lambda: UNet3D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4),
            1,
            2,
            "ZYX",
            (11, 17, 19),
            (4, 8, 8),
            (1, 2, 2),
        ),
        (
            "UNet3D",
            lambda: UNet3D(2, 3, final_sigmoid=True, f_maps=[8, 16], num_groups=4),
            2,
            3,
            "CZYX",
            (2, 7, 17, 19),
            (4, 8, 8),
            (1, 2, 2),
        ),
        (
            "UNet2D",
            lambda: UNet2D(2, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4),
            2,
            2,
            "CYX",
            (2, 17, 19),
            (1, 8, 8),
            (0, 2, 2),
        ),
        (
            "UNet3DProbabilities",
            lambda: UNet3DProbabilities(
                1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4
            ),
            1,
            2,
            "ZYX",
            (8, 13, 15),
            (4, 8, 8),
            (1, 2, 2),
        ),
        (
            "UNet2DProbabilities",
            lambda: UNet2DProbabilities(
                1, 1, final_sigmoid=True, f_maps=[8, 16], num_groups=4
            ),
            1,
            1,
            "YX",
            (13, 15),
            (1, 8, 8),
            (0, 2, 2),
        ),
    ],
    ids=[
        "2d-yx-sigmoid",
        "3d-zyx-off-grid-flush",
        "3d-czyx-global-input-stats",
        "2d-cyx-global-input-stats",
        "3d-probabilities-activation",
        "2d-probabilities-activation",
    ],
)
def test_streaming_matches_eager_at_fixed_plan(
    tmp_path,
    model_name,
    model_factory,
    in_channels,
    out_channels,
    layout,
    raw_shape,
    patch,
    halo,
):
    torch.manual_seed(7)
    model = model_factory()
    config, weights = _write_model(
        tmp_path, model, model_name, in_channels, out_channels
    )

    raw = np.random.default_rng(11).random(raw_shape).astype(np.float32)
    if "C" in layout:
        raw = _scaled_channels(raw)
    chunks = tuple(max(1, extent // 3) for extent in raw_shape)

    eager = unet_prediction(
        raw=raw,
        input_layout=layout,
        model_name=None,
        model_id=None,
        patch=patch,
        patch_halo=halo,
        device="cpu",
        config_path=config,
        model_weights_path=weights,
        disable_tqdm=True,
    )

    image, source = _lazy_image(raw, layout, chunks)
    with streaming_mode(True):
        lazy = unet_prediction_streaming(
            raw=image.lazy_data,
            input_layout=layout,
            model_name=None,
            model_id=None,
            patch=patch,
            patch_halo=halo,
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
        )

    assert isinstance(lazy, da.Array)
    assert source.request_count == 0
    result = np.asarray(lazy.compute())
    assert result.shape == eager.shape
    assert result.dtype == eager.dtype == np.float32
    np.testing.assert_allclose(result, eager, rtol=1e-5, atol=1e-5)
    _assert_bounded_requests(source, raw_shape)


def test_streaming_task_output_is_lazy_and_preserves_metadata(tmp_path):
    torch.manual_seed(3)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(4).random((12, 20, 20)).astype(np.float32)
    image, source = _lazy_image(
        raw,
        "ZYX",
        (1, 5, 5),
        name="demo",
        voxel_size=(0.5, 0.25, 0.125),
    )

    with streaming_mode(True):
        results = unet_prediction_task(
            image=image,
            model_name=None,
            model_id=None,
            patch=(1, 8, 8),
            patch_halo=(0, 2, 2),
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
        )

    assert source.request_count == 0
    assert len(results) == 2
    eager_results = unet_prediction_task(
        image=image.derive_new(raw, name="eager_demo"),
        model_name=None,
        model_id=None,
        patch=(1, 8, 8),
        patch_halo=(0, 2, 2),
        device="cpu",
        config_path=config,
        model_weights_path=weights,
        disable_tqdm=True,
    )

    for index, image_result in enumerate(results):
        assert image_result.is_lazy
        assert isinstance(image_result.lazy_data, da.Array)
        assert image_result.dtype == np.float32
        assert image_result.shape == raw.shape
        assert image_result.name == f"demo__prediction_{index}"
        assert image_result.semantic_type == SemanticType.PREDICTION
        assert image_result.image_layout == ImageLayout.ZYX
        assert image_result.voxel_size == image.voxel_size
        assert image_result.original_voxel_size == image.original_voxel_size
        assert image_result.scale == image.scale
        with pytest.raises(ValueError, match="lazy"):
            image_result.get_data()
        eager_result = eager_results[index]
        assert eager_result.name == f"eager_demo__prediction_{index}"
        assert image_result.image_layout == eager_result.image_layout
        assert image_result.semantic_type == eager_result.semantic_type
        assert image_result.voxel_size == eager_result.voxel_size
        assert image_result.scale == eager_result.scale
        np.testing.assert_allclose(
            image_result.lazy_data.compute(),
            eager_result.get_data(),
            rtol=1e-5,
            atol=1e-5,
        )


def test_streaming_shares_patch_forwards_across_channels_and_blocks(
    tmp_path, monkeypatch
):
    torch.manual_seed(5)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(6).random((8, 17, 19)).astype(np.float32)
    image, source = _lazy_image(raw, "ZYX", (2, 5, 6))
    patch = (1, 8, 8)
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
    expected_forwards = len(patch_starts(plan.domain_shape, plan.patch, plan.stride))

    calls = []
    original_forward = UNet2D.forward

    def counting_forward(self, x):
        calls.append(tuple(x.shape))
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

    assert source.request_count == 0
    assert calls == []
    # Computing all channel outputs together shares each patch forward, and
    # overlapping output-block groups share boundary patch results.
    computed = dask.compute(*(result.lazy_data for result in results))
    assert len(computed) == 2
    assert len(calls) == expected_forwards
    assert source.request_count > 0
    _assert_bounded_requests(source, raw.shape)


def test_streaming_working_unit_is_fixed_and_refuses_before_reads(
    tmp_path, low_budget, monkeypatch
):
    torch.manual_seed(8)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    patch = (1, 8, 8)
    halo = (0, 2, 2)

    capability = workflow_handler.func_registry.get_streaming_capability(
        "unet_prediction_task"
    )
    assert capability is not None
    assert capability.axes == frozenset({"YX", "ZYX"})

    def working_set_for(layout: str, shape: tuple[int, ...]):
        raw = np.zeros(shape, dtype=np.float32)
        image, _ = _lazy_image(raw, layout, tuple(max(1, n // 2) for n in shape))
        return capability.check(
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

    small = working_set_for("ZYX", (8, 17, 19))
    large = working_set_for("ZYX", (24, 17, 19))
    assert small.total_bytes == large.total_bytes
    assert small.components() == large.components()
    assert small.total_bytes > 0

    raw = np.random.default_rng(9).random((8, 17, 19)).astype(np.float32)
    image, source = _lazy_image(raw, "ZYX", (2, 5, 6))
    low_budget(small.total_bytes - 1)

    body_calls = []

    def forbidden_body(*args, **kwargs):
        body_calls.append("body")
        raise AssertionError("task body ran after streaming refusal")

    monkeypatch.setattr(
        "panseg.tasks.prediction_tasks.unet_prediction_streaming", forbidden_body
    )
    monkeypatch.setattr(
        "panseg.functionals.prediction.streaming.load_native_unet_weights",
        forbidden_body,
    )

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as gui_exc:
            unet_prediction_task(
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
        assert gui_exc.value.task_name == "unet_prediction_task"
        assert gui_exc.value.reason
        registered = workflow_handler.func_registry.get_func("unet_prediction_task")
        with pytest.raises(StreamingUnsupportedError):
            registered(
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
    assert body_calls == []
    assert source.request_count == 0


def test_dispatch_refuses_timeseries_and_biio_before_reads(tmp_path):
    torch.manual_seed(10)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)

    series_raw = np.random.default_rng(12).random((2, 4, 8, 8)).astype(np.float32)
    series, series_source = _lazy_image(series_raw, "TZYX", (1, 2, 4, 4))
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            unet_prediction_task(
                image=series,
                model_name=None,
                model_id=None,
                patch=(1, 8, 8),
                patch_halo=(0, 2, 2),
                device="cpu",
                config_path=config,
                model_weights_path=weights,
            )
        assert exc_info.value.task_name == "unet_prediction_task"
        assert exc_info.value.reason
    assert series_source.request_count == 0

    layout_raw = np.random.default_rng(14).random((2, 8, 8)).astype(np.float32)
    layout_image, layout_source = _lazy_image(layout_raw, "CYX", (1, 4, 4))
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            unet_prediction_task(
                image=layout_image,
                model_name=None,
                model_id=None,
                patch=(1, 8, 8),
                patch_halo=(0, 2, 2),
                device="cpu",
                config_path=config,
                model_weights_path=weights,
            )
        assert exc_info.value.task_name == "unet_prediction_task"
        assert exc_info.value.reason
    assert layout_source.request_count == 0

    raw = np.random.default_rng(13).random((8, 8)).astype(np.float32)
    biio_image, biio_source = _lazy_image(raw, "YX", (4, 4))
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            biio_prediction_task(
                image=biio_image,
                model_id="offline-not-a-real-model",
                device="cpu",
            )
        assert exc_info.value.task_name == "biio_prediction_task"
        assert exc_info.value.reason
    assert biio_source.request_count == 0
