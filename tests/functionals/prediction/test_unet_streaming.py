"""Streaming native U-Net prediction: eager parity and structural bounds."""

import math
import threading
import time
import weakref
from pathlib import Path

import dask
import dask.array as da
import numpy as np
import pytest
import torch

import panseg.core.zoo as zoo_module
import panseg.functionals.prediction.streaming as streaming_module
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
from panseg.functionals.model_geometry import ModelGeometry, model_geometry
from panseg.functionals.prediction import unet_prediction
from panseg.functionals.prediction.prediction import (
    resolve_native_unet_plan,
    resolve_native_unet_plan_from_metadata,
)
from panseg.functionals.prediction.streaming import (
    check_unet_prediction_streaming,
    unet_prediction_streaming,
    unet_streaming_working_set,
)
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
  f_maps: {f_maps}
  num_groups: 4
"""


def _write_config(
    config: Path,
    name: str,
    in_channels: int,
    out_channels: int,
    *,
    f_maps: tuple[int, ...] = (8, 16),
    final_sigmoid: bool = True,
) -> Path:
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        MODEL_CONFIG.format(
            name=name,
            in_channels=in_channels,
            out_channels=out_channels,
            final_sigmoid=str(final_sigmoid).lower(),
            f_maps=list(f_maps),
        )
    )
    return config


def _write_model(
    tmp_path: Path,
    model,
    name: str,
    in_channels: int,
    out_channels: int,
    *,
    f_maps: tuple[int, ...] = (8, 16),
):
    config = _write_config(
        tmp_path / "config_train.yml",
        name,
        in_channels,
        out_channels,
        f_maps=f_maps,
        final_sigmoid=getattr(model, "final_sigmoid", True),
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
        # Fixed chunk shapes keep the source-chunk term of the working unit
        # independent of extent while the output extent grows.
        image, _ = _lazy_image(raw, layout, (2, 5, 6))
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


def _forbid(monkeypatch, target: str, label: str, calls: list[str]) -> None:
    def _raise(*args, **kwargs):
        calls.append(label)
        raise AssertionError(f"{label} must not be called")

    monkeypatch.setattr(target, _raise)


def test_dispatch_allows_timeseries_and_refuses_biio_before_reads(tmp_path):
    torch.manual_seed(10)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)

    series_raw = np.random.default_rng(12).random((2, 4, 8, 8)).astype(np.float32)
    series, series_source = _lazy_image(series_raw, "TZYX", (1, 2, 4, 4))
    with streaming_mode(True):
        series_results = unet_prediction_task(
            image=series,
            model_name=None,
            model_id=None,
            patch=(1, 8, 8),
            patch_halo=(0, 2, 2),
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
        )
    assert series_source.request_count == 0
    assert len(series_results) == 2
    assert all(result.is_lazy for result in series_results)
    assert all(result.image_layout == ImageLayout.TZYX for result in series_results)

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


def test_dispatch_refuses_unsupported_layout_before_reads(tmp_path):
    torch.manual_seed(10)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    # ZCYX passes the spatial-axis projection check, then must be refused by
    # the explicit supported-layout check. PanSegImage auto-converts ZCYX on
    # construction, so stamp the legacy layout back onto the metadata.
    raw = np.random.default_rng(14).random((2, 8, 8, 8)).astype(np.float32)
    image, source = _lazy_image(raw, "CZYX", (1, 2, 4, 4))
    image._properties.image_layout = ImageLayout.ZCYX
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            unet_prediction_task(
                image=image,
                model_name=None,
                model_id=None,
                patch=(1, 8, 8),
                patch_halo=(0, 2, 2),
                device="cpu",
                config_path=config,
                model_weights_path=weights,
            )
        assert exc_info.value.task_name == "unet_prediction_task"
        assert "unsupported image layout" in exc_info.value.reason
        assert "ZCYX" in exc_info.value.reason
    assert source.request_count == 0


@pytest.mark.parametrize(
    ("model_kind", "in_channels", "layout", "raw_shape", "patch"),
    [
        ("2d", 1, "CYX", (2, 16, 16), (1, 8, 8)),
        ("2d", 2, "YX", (16, 16), (1, 8, 8)),
        ("3d", 2, "CYX", (1, 8, 8), (4, 8, 8)),
        ("3d", 2, "ZYX", (4, 8, 8), (4, 8, 8)),
    ],
)
def test_dispatch_refuses_channel_mismatch_before_reads(
    tmp_path,
    monkeypatch,
    model_kind,
    in_channels,
    layout,
    raw_shape,
    patch,
):
    torch.manual_seed(11)
    if model_kind == "2d":
        model = UNet2D(in_channels, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
        model_name = "UNet2D"
        halo = (0, 2, 2)
    else:
        model = UNet3D(in_channels, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
        model_name = "UNet3D"
        halo = (1, 2, 2)
    config, weights = _write_model(tmp_path, model, model_name, in_channels, 2)
    raw = np.random.default_rng(15).random(raw_shape).astype(np.float32)
    chunks = tuple(max(1, extent // 2) for extent in raw_shape)
    image, source = _lazy_image(raw, layout, chunks)
    calls: list[str] = []
    _forbid(
        monkeypatch,
        "panseg.core.zoo.ModelZoo.create_model_from_config",
        "create_model",
        calls,
    )
    monkeypatch.setattr(
        "panseg.functionals.prediction.streaming.load_native_unet_weights",
        lambda *args, **kwargs: calls.append("load_weights"),
    )

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            unet_prediction_task(
                image=image,
                model_name=None,
                model_id=None,
                patch=patch,
                patch_halo=halo,
                device="cpu",
                config_path=config,
                model_weights_path=weights,
            )
        assert exc_info.value.task_name == "unet_prediction_task"
        assert "channel" in exc_info.value.reason
    assert source.request_count == 0
    assert calls == []


def test_capability_check_is_metadata_only_config_path(tmp_path, monkeypatch):
    torch.manual_seed(16)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(17).random((8, 17, 19)).astype(np.float32)
    image, source = _lazy_image(raw, "ZYX", (2, 5, 6))

    calls: list[str] = []
    for target, label in (
        (
            "panseg.core.zoo.ModelZoo.get_model_by_config_path",
            "get_model_by_config_path",
        ),
        ("panseg.core.zoo.ModelZoo.get_model_by_name", "get_model_by_name"),
        ("panseg.core.zoo.ModelZoo.get_model_by_id", "get_model_by_id"),
        ("panseg.core.zoo.ModelZoo._create_model_by_config", "_create_model_by_config"),
        (
            "panseg.core.zoo.ModelZoo.create_model_from_config",
            "create_model_from_config",
        ),
        (
            "panseg.functionals.prediction.prediction.find_feasible_patch_and_halo_shapes",
            "find_feasible_patch_and_halo_shapes",
        ),
        (
            "panseg.functionals.prediction.utils.size_finder.probe_max_patch_shape",
            "probe_max_patch_shape",
        ),
        (
            "panseg.functionals.prediction.utils.size_finder.will_CUDA_OOM",
            "will_CUDA_OOM",
        ),
        (
            "panseg.functionals.prediction.streaming.load_native_unet_weights",
            "load_native_unet_weights",
        ),
    ):
        _forbid(monkeypatch, target, label, calls)
    monkeypatch.setattr(
        UNet2D, "__init__", lambda *args, **kwargs: calls.append("UNet2D.__init__")
    )
    monkeypatch.setattr(
        UNet3D, "__init__", lambda *args, **kwargs: calls.append("UNet3D.__init__")
    )

    working_set = check_unet_prediction_streaming(
        {
            "image": image,
            "model_name": None,
            "model_id": None,
            "config_path": config,
            "model_weights_path": weights,
            "patch": (1, 8, 8),
            "patch_halo": (0, 2, 2),
            "device": "cuda",
        }
    )
    assert working_set is not None
    assert working_set.total_bytes > 0
    assert calls == []
    assert source.request_count == 0


def test_capability_check_is_metadata_only_model_name(tmp_path, monkeypatch):
    torch.manual_seed(18)
    model = UNet3D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    zoo_root = tmp_path / "zoo_models"
    _write_config(
        zoo_root / "zoo_model" / "config_train.yml",
        "UNet3D",
        1,
        2,
    )
    monkeypatch.setattr(zoo_module, "PATH_PANSEG_MODELS", zoo_root)
    raw = np.random.default_rng(19).random((8, 17, 19)).astype(np.float32)
    image, source = _lazy_image(raw, "ZYX", (2, 5, 6))

    calls: list[str] = []
    for target, label in (
        ("panseg.core.zoo.ModelZoo.get_model_by_name", "get_model_by_name"),
        ("panseg.core.zoo.ModelZoo.check_models", "check_models"),
        ("panseg.core.zoo.ModelZoo._download_model_files", "_download_model_files"),
        ("panseg.core.zoo.ModelZoo._create_model_by_config", "_create_model_by_config"),
        (
            "panseg.core.zoo.ModelZoo.create_model_from_config",
            "create_model_from_config",
        ),
        (
            "panseg.functionals.prediction.utils.size_finder.probe_max_patch_shape",
            "probe_max_patch_shape",
        ),
        (
            "panseg.functionals.prediction.utils.size_finder.will_CUDA_OOM",
            "will_CUDA_OOM",
        ),
        (
            "panseg.functionals.prediction.streaming.load_native_unet_weights",
            "load_native_unet_weights",
        ),
    ):
        _forbid(monkeypatch, target, label, calls)
    monkeypatch.setattr(
        UNet3D, "__init__", lambda *args, **kwargs: calls.append("UNet3D.__init__")
    )

    working_set = check_unet_prediction_streaming(
        {
            "image": image,
            "model_name": "zoo_model",
            "model_id": None,
            "config_path": None,
            "model_weights_path": None,
            "patch": (4, 8, 8),
            "patch_halo": (1, 2, 2),
            "device": "cpu",
        }
    )
    assert working_set is not None
    assert working_set.total_bytes > 0
    assert calls == []
    assert source.request_count == 0


def test_capability_check_auto_patch_cpu_is_metadata_only(
    tmp_path, monkeypatch, low_budget
):
    torch.manual_seed(20)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(21).random((17, 19)).astype(np.float32)
    image, source = _lazy_image(raw, "YX", (5, 6))

    calls: list[str] = []
    for target, label in (
        (
            "panseg.functionals.prediction.utils.size_finder.probe_max_patch_shape",
            "probe_max_patch_shape",
        ),
        (
            "panseg.functionals.prediction.utils.size_finder.will_CUDA_OOM",
            "will_CUDA_OOM",
        ),
        (
            "panseg.core.zoo.ModelZoo.create_model_from_config",
            "create_model_from_config",
        ),
        (
            "panseg.functionals.prediction.streaming.load_native_unet_weights",
            "load_native_unet_weights",
        ),
    ):
        _forbid(monkeypatch, target, label, calls)
    monkeypatch.setattr(
        UNet2D, "__init__", lambda *args, **kwargs: calls.append("UNet2D.__init__")
    )

    kwargs = {
        "image": image,
        "model_name": None,
        "model_id": None,
        "config_path": config,
        "model_weights_path": weights,
        "patch": None,
        "patch_halo": None,
        "device": "cpu",
    }
    working_set = check_unet_prediction_streaming(kwargs)
    assert working_set is not None
    assert working_set.total_bytes > 0
    assert calls == []
    assert source.request_count == 0

    monkeypatch.setattr(
        "panseg.tasks.prediction_tasks.unet_prediction_streaming",
        lambda *args, **kwargs: calls.append("task body"),
    )
    low_budget(working_set.total_bytes - 1)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError):
            unet_prediction_task(
                image=image,
                model_name=None,
                model_id=None,
                device="cpu",
                config_path=config,
                model_weights_path=weights,
            )
    assert calls == []
    assert source.request_count == 0


@pytest.mark.parametrize("model_source", ["config_path", "model_name"])
def test_over_budget_refusal_before_model_or_weights_and_zero_reads(
    tmp_path, monkeypatch, low_budget, model_source
):
    torch.manual_seed(22)
    model = UNet3D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    weights = tmp_path / "weights.pytorch"
    if model_source == "config_path":
        config = _write_config(
            tmp_path / "configs" / "config_train.yml", "UNet3D", 1, 2
        )
        torch.save(model.state_dict(), weights)
        model_kwargs = {
            "model_name": None,
            "model_id": None,
            "config_path": config,
            "model_weights_path": weights,
        }
    else:
        zoo_root = tmp_path / "zoo_models"
        _write_config(zoo_root / "zoo_model" / "config_train.yml", "UNet3D", 1, 2)
        monkeypatch.setattr(zoo_module, "PATH_PANSEG_MODELS", zoo_root)
        model_kwargs = {
            "model_name": "zoo_model",
            "model_id": None,
            "config_path": None,
            "model_weights_path": None,
        }
    raw = np.random.default_rng(23).random((8, 17, 19)).astype(np.float32)
    image, source = _lazy_image(raw, "ZYX", (2, 5, 6))

    calls: list[str] = []
    for target, label in (
        (
            "panseg.core.zoo.ModelZoo.create_model_from_config",
            "create_model_from_config",
        ),
        ("panseg.core.zoo.ModelZoo._create_model_by_config", "_create_model_by_config"),
        ("panseg.core.zoo.ModelZoo.check_models", "check_models"),
        ("panseg.core.zoo.ModelZoo.ensure_model_weights", "ensure_model_weights"),
        (
            "panseg.functionals.prediction.streaming.load_native_unet_weights",
            "load_native_unet_weights",
        ),
        (
            "panseg.functionals.prediction.prediction.load_native_unet_weights",
            "load_native_unet_weights_prediction",
        ),
    ):
        _forbid(monkeypatch, target, label, calls)
    monkeypatch.setattr(
        UNet3D, "__init__", lambda *args, **kwargs: calls.append("UNet3D.__init__")
    )
    monkeypatch.setattr(
        "panseg.tasks.prediction_tasks.unet_prediction_streaming",
        lambda *args, **kwargs: calls.append("task body"),
    )

    kwargs = {
        "image": image,
        **model_kwargs,
        "patch": (4, 8, 8),
        "patch_halo": (1, 2, 2),
        "device": "cpu",
    }
    working_set = check_unet_prediction_streaming(kwargs)
    assert working_set is not None
    low_budget(working_set.total_bytes - 1)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            unet_prediction_task(**kwargs)
        assert exc_info.value.task_name == "unet_prediction_task"
        assert "host memory budget" in exc_info.value.reason
    assert calls == []
    assert source.request_count == 0


def test_model_id_metadata_check_is_metadata_only_and_refuses_before_weights(
    tmp_path, monkeypatch, low_budget, mock_biio_package
):
    raw = np.random.default_rng(24).random((4, 8, 8)).astype(np.float32)
    image, source = _lazy_image(raw, "ZYX", (2, 4, 4))

    calls: list[str] = []
    for target, label in (
        ("panseg.core.zoo.ModelZoo.get_model_by_id", "get_model_by_id"),
        ("panseg.core.zoo.ModelZoo._create_model_by_config", "_create_model_by_config"),
        (
            "panseg.core.zoo.ModelZoo.create_model_from_config",
            "create_model_from_config",
        ),
        ("panseg.core.zoo.ModelZoo.bioimageio_weights_reader", "weights_reader"),
        ("panseg.core.zoo.download", "download"),
        (
            "panseg.functionals.prediction.streaming.load_native_unet_weights",
            "load_native_unet_weights",
        ),
        (
            "panseg.functionals.prediction.utils.size_finder.probe_max_patch_shape",
            "probe_max_patch_shape",
        ),
    ):
        _forbid(monkeypatch, target, label, calls)
    monkeypatch.setattr(
        UNet3D, "__init__", lambda *args, **kwargs: calls.append("UNet3D.__init__")
    )

    kwargs = {
        "image": image,
        "model_name": None,
        "model_id": str(mock_biio_package),
        "config_path": None,
        "model_weights_path": None,
        "patch": (2, 8, 8),
        "patch_halo": (0, 2, 2),
        "device": "cpu",
    }
    working_set = check_unet_prediction_streaming(kwargs)
    assert working_set is not None
    assert working_set.total_bytes > 0
    assert calls == []
    assert source.request_count == 0

    monkeypatch.setattr(
        "panseg.tasks.prediction_tasks.unet_prediction_streaming",
        lambda *args, **kwargs: calls.append("task body"),
    )
    low_budget(working_set.total_bytes - 1)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError):
            unet_prediction_task(**kwargs)
    assert calls == []
    assert source.request_count == 0


def test_capability_check_model_name_without_local_config_defers_without_fetch(
    tmp_path, monkeypatch
):
    zoo_root = tmp_path / "empty_zoo"
    monkeypatch.setattr(zoo_module, "PATH_PANSEG_MODELS", zoo_root)
    raw = np.random.default_rng(25).random((8, 8, 8)).astype(np.float32)
    image, source = _lazy_image(raw, "ZYX", (2, 4, 4))
    calls: list[str] = []
    for target, label in (
        ("panseg.core.zoo.ModelZoo.get_model_by_name", "get_model_by_name"),
        ("panseg.core.zoo.ModelZoo.check_models", "check_models"),
        ("panseg.core.zoo.ModelZoo._download_model_files", "_download_model_files"),
        ("panseg.core.zoo.ModelZoo.create_model_from_config", "create_model"),
        (
            "panseg.functionals.prediction.utils.size_finder.probe_max_patch_shape",
            "probe_max_patch_shape",
        ),
    ):
        _forbid(monkeypatch, target, label, calls)
    working_set = check_unet_prediction_streaming(
        {
            "image": image,
            "model_name": "not_local",
            "model_id": None,
            "config_path": None,
            "model_weights_path": None,
            "patch": (2, 4, 4),
            "patch_halo": (0, 1, 1),
            "device": "cpu",
        }
    )
    assert working_set is None
    assert calls == []
    assert source.request_count == 0


def test_streaming_function_refuses_over_budget_before_model(
    tmp_path, monkeypatch, low_budget
):
    torch.manual_seed(25)
    model = UNet3D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet3D", 1, 2)
    raw = np.random.default_rng(26).random((8, 17, 19)).astype(np.float32)
    image, source = _lazy_image(raw, "ZYX", (2, 5, 6))
    patch = (4, 8, 8)
    halo = (1, 2, 2)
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
    calls: list[str] = []
    for target, label in (
        ("panseg.core.zoo.ModelZoo.create_model_from_config", "create_model"),
        ("panseg.core.zoo.ModelZoo._create_model_by_config", "_create_model"),
        (
            "panseg.functionals.prediction.streaming.load_native_unet_weights",
            "load_weights",
        ),
    ):
        _forbid(monkeypatch, target, label, calls)
    monkeypatch.setattr(
        UNet3D, "__init__", lambda *args, **kwargs: calls.append("UNet3D.__init__")
    )
    low_budget(working_set.total_bytes - 1)
    with streaming_mode(True), pytest.raises(StreamingUnsupportedError):
        unet_prediction_streaming(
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
    assert calls == []
    assert source.request_count == 0


def test_metadata_geometry_matches_instantiated_model_geometry():
    cases = [
        ("UNet2D", UNet2D, [8, 16]),
        ("UNet2D", UNet2D, [8, 16, 32]),
        ("UNet3D", UNet3D, [8, 16]),
        ("UNet3D", UNet3D, [8, 16, 32]),
        ("UNet2DProbabilities", UNet2DProbabilities, [8, 16]),
        ("UNet3DProbabilities", UNet3DProbabilities, [8, 16]),
    ]
    for name, model_class, f_maps in cases:
        model = model_class(
            in_channels=1,
            out_channels=2,
            final_sigmoid=True,
            f_maps=f_maps,
            num_groups=4,
        )
        config = {"name": name, "f_maps": f_maps, "in_channels": 1, "out_channels": 2}
        assert ModelGeometry.from_unet_config(config) == model_geometry(model)


def test_remote_model_id_capability_defers_without_network(monkeypatch):
    calls: list[str] = []
    _forbid(
        monkeypatch,
        "panseg.core.zoo.ModelZoo.load_bioimageio_model_description",
        "load_description",
        calls,
    )
    raw = np.random.default_rng(25).random((4, 8, 8)).astype(np.float32)
    image, source = _lazy_image(raw, "ZYX", (2, 4, 4))
    working_set = check_unet_prediction_streaming(
        {
            "image": image,
            "model_name": None,
            "model_id": "efficient-chipmunk",
            "config_path": None,
            "model_weights_path": None,
            "patch": (2, 4, 4),
            "patch_halo": (0, 1, 1),
            "device": "cpu",
        }
    )
    assert working_set is None
    assert calls == []
    assert source.request_count == 0


def test_auto_patch_cpu_matches_eager_without_device_probe(tmp_path, monkeypatch):
    torch.manual_seed(26)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(27).random((17, 19)).astype(np.float32)

    eager = unet_prediction(
        raw=raw,
        input_layout="YX",
        model_name=None,
        model_id=None,
        patch=None,
        patch_halo=None,
        device="cpu",
        config_path=config,
        model_weights_path=weights,
        disable_tqdm=True,
    )
    plan = resolve_native_unet_plan(
        raw.shape,
        "YX",
        model,
        {"in_channels": 1, "out_channels": 2},
        patch=None,
        patch_halo=None,
        device="cpu",
        log_plan=False,
    )
    image, source = _lazy_image(raw, "YX", (5, 6))
    working_set = check_unet_prediction_streaming(
        {
            "image": image,
            "model_name": None,
            "model_id": None,
            "config_path": config,
            "model_weights_path": weights,
            "patch": None,
            "patch_halo": None,
            "device": "cpu",
        }
    )
    assert working_set is not None
    source_chunk = streaming_module._source_chunk_metadata(image.lazy_data, "YX", plan)
    assert (
        working_set.total_bytes
        == unet_streaming_working_set(plan, source_chunk=source_chunk).total_bytes
    )

    calls: list[str] = []
    for target, label in (
        (
            "panseg.functionals.prediction.utils.size_finder.probe_max_patch_shape",
            "probe_max_patch_shape",
        ),
        (
            "panseg.functionals.prediction.utils.size_finder.will_CUDA_OOM",
            "will_CUDA_OOM",
        ),
    ):
        _forbid(monkeypatch, target, label, calls)

    with streaming_mode(True):
        lazy = unet_prediction_streaming(
            raw=image.lazy_data,
            input_layout="YX",
            model_name=None,
            model_id=None,
            patch=None,
            patch_halo=None,
            device="cpu",
            config_path=config,
            model_weights_path=weights,
            disable_tqdm=True,
        )
    result = np.asarray(lazy.compute())
    assert result.shape == eager.shape
    np.testing.assert_allclose(result, eager, rtol=1e-5, atol=1e-5)
    _assert_bounded_requests(source, raw.shape)
    assert calls == []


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
            "UNet3D",
            lambda: UNet3D(2, 3, final_sigmoid=True, f_maps=[8, 16], num_groups=4),
            2,
            3,
            "CZYX",
            (2, 7, 17, 19),
            (4, 8, 8),
            (1, 2, 2),
        ),
    ],
    ids=["yx", "cyx", "czyx"],
)
def test_streaming_task_layouts_preserve_metadata_and_output(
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
    torch.manual_seed(28)
    model = model_factory()
    config, weights = _write_model(
        tmp_path, model, model_name, in_channels, out_channels
    )
    raw = np.random.default_rng(29).random(raw_shape).astype(np.float32)
    if "C" in layout:
        raw = _scaled_channels(raw)
    chunks = tuple(max(1, extent // 2) for extent in raw_shape)
    image, source = _lazy_image(
        raw,
        layout,
        chunks,
        name="layout_demo",
        voxel_size=(0.5, 0.25, 0.125),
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
    eager_results = unet_prediction_task(
        image=image.derive_new(raw, name="eager_layout_demo"),
        model_name=None,
        model_id=None,
        patch=patch,
        patch_halo=halo,
        device="cpu",
        config_path=config,
        model_weights_path=weights,
        disable_tqdm=True,
    )
    assert len(results) == len(eager_results) == out_channels
    for index, (result, eager_result) in enumerate(zip(results, eager_results)):
        assert result.is_lazy
        assert result.semantic_type == SemanticType.PREDICTION
        assert result.image_layout == eager_result.image_layout
        assert result.image_layout.value == layout.replace("C", "")
        assert result.name == f"layout_demo__prediction_{index}"
        assert result.shape == eager_result.shape
        assert result.image_layout == eager_result.image_layout
        assert result.voxel_size == eager_result.voxel_size
        assert result.original_voxel_size == eager_result.original_voxel_size
        assert result.scale == eager_result.scale
        with pytest.raises(ValueError, match="lazy"):
            result.get_data()
        np.testing.assert_allclose(
            result.lazy_data.compute(),
            eager_result.get_data(),
            rtol=1e-5,
            atol=1e-5,
        )


def test_streaming_skips_flush_tail_patch_wholly_in_aligned_padding(
    tmp_path, monkeypatch
):
    torch.manual_seed(30)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16, 32], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2, f_maps=(8, 16, 32))
    raw = np.random.default_rng(31).random((9, 9)).astype(np.float32)
    patch = (1, 2, 2)
    halo = (0, 1, 1)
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
    starts = patch_starts(plan.domain_shape, plan.patch, plan.stride)
    outside_starts = [
        start
        for start in starts
        if any(p0 >= extent for p0, extent in zip(start, plan.raw_shape))
    ]
    assert outside_starts, "test plan must produce wholly-padding flush patches"

    forward_calls: list[tuple[int, ...]] = []
    original_forward = UNet2D.forward

    def counting_forward(self, x):
        forward_calls.append(tuple(x.shape))
        return original_forward(self, x)

    monkeypatch.setattr(UNet2D, "forward", counting_forward)
    predicted_starts: list[tuple[int, int, int]] = []
    original_predict_patch = streaming_module._predict_patch_body

    def recording_predict_patch(*args, **kwargs):
        predicted_starts.append(tuple(args[1]))
        return original_predict_patch(*args, **kwargs)

    monkeypatch.setattr(
        streaming_module, "_predict_patch_body", recording_predict_patch
    )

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
    forward_calls.clear()
    image, source = _lazy_image(raw, "YX", (3, 3))
    with streaming_mode(True):
        lazy = unet_prediction_streaming(
            raw=image.lazy_data,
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
    result = np.asarray(lazy.compute())
    np.testing.assert_allclose(result, eager, rtol=1e-5, atol=1e-5)
    inside_starts = [start for start in starts if start not in outside_starts]
    assert set(predicted_starts) == set(inside_starts)
    assert not (set(predicted_starts) & set(outside_starts))
    # Separate bounded output groups may recompute boundary patches, but each
    # forward still serves every output channel from this one patch result.
    assert len(predicted_starts) >= len(inside_starts)
    assert len(predicted_starts) < 2 * len(inside_starts)
    assert len(forward_calls) == len(predicted_starts)
    _assert_bounded_requests(source, raw.shape)


def test_single_output_block_read_footprint_is_bounded(tmp_path):
    torch.manual_seed(32)
    model = UNet3D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet3D", 1, 2)
    raw = np.random.default_rng(33).random((8, 32, 32)).astype(np.float32)
    chunks = (2, 4, 4)
    patch = (2, 8, 8)
    halo = (1, 2, 2)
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
    image, source = _lazy_image(raw, "ZYX", chunks)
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

    # A sub-region of the first bounded output group computes only that group.
    region = (slice(0, 2), slice(0, 8), slice(0, 8))
    block = np.asarray(lazy[(0,) + region].compute())
    np.testing.assert_allclose(block, eager[(0,) + region], rtol=1e-5, atol=1e-5)

    full_volume = math.prod(raw.shape)
    source_chunk_volume = math.prod(chunks)
    source_chunk_count = math.prod(
        math.ceil(extent / chunk) for extent, chunk in zip(raw.shape, chunks)
    )
    assert source.request_count > 0
    assert source_chunk_count > 0
    for requested in source.requests:
        assert _region_volume(requested) <= source_chunk_volume
        assert _region_volume(requested) < full_volume
    # Stats reads every source chunk once; the one bounded output group reads
    # only chunks overlapping its own contributor patch windows. Materializing
    # raw_f32 per patch task would read every chunk once per patch.
    total_volume = sum(_region_volume(entry) for entry in source.requests)
    assert source.request_count < 3 * source_chunk_count
    assert total_volume < 3 * full_volume
    assert total_volume > full_volume


def test_patch_read_footprint_is_extent_independent_with_single_thread(
    tmp_path, monkeypatch
):
    torch.manual_seed(34)
    model = UNet3D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet3D", 1, 2)
    patch = (2, 8, 8)
    halo = (1, 2, 2)
    region = (slice(0, 2), slice(0, 8), slice(0, 8))
    observed: dict[str, list[int]] = {}
    working_sets: dict[str, int] = {}

    for label, raw_shape in (("small", (8, 16, 16)), ("large", (32, 16, 16))):
        raw = np.random.default_rng(35).random(raw_shape).astype(np.float32)
        image, source = _lazy_image(raw, "ZYX", (2, 4, 4))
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
        working_sets[label] = working_set.total_bytes

        snapshots: list[int] = []
        original_forward = UNet3D.forward

        def recording_forward(self, x, _snapshots=snapshots, _source=source):
            _snapshots.append(
                sum(_region_volume(request) for request in _source.requests)
            )
            return original_forward(self, x)

        monkeypatch.setattr(UNet3D, "forward", recording_forward)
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
        lazy[(0,) + region].compute(scheduler="single-threaded")
        monkeypatch.setattr(UNet3D, "forward", original_forward)

        # Snapshots are taken before each forward; the first forward includes
        # the shared stats pass, later deltas are only that patch's reads.
        assert len(snapshots) >= 2
        deltas = [later - earlier for earlier, later in zip(snapshots, snapshots[1:])]
        full_volume = math.prod(raw_shape)
        assert all(0 < delta < full_volume for delta in deltas)
        observed[label] = deltas

    assert working_sets["small"] == working_sets["large"]
    assert observed["small"] == observed["large"]


def test_working_unit_gate_bounds_concurrent_bodies_and_source_reads(
    tmp_path, monkeypatch, low_budget
):
    torch.manual_seed(36)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(37).random((4, 12, 12)).astype(np.float32)
    chunks = (1, 4, 4)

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

    body_activity = Activity()
    read_activity = Activity()

    class SlowSource(SliceLoggedSource):
        def read(self, region):
            read_activity.enter()
            try:
                time.sleep(0.001)
                return super().read(region)
            finally:
                read_activity.exit()

    source = SlowSource(raw)
    voxel = VoxelSize(voxels_size=(2.0, 3.0, 4.0), unit="um")
    properties = ImageProperties(
        name="image",
        semantic_type=SemanticType.RAW,
        voxel_size=voxel,
        image_layout=ImageLayout.ZYX,
        original_voxel_size=voxel,
    )
    image = PanSegImage(source.to_dask(chunks=chunks), properties)

    def wrap_body(name: str):
        original = getattr(streaming_module, name)

        def wrapped(*args, **kwargs):
            body_activity.enter()
            try:
                time.sleep(0.01)
                return original(*args, **kwargs)
            finally:
                body_activity.exit()

        monkeypatch.setattr(streaming_module, name, wrapped)

    for body_name in (
        "_stats_body",
        "_predict_patch_body",
        "_evaluate_output_block_body",
    ):
        wrap_body(body_name)

    forward_shapes: list[tuple[int, ...]] = []
    original_forward = UNet2D.forward

    def counting_forward(self, x):
        forward_shapes.append(tuple(x.shape))
        return original_forward(self, x)

    monkeypatch.setattr(UNet2D, "forward", counting_forward)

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
    source_chunk = streaming_module._source_chunk_metadata(image.lazy_data, "ZYX", plan)
    assert (
        working_set.total_bytes
        == unet_streaming_working_set(plan, source_chunk=source_chunk).total_bytes
    )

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
    forward_shapes.clear()
    low_budget(working_set.total_bytes)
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
    result = np.asarray(lazy.compute())
    expected_forwards = len(patch_starts(plan.domain_shape, plan.patch, plan.stride))
    assert len(forward_shapes) == expected_forwards
    np.testing.assert_allclose(result, eager, rtol=1e-5, atol=1e-5)
    assert body_activity.max_active == 1
    assert read_activity.max_active == 1
    _assert_bounded_requests(source, raw.shape)


def test_lowered_budget_recheck_refuses_before_source_reads(
    tmp_path, monkeypatch, low_budget
):
    torch.manual_seed(38)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    raw = np.random.default_rng(39).random((4, 12, 12)).astype(np.float32)
    image, source = _lazy_image(raw, "ZYX", (1, 4, 4))
    patch = (1, 8, 8)
    halo = (0, 2, 2)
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
    assert source.request_count == 0

    low_budget(0)
    with pytest.raises(StreamingUnsupportedError):
        lazy[(0, slice(0, 1), slice(0, 8), slice(0, 8))].compute()
    assert source.request_count == 0


def test_full_output_live_patch_results_stay_bounded_as_extent_grows(
    tmp_path, monkeypatch
):
    torch.manual_seed(40)
    model = UNet3D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet3D", 1, 2)
    patch = (2, 8, 8)
    halo = (1, 2, 2)
    chunks = (2, 4, 4)
    base_predict_patch = streaming_module._predict_patch_body
    base_stats_body = streaming_module._stats_body
    observed: dict[str, tuple[int, int, int, int]] = {}

    for label, raw_shape in (("small", (4, 12, 12)), ("large", (16, 12, 12))):
        raw = np.random.default_rng(41).random(raw_shape).astype(np.float32)
        image, source = _lazy_image(raw, "ZYX", chunks)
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
        plan = resolve_native_unet_plan(
            raw_shape,
            "ZYX",
            model,
            {"in_channels": 1, "out_channels": 2},
            patch=patch,
            patch_halo=halo,
            device="cpu",
            log_plan=False,
        )
        starts = patch_starts(plan.domain_shape, plan.patch, plan.stride)
        unique_starts = {
            start
            for start in starts
            if not any(p0 >= extent for p0, extent in zip(start, raw_shape))
        }

        lock = threading.Lock()
        live_arrays = 0
        live_bytes = 0
        max_live_arrays = 0
        max_live_bytes = 0

        def tracking_predict_patch(*args, **kwargs):
            nonlocal live_arrays, live_bytes, max_live_arrays, max_live_bytes
            result = base_predict_patch(*args, **kwargs)
            result_bytes = int(result.nbytes)

            def release():
                nonlocal live_arrays, live_bytes
                with lock:
                    live_arrays -= 1
                    live_bytes -= result_bytes

            with lock:
                live_arrays += 1
                live_bytes += result_bytes
                max_live_arrays = max(max_live_arrays, live_arrays)
                max_live_bytes = max(max_live_bytes, live_bytes)
            weakref.finalize(result, release)
            return result

        stats_calls = []

        def counting_stats_body(*args, **kwargs):
            stats_calls.append(1)
            return base_stats_body(*args, **kwargs)

        monkeypatch.setattr(
            streaming_module, "_predict_patch_body", tracking_predict_patch
        )
        monkeypatch.setattr(streaming_module, "_stats_body", counting_stats_body)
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
        assert source.request_count == 0
        result = np.asarray(lazy.compute())
        assert result.shape == (2, *raw_shape)
        assert len(stats_calls) == 1
        observed[label] = (
            max_live_arrays,
            max_live_bytes,
            len(unique_starts),
            working_set.total_bytes,
        )

    monkeypatch.setattr(streaming_module, "_predict_patch_body", base_predict_patch)
    monkeypatch.setattr(streaming_module, "_stats_body", base_stats_body)
    small_arrays, small_bytes, small_unique, small_working_set = observed["small"]
    large_arrays, large_bytes, large_unique, large_working_set = observed["large"]
    assert small_arrays == large_arrays
    assert small_bytes == large_bytes
    assert large_arrays < large_unique // 2
    # The live patch-result bytes are bounded by the working set and do not
    # scale with the number of unique patches / input extent.
    assert large_bytes <= large_working_set
    assert large_unique > small_unique * 3
    assert small_working_set == large_working_set


def test_coarse_source_chunk_is_budgeted_and_refuses_before_reads(
    tmp_path, monkeypatch, low_budget
):
    torch.manual_seed(42)
    model = UNet2D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    config, weights = _write_model(tmp_path, model, "UNet2D", 1, 2)
    patch = (1, 8, 8)
    halo = (0, 2, 2)
    raw_shape = (32, 32, 32)
    raw = np.zeros(raw_shape, dtype=np.float32)
    fine_image, fine_source = _lazy_image(raw, "ZYX", (1, 4, 4))
    coarse_image, coarse_source = _lazy_image(raw, "ZYX", raw_shape)

    kwargs_common = {
        "model_name": None,
        "model_id": None,
        "config_path": config,
        "model_weights_path": weights,
        "patch": patch,
        "patch_halo": halo,
        "device": "cpu",
    }
    fine_working_set = check_unet_prediction_streaming(
        {"image": fine_image, **kwargs_common}
    )
    coarse_working_set = check_unet_prediction_streaming(
        {"image": coarse_image, **kwargs_common}
    )
    assert fine_working_set is not None
    assert coarse_working_set is not None
    assert coarse_working_set.total_bytes > fine_working_set.total_bytes
    assert fine_source.request_count == 0
    assert coarse_source.request_count == 0

    plan = resolve_native_unet_plan(
        raw_shape,
        "ZYX",
        model,
        {"in_channels": 1, "out_channels": 2},
        patch=patch,
        patch_halo=halo,
        device="cpu",
        log_plan=False,
    )
    without_chunk = unet_streaming_working_set(plan, source_chunk=(0, 0))
    coarse_chunk_voxels = math.prod(raw_shape)
    assert coarse_working_set.total_bytes - without_chunk.total_bytes == (
        coarse_chunk_voxels * (4 + 4 + 8 * 3)
    )
    assert coarse_working_set.decoded_input >= coarse_chunk_voxels * 4

    # The source chunk alone is larger than this budget, while the patch/group
    # working unit without the coarse chunk would fit.
    chunk_raw_bytes = coarse_chunk_voxels * 4
    budget = chunk_raw_bytes - 1
    assert without_chunk.total_bytes < budget
    assert coarse_working_set.total_bytes > budget
    low_budget(budget)

    calls: list[str] = []
    _forbid(
        monkeypatch,
        "panseg.tasks.prediction_tasks.unet_prediction_streaming",
        "task body",
        calls,
    )
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            unet_prediction_task(image=coarse_image, **kwargs_common)
        assert exc_info.value.task_name == "unet_prediction_task"
        assert "host memory budget" in exc_info.value.reason
        assert calls == []
        assert coarse_source.request_count == 0

        for target, label in (
            (
                "panseg.core.zoo.ModelZoo.create_model_from_config",
                "create_model",
            ),
            (
                "panseg.core.zoo.ModelZoo._create_model_by_config",
                "create_model_by_config",
            ),
            (
                "panseg.functionals.prediction.streaming.load_native_unet_weights",
                "load_weights",
            ),
        ):
            _forbid(monkeypatch, target, label, calls)
        monkeypatch.setattr(
            UNet2D, "__init__", lambda *args, **kwargs: calls.append("UNet2D.__init__")
        )
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            unet_prediction_streaming(
                raw=coarse_image.lazy_data,
                input_layout="ZYX",
                disable_tqdm=True,
                **kwargs_common,
            )
        assert exc_info.value.task_name == "unet_prediction_task"
        assert "host memory budget" in exc_info.value.reason
    assert calls == []
    assert coarse_source.request_count == 0
    assert fine_source.request_count == 0


@pytest.mark.parametrize(
    ("config_text", "expected_fragment"),
    [
        (
            """model:
  name: UnsupportedArchitecture
  in_channels: 1
  out_channels: 2
  f_maps: [8, 16]
  layer_order: gcr
  num_groups: 4
""",
            "UnsupportedArchitecture",
        ),
        (
            """model:
  name: UNet2D
  in_channels: 1
  out_channels: 2
  f_maps: [8, 16]
  layer_order: gcr
  num_groups: 4
  conv_padding: 0
""",
            "padding",
        ),
        (
            """model:
  name: UNet2D
  out_channels: 2
  f_maps: [8, 16]
  layer_order: gcr
  num_groups: 4
""",
            "in_channels",
        ),
    ],
    ids=["unsupported-architecture", "unsupported-padding", "missing-in-channels"],
)
def test_unsupported_or_malformed_config_is_structured_refusal(
    tmp_path, monkeypatch, config_text, expected_fragment
):
    config = tmp_path / "bad_config.yml"
    config.write_text(config_text)
    weights = tmp_path / "weights.pytorch"
    raw = np.random.default_rng(44).random((4, 8, 8)).astype(np.float32)
    image, source = _lazy_image(raw, "ZYX", (2, 4, 4))
    kwargs = {
        "image": image,
        "model_name": None,
        "model_id": None,
        "config_path": config,
        "model_weights_path": weights,
        "patch": (2, 8, 8),
        "patch_halo": (0, 2, 2),
        "device": "cpu",
    }

    calls: list[str] = []
    for target, label in (
        ("panseg.core.zoo.ModelZoo.create_model_from_config", "create_model"),
        ("panseg.functionals.prediction.streaming.load_native_unet_weights", "weights"),
        ("panseg.tasks.prediction_tasks.unet_prediction_streaming", "task body"),
    ):
        _forbid(monkeypatch, target, label, calls)

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as dispatch_exc:
            unet_prediction_task(**kwargs)
        assert dispatch_exc.value.task_name == "unet_prediction_task"
        assert expected_fragment in dispatch_exc.value.reason
        assert dispatch_exc.value.reason
        assert calls == []
        assert source.request_count == 0

        execution_kwargs = {
            key: value for key, value in kwargs.items() if key != "image"
        }
        with pytest.raises(StreamingUnsupportedError) as execution_exc:
            unet_prediction_streaming(
                raw=image.lazy_data,
                input_layout="ZYX",
                disable_tqdm=True,
                **execution_kwargs,
            )
        assert execution_exc.value.task_name == "unet_prediction_task"
        assert expected_fragment in execution_exc.value.reason
    assert calls == []
    assert source.request_count == 0


def test_direct_execution_refuses_model_name_over_budget_before_model_or_weights(
    tmp_path, monkeypatch, low_budget
):
    torch.manual_seed(45)
    model = UNet3D(1, 2, final_sigmoid=True, f_maps=[8, 16], num_groups=4)
    zoo_root = tmp_path / "zoo_models"
    _write_config(zoo_root / "zoo_model" / "config_train.yml", "UNet3D", 1, 2)
    monkeypatch.setattr(zoo_module, "PATH_PANSEG_MODELS", zoo_root)
    raw = np.random.default_rng(46).random((8, 17, 19)).astype(np.float32)
    image, source = _lazy_image(raw, "ZYX", (2, 5, 6))
    kwargs = {
        "image": image,
        "model_name": "zoo_model",
        "model_id": None,
        "config_path": None,
        "model_weights_path": None,
        "patch": (4, 8, 8),
        "patch_halo": (1, 2, 2),
        "device": "cpu",
    }
    working_set = check_unet_prediction_streaming(kwargs)
    assert working_set is not None
    low_budget(working_set.total_bytes - 1)

    calls: list[str] = []
    for target, label in (
        ("panseg.core.zoo.ModelZoo.create_model_from_config", "create_model"),
        ("panseg.core.zoo.ModelZoo._create_model_by_config", "_create_model"),
        ("panseg.core.zoo.ModelZoo.ensure_model_config", "ensure_config"),
        ("panseg.core.zoo.ModelZoo.ensure_model_weights", "ensure_weights"),
        (
            "panseg.functionals.prediction.streaming.load_native_unet_weights",
            "load_weights",
        ),
    ):
        _forbid(monkeypatch, target, label, calls)
    monkeypatch.setattr(
        UNet3D, "__init__", lambda *args, **kwargs: calls.append("UNet3D.__init__")
    )

    execution_kwargs = {key: value for key, value in kwargs.items() if key != "image"}
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            unet_prediction_streaming(
                raw=image.lazy_data,
                input_layout="ZYX",
                disable_tqdm=True,
                **execution_kwargs,
            )
    assert exc_info.value.task_name == "unet_prediction_task"
    assert "host memory budget" in exc_info.value.reason
    assert calls == []
    assert source.request_count == 0


def test_direct_execution_refuses_local_model_id_over_budget_before_model_or_weights(
    tmp_path, monkeypatch, low_budget, mock_biio_package
):
    torch.manual_seed(47)
    raw = np.random.default_rng(48).random((4, 8, 8)).astype(np.float32)
    image, source = _lazy_image(raw, "ZYX", (2, 4, 4))
    kwargs = {
        "image": image,
        "model_name": None,
        "model_id": str(mock_biio_package),
        "config_path": None,
        "model_weights_path": None,
        "patch": (2, 8, 8),
        "patch_halo": (0, 2, 2),
        "device": "cpu",
    }
    working_set = check_unet_prediction_streaming(kwargs)
    assert working_set is not None
    low_budget(working_set.total_bytes - 1)

    calls: list[str] = []
    for target, label in (
        ("panseg.core.zoo.ModelZoo.create_model_from_config", "create_model"),
        ("panseg.core.zoo.ModelZoo._create_model_by_config", "_create_model"),
        ("panseg.core.zoo.ModelZoo.bioimageio_weights_reader", "weights_reader"),
        ("panseg.core.zoo.download", "download"),
        (
            "panseg.functionals.prediction.streaming.load_native_unet_weights",
            "load_weights",
        ),
    ):
        _forbid(monkeypatch, target, label, calls)
    monkeypatch.setattr(
        UNet3D, "__init__", lambda *args, **kwargs: calls.append("UNet3D.__init__")
    )

    execution_kwargs = {key: value for key, value in kwargs.items() if key != "image"}
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            unet_prediction_streaming(
                raw=image.lazy_data,
                input_layout="ZYX",
                disable_tqdm=True,
                **execution_kwargs,
            )
    assert exc_info.value.task_name == "unet_prediction_task"
    assert "host memory budget" in exc_info.value.reason
    assert calls == []
    assert source.request_count == 0
