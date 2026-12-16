import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, assert_never

import numpy as np
import torch
from bioimageio.core import create_prediction_pipeline
from bioimageio.core.axis import AxisId
from bioimageio.core.prediction import predict
from bioimageio.core.sample import Sample
from bioimageio.core.tensor import Tensor
from bioimageio.spec import load_model_description
from bioimageio.spec.model import v0_4, v0_5
from bioimageio.spec.model.v0_5 import TensorId

from panseg import FILE_BEST_MODEL_PYTORCH, FILE_CONFIG_TRAIN_YAML
from panseg.core.zoo import model_zoo, resolve_bioimageio_source
from panseg.functionals.dataprocessing.dataprocessing import (
    ImageLayout,
    fix_layout_to_CZYX,
    fix_layout_to_ZYX,
)
from panseg.functionals.model_geometry import ModelGeometry, model_geometry
from panseg.functionals.precision import AmpSetting, validate_amp
from panseg.functionals.prediction.utils.array_dataset import ArrayDataset, pad_to_shape
from panseg.functionals.prediction.utils.array_predictor import ArrayPredictor
from panseg.functionals.prediction.utils.size_finder import (
    derive_cpu_patch_and_halo_shapes,
    find_feasible_patch_and_halo_shapes,
)
from panseg.functionals.prediction.utils.slice_builder import SliceBuilder
from panseg.functionals.training.augs import get_test_augmentations
from panseg.utils import load_config

logger = logging.getLogger(__name__)

# Below WARN_MIN_PATCH_XY computation is inefficient.
WARN_MIN_PATCH_XY = 64

# Voxels each BioImage.IO block contributes per axis, between its halos.
BIOIMAGEIO_BLOCK_INTERIOR = 96


def _input_halo(model: v0_5.ModelDescr, tensor_id: TensorId) -> dict[AxisId, int]:
    """Halo of each axis of an input, from the output axes sized after it."""
    halo: dict[AxisId, int] = {}
    for output in model.outputs:
        for axis in output.axes:
            size = getattr(axis, "size", None)
            if isinstance(size, v0_5.SizeReference) and size.tensor_id == tensor_id:
                halo[size.axis_id] = max(
                    halo.get(size.axis_id, 0), getattr(axis, "halo", 0)
                )
    return halo


def _warn_inefficient_auto_patch(geometry: ModelGeometry, patch, patch_halo) -> None:
    """Flag an auto-derived patch that is halo-dominated."""
    patch = (int(patch[0]), int(patch[1]), int(patch[2]))
    patch_halo = (int(patch_halo[0]), int(patch_halo[1]), int(patch_halo[2]))
    if patch[1] >= WARN_MIN_PATCH_XY and patch[2] >= WARN_MIN_PATCH_XY:
        return
    if any(patch_halo):
        inefficiency = "Most of the model input is halo, prediction will be slow. "
    else:
        inefficiency = "Small Y/X area, so prediction will be slow. "
    logger.warning(
        f"Patch shape {patch} with halo {patch_halo} gives a model "
        f"input shape {geometry.model_input_shape(patch, patch_halo)}.\n"
        f"The Y/X patch is below {WARN_MIN_PATCH_XY} px, but "
        f"input is above the model's architectural minimum "
        f"{geometry.min_input}.\n{inefficiency}\n"
        "Reduce the model size or halo, or increase patch size."
    )


def biio_prediction(
    raw: np.ndarray,
    input_layout: ImageLayout,
    model_id: str,
    device: str,
) -> dict[str, np.ndarray]:
    """Predict with a BioImage.IO model.

    `model_id` is a bioimage.io model ID such as 'efficient-chipmunk', or the URL
    or path of an RDF or model package.
    """
    assert isinstance(input_layout, str)
    source = resolve_bioimageio_source(model_id)
    logger.info(f"Loading BioImage.IO model {model_id} from {source}")
    model = load_model_description(source, perform_io_checks=False)
    if isinstance(model, v0_4.ModelDescr):
        input_ids = [input_tensor.name for input_tensor in model.inputs]
    elif isinstance(model, v0_5.ModelDescr):
        input_ids = [input_tensor.id for input_tensor in model.inputs]
    else:
        assert_never(model)

    logger.info(f"Model expects these inputs: {input_ids}.")
    if len(input_ids) < 1:
        logger.error("Model needs no input tensor. PanSeg does not support this yet.")
    if len(input_ids) > 1:
        logger.error(
            "Model needs more than one input tensor. PanSeg does not support this yet."
        )

    tensor_id = input_ids[0]
    axes = model.inputs[0].axes  # PanSeg only supports one input tensor for now
    dims = tuple(
        AxisId("channel") if item.lower() == "c" else AxisId(item.lower())
        for item in input_layout
    )  # `AxisId` has to be "channel" not "c"

    pipeline = create_prediction_pipeline(model, devices=[device])
    try:
        if isinstance(
            axes[0], str
        ):  # then it's a <=0.4.10 model, `predict_sample_block` is not implemented
            logger.warning(
                "Model is older than 0.5.0. PanSeg will try to run BioImage.IO core inference, but it is not supported by BioImage.IO core."
            )
            axis_mapping = {"b": "batch", "c": "channel"}
            axes = [AxisId(axis_mapping.get(a, a)) for a in list(axes)]
            members = {
                TensorId(tensor_id): Tensor(array=raw, dims=dims).transpose(
                    [AxisId(a) for a in axes]
                )
            }
            sample = Sample(members=members, stat={}, id="raw")
            sample_out = predict(model=pipeline, inputs=sample)

            # If inference is supported by BioImage.IO core, this is how it should be done in PanSeg:
            #
            # shape = model.inputs[0].shape
            # input_block_shape = {TensorId(tensor_id): {AxisId(a): s for a, s in zip(axes, shape)}}
            # sample_out = predict(model=model, inputs=sample, input_block_shape=input_block_shape)
        else:
            members = {
                TensorId(tensor_id): Tensor(array=raw, dims=dims).transpose(
                    [AxisId(a) if isinstance(a, str) else a.id for a in axes]
                )
            }
            sample = Sample(members=members, stat={}, id="raw")
            sizes_in_rdf = {a.id: a.size for a in axes}
            assert "x" in sizes_in_rdf, "Model does not have 'x' axis in input tensor."
            size_to_check = sizes_in_rdf[AxisId("x")]
            if isinstance(size_to_check, int):  # e.g. 'emotional-cricket'
                # 'emotional-cricket' has {'batch': None, 'channel': 1, 'z': 100, 'y': 128, 'x': 128}
                block_shape = {
                    a.id: a.size if isinstance(a.size, int) else 1
                    for a in axes
                    if not isinstance(a, str)  # for a.size/a.id type checking only
                }
                image_shape = members[TensorId(tensor_id)].tagged_shape
                if all(image_shape.get(a, 1) == s for a, s in block_shape.items()):
                    # A single block: blocking would carve the halo out of it and
                    # predict the image in padded pieces.
                    sample_out = predict(model=pipeline, inputs=sample)
                else:
                    sample_out = predict(
                        model=pipeline,
                        inputs=sample,
                        input_block_shape={TensorId(tensor_id): block_shape},
                    )
            elif isinstance(
                size_to_check, v0_5.ParameterizedSize
            ):  # e.g. models exported by PanSeg, 'philosophical-panda'
                # 'philosophical-panda' has:
                #   {'z': ParameterizedSize(min=1, step=1),
                #    'channel': 2,
                #    'y': ParameterizedSize(min=16, step=16),
                #    'x': ParameterizedSize(min=16, step=16)}
                image = members[TensorId(tensor_id)]
                halo = _input_halo(model, TensorId(tensor_id))
                blocksize_parameter = {}
                whole_shape, tiled_shape = {}, {}
                fits = True
                for a in axes:
                    if isinstance(a, str):  # for a.size/a.id type checking only
                        continue
                    if not isinstance(a.size, v0_5.ParameterizedSize):
                        blocksize_parameter[(TensorId(tensor_id), a.id)] = 1
                        continue
                    minimum, step = a.size.min, a.size.step
                    size = image.tagged_shape[a.id]
                    # smallest block the model takes with the interior between its halos
                    interior = 2 * halo.get(a.id, 0) + BIOIMAGEIO_BLOCK_INTERIOR
                    n = max(0, -(-(interior - minimum) // step))
                    block = minimum + n * step
                    blocksize_parameter[(TensorId(tensor_id), a.id)] = n
                    # smallest size the model takes that holds the whole axis
                    whole_shape[a.id] = minimum + step * max(
                        0, -(-(size - minimum) // step)
                    )
                    # bioimageio.core puts the last block flush with the end, so
                    # a size on the step grid keeps that block's phase too
                    tiled_shape[a.id] = max(whole_shape[a.id], block)
                    fits = fits and size <= block

                # Pad up to sizes the model takes, then crop the outputs back.
                sample = Sample(
                    members={
                        TensorId(tensor_id): image.pad_to(
                            whole_shape if fits else tiled_shape, pad_where="right"
                        )
                    },
                    stat={},
                    id="raw",
                )
                if fits:
                    # One block holds the image: predict it whole, as the model does,
                    # since blocking would carve the halo out of it.
                    sample_out = predict(model=pipeline, inputs=sample)
                else:
                    sample_out = predict(
                        model=pipeline,
                        inputs=sample,
                        blocksize_parameter=blocksize_parameter,
                    )
                sample_out = Sample(
                    members={
                        i: o.crop_to(
                            {
                                a: image.tagged_shape[a]
                                for a in whole_shape
                                if a in o.dims
                            },
                            crop_where="right",
                        )
                        for i, o in sample_out.members.items()
                    },
                    stat={},
                    id=sample_out.id,
                )
            else:
                assert_never(size_to_check)
    except Exception as e:
        pipeline.unload()
        raise e
    pipeline.unload()

    assert isinstance(sample_out, Sample)
    if len(sample_out.members) != 1:
        logger.warning(
            "Model has more than one output tensor. PanSeg does not support this yet."
        )

    desired_axes_short = [AxisId(a) for a in ["b", "c", "z", "y", "x"]]
    desired_axes = [AxisId(a) for a in ["batch", "channel", "z", "y", "x"]]
    t = {
        i: o.transpose(desired_axes_short)
        if "b" in o.dims or "c" in o.dims
        else o.transpose(desired_axes)
        for i, o in sample_out.members.items()
    }

    named_pmaps = {}
    for key, tensor_bczyx in t.items():
        bczyx = tensor_bczyx.data.to_numpy()
        assert bczyx.ndim == 5, (
            f"Expected 5D BCZYX-transposed prediction from `bioimageio.core`, got {bczyx.ndim}D"
        )
        if bczyx.shape[0] == 1:
            named_pmaps[f"{key}"] = bczyx[0]
        else:
            for b, czyx in enumerate(bczyx):
                named_pmaps[f"{key}_{b}"] = czyx
    return named_pmaps  # list of CZYX arrays


@dataclass(frozen=True)
class NativeUNetPlan:
    """Resolved patch plan shared by eager and streaming native prediction."""

    raw_shape: tuple[int, int, int]
    domain_shape: tuple[int, int, int]
    patch: tuple[int, int, int]
    patch_halo: tuple[int, int, int]
    stride: tuple[int, int, int]
    geometry: ModelGeometry
    input_layout: str
    multichannel_input: bool
    in_channels: int
    out_channels: int
    model_is_2d: bool
    auto_patch: bool
    amp: AmpSetting


@dataclass(frozen=True)
class NativeUNetMetadata:
    """Native U-Net metadata resolved without allocating a model or weights."""

    source: Literal["config_path", "model_name", "model_id"]
    model_config: dict[str, Any]
    geometry: ModelGeometry
    config_path: Path | None = None
    weights_path: Any | None = None
    model_name: str | None = None
    model_id: str | None = None
    model_update: bool = False
    bioimageio_description: Any | None = None


def _bioimageio_source_is_local(source: Any) -> bool:
    try:
        return isinstance(source, (str, Path)) and Path(source).exists()
    except OSError:
        return False


def load_native_unet_metadata(
    model_name: str | None,
    model_id: str | None,
    model_update: bool = False,
    config_path: Path | None = None,
    model_weights_path: Path | None = None,
    *,
    allow_metadata_fetch: bool = True,
) -> NativeUNetMetadata | None:
    """Load native U-Net config metadata and derive its geometry without a model.

    No ``nn.Module`` is instantiated, no parameters are allocated and no
    weights are downloaded. With ``allow_metadata_fetch=False`` (task-dispatch
    admission) no file fetch or network access is attempted either: a zoo
    model whose config is not already local, or a remote BioImage.IO source,
    returns None so admission can defer to execution's recheck. With
    ``allow_metadata_fetch=True`` execution may fetch only the model config /
    BioImage.IO description metadata (never weights) before rechecking the
    working unit and constructing the model.
    """
    if config_path is not None:
        path = Path(config_path)
        config = load_config(path)
        model_config = dict(config["model"])
        weights_path = (
            Path(model_weights_path)
            if model_weights_path is not None
            else path.parent / FILE_BEST_MODEL_PYTORCH
        )
        return NativeUNetMetadata(
            source="config_path",
            model_config=model_config,
            geometry=ModelGeometry.from_unet_config(model_config),
            config_path=path,
            weights_path=weights_path,
        )

    if model_id is not None:
        if not allow_metadata_fetch and not _bioimageio_source_is_local(model_id):
            return None
        description = model_zoo.load_bioimageio_model_description(model_id)
        model_config = model_zoo.bioimageio_model_config(description, model_id)
        return NativeUNetMetadata(
            source="model_id",
            model_config=model_config,
            geometry=ModelGeometry.from_unet_config(model_config),
            model_id=model_id,
            bioimageio_description=description,
        )

    if model_name is not None:
        path = model_zoo.local_model_config_path(model_name)
        if path is None:
            if not allow_metadata_fetch:
                return None
            path = model_zoo.ensure_model_config(model_name, model_update=model_update)
        elif allow_metadata_fetch and model_update:
            # Execution refreshes config metadata only (never weights) before
            # resolving the plan; dispatch keeps using the already-local copy.
            path = model_zoo.ensure_model_config(model_name, model_update=model_update)
        config = load_config(path)
        model_config = dict(config["model"])
        return NativeUNetMetadata(
            source="model_name",
            model_config=model_config,
            geometry=ModelGeometry.from_unet_config(model_config),
            config_path=path,
            model_name=model_name,
            model_update=model_update,
        )

    raise ValueError(
        "Either `model_name` or `model_id` or `model_path` must be provided."
    )


def load_native_unet_weights_from_metadata(metadata: NativeUNetMetadata, model):
    """Fetch/return the weights source for an already-constructed model.

    For a BioImage.IO source the weights download happens here, after the
    working-unit check; config-path and zoo weights resolve to local paths.
    """
    if metadata.source == "config_path":
        return metadata.weights_path
    if metadata.source == "model_name":
        if metadata.model_name is None:
            raise AssertionError("model_name metadata is missing its model name")
        return model_zoo.ensure_model_weights(
            metadata.model_name, model_update=metadata.model_update
        )
    if metadata.source == "model_id":
        return model_zoo.bioimageio_weights_reader(metadata.bioimageio_description)
    raise AssertionError(f"Unknown metadata source {metadata.source!r}")


def create_native_unet_model_from_metadata(metadata: NativeUNetMetadata):
    """Construct the native architecture from loaded metadata, without weights."""
    return model_zoo.create_model_from_config(dict(metadata.model_config))


def create_native_unet_from_metadata(metadata: NativeUNetMetadata):
    """Construct the native architecture after admission, then get weights.

    Returns the model and its weights reader/path.
    """
    model = create_native_unet_model_from_metadata(metadata)
    return model, load_native_unet_weights_from_metadata(metadata, model)


def load_native_unet_architecture(
    model_name: str | None,
    model_id: str | None,
    model_update: bool = False,
    config_path: Path | None = None,
    model_weights_path: Path | None = None,
):
    """Create a native U-Net architecture and config without loading weights.

    Splitting model creation from state loading lets streaming admission inspect
    the fixed plan metadata without reading input pixels or allocating model
    weights, then load the weights only after admission succeeds.
    """
    if config_path is not None:  # Safari mode for custom models outside zoos
        logger.info("Safari prediction: Running model from custom config path.")
        model, model_config, model_path = model_zoo.get_model_by_config_path(
            config_path, model_weights_path
        )
    elif model_id is not None:  # BioImage.IO zoo mode
        logger.info("BioImage.IO prediction: Running model from BioImage.IO model zoo.")
        model, model_config, model_path = model_zoo.get_model_by_id(model_id)
    elif model_name is not None:  # PanSeg zoo mode
        logger.info("Zoo prediction: Running model from PanSeg official zoo.")
        model, model_config, model_path = model_zoo.get_model_by_name(
            model_name, model_update=model_update
        )
    else:
        raise ValueError(
            "Either `model_name` or `model_id` or `model_path` must be provided."
        )
    return model, model_config, model_path


def load_native_unet_weights(model, model_path) -> None:
    """Load a native U-Net checkpoint into an already-created model."""
    state = torch.load(model_path, map_location="cpu", weights_only=True)

    if "model_state_dict" in state:  # Model weights format may vary between versions
        state = state["model_state_dict"]
    model.load_state_dict(state)


def _raw_shape_for_layout(
    input_shape: tuple[int, ...], input_layout: str | ImageLayout
) -> tuple[tuple[int, int, int], str]:
    layout = str(getattr(input_layout, "value", input_layout))
    if layout == "YX":
        raw_shape = (1,) + tuple(input_shape)
    elif layout == "ZYX":
        raw_shape = tuple(input_shape)
    elif layout == "CYX":
        raw_shape = (1,) + tuple(input_shape[1:])
    elif layout == "CZYX":
        raw_shape = tuple(input_shape[1:])
    else:
        raise ValueError(f"Unsupported input layout {input_layout!r}")
    assert len(raw_shape) == 3
    return (
        (int(raw_shape[0]), int(raw_shape[1]), int(raw_shape[2])),
        layout,
    )


def _build_native_unet_plan(
    input_shape: tuple[int, ...],
    input_layout: str | ImageLayout,
    geometry: ModelGeometry,
    in_channels: int,
    out_channels: int,
    patch: tuple[int, int, int] | None,
    patch_halo: tuple[int, int, int] | None,
    device: str,
    *,
    amp: AmpSetting,
    channels_last_3d: bool,
    log_plan: bool,
    find_patch: Callable[
        [tuple[int, int, int], tuple[int, int, int]],
        tuple[tuple[int, int, int], tuple[int, int, int]],
    ]
    | None,
) -> NativeUNetPlan:
    amp = validate_amp(amp)
    raw_shape, layout = _raw_shape_for_layout(input_shape, input_layout)
    in_channels = int(in_channels)
    out_channels = int(out_channels)
    user_halo = patch_halo is not None
    if patch_halo is None:
        patch_halo = geometry.halo
        if log_plan:
            logger.info(f"Computed theoretical minimum halo from model: {patch_halo}")

    # A manual patch is used verbatim, even on a small image; only the derived
    # patch (from an auto-sized domain) must fit the architectural minimum.
    if patch is None:
        geometry.check_input(raw_shape)

    # Predict on an aligned domain: SliceBuilder flushes the last patch start
    # to `i - k`, which stays on the phase grid only when the domain is a
    # multiple of the increment. Reflect-pad the domain up to it; the result is
    # cropped back to `raw_shape` below.
    domain_shape = geometry.aligned_shape(raw_shape)
    auto_patch = patch is None
    if auto_patch:
        if user_halo and log_plan:
            logger.info(
                f"Using the manually specified halo {patch_halo} while deriving a "
                "phase-aligned patch."
            )
        if find_patch is None:
            raise RuntimeError("auto-patch resolution requires a patch finder")
        patch, patch_halo = find_patch(domain_shape, patch_halo)

    geometry.check_patch(patch, patch_halo)
    patch = (int(patch[0]), int(patch[1]), int(patch[2]))
    patch_halo = (int(patch_halo[0]), int(patch_halo[1]), int(patch_halo[2]))
    if auto_patch and log_plan:
        _warn_inefficient_auto_patch(geometry, patch, patch_halo)

    oversized_dims = [
        f"{dim}: patch {p} > domain {s}"
        for dim, p, s in zip(("Z", "Y", "X"), patch, domain_shape)
        if p > s
    ]
    if oversized_dims:
        raise ValueError(
            f"Patch shape {tuple(patch)} is bigger than the aligned domain shape "
            f"{tuple(domain_shape)} in: {', '.join(oversized_dims)}. "
            "Reduce the patch size, or leave it unset to derive a feasible one."
        )

    if log_plan:
        logger.info(
            f"For raw in shape {tuple(input_shape)}: set patch shape {patch}, "
            f"set halo shape {patch_halo}"
        )

    return NativeUNetPlan(
        raw_shape=raw_shape,
        domain_shape=(int(domain_shape[0]), int(domain_shape[1]), int(domain_shape[2])),
        patch=patch,
        patch_halo=patch_halo,
        stride=geometry.stride_shape(patch),
        geometry=geometry,
        input_layout=layout,
        multichannel_input=in_channels > 1,
        in_channels=in_channels,
        out_channels=out_channels,
        model_is_2d=geometry.is_2d,
        auto_patch=auto_patch,
        amp=amp,
    )


def resolve_native_unet_plan(
    input_shape: tuple[int, ...],
    input_layout: str | ImageLayout,
    model,
    model_config: Mapping[str, Any],
    patch: tuple[int, int, int] | None = None,
    patch_halo: tuple[int, int, int] | None = None,
    device: str = "cuda",
    *,
    amp: AmpSetting = "auto",
    channels_last_3d: bool = False,
    log_plan: bool = True,
) -> NativeUNetPlan:
    """Resolve the native patch/halo/domain plan for one spatial input frame.

    Only metadata and the model architecture are read; input pixels are never
    touched. Both `unet_prediction` and streaming prediction use this planner so
    automatic/manual patch, halo, geometry, increment, stride and alignment stay
    identical.
    """
    amp = validate_amp(amp)
    # One architecture traversal per prediction: the default halo, the
    # pre-probe checks and the final validation all share this geometry.
    geometry = model_geometry(model)
    in_channels = int(model_config["in_channels"])
    out_channels = int(model_config["out_channels"])

    def find_patch(domain_shape, min_halo_shape):
        return find_feasible_patch_and_halo_shapes(
            model,
            in_channels,
            domain_shape,
            min_halo_shape,
            device,
            amp=amp,
            channels_last_3d=channels_last_3d,
            geometry=geometry,
        )

    return _build_native_unet_plan(
        input_shape,
        input_layout,
        geometry,
        in_channels,
        out_channels,
        patch,
        patch_halo,
        device,
        amp=amp,
        channels_last_3d=channels_last_3d,
        log_plan=log_plan,
        find_patch=find_patch,
    )


def resolve_native_unet_plan_from_metadata(
    metadata: NativeUNetMetadata,
    input_shape: tuple[int, ...],
    input_layout: str | ImageLayout,
    patch: tuple[int, int, int] | None = None,
    patch_halo: tuple[int, int, int] | None = None,
    device: str = "cuda",
    *,
    amp: AmpSetting = "auto",
    channels_last_3d: bool = False,
    log_plan: bool = True,
) -> NativeUNetPlan | None:
    """Resolve the native plan from metadata only, or defer device probing.

    Explicit patch/halo plans, and automatic patch derivation on CPU (whose
    model-input budget is a fixed constant), are resolved exactly without
    creating a model or probing a device. Automatic patch derivation on a
    non-CPU device depends on the real model's device-memory probe, so this
    returns ``None`` after validating layout/input metadata; the streaming body
    resolves that plan once in execution and rechecks the working unit before
    loading weights.
    """
    layout = str(getattr(input_layout, "value", input_layout))
    geometry = metadata.geometry
    if patch is None and device != "cpu":
        raw_shape, _ = _raw_shape_for_layout(input_shape, layout)
        geometry.check_input(raw_shape)
        return None

    find_patch = None
    if patch is None:
        find_patch = lambda domain_shape, halo: derive_cpu_patch_and_halo_shapes(
            geometry, domain_shape, halo
        )

    return _build_native_unet_plan(
        input_shape,
        input_layout,
        geometry,
        int(metadata.model_config["in_channels"]),
        int(metadata.model_config["out_channels"]),
        patch,
        patch_halo,
        device,
        amp=amp,
        channels_last_3d=channels_last_3d,
        log_plan=log_plan,
        find_patch=find_patch,
    )


def unet_prediction(
    raw: np.ndarray,
    input_layout: ImageLayout,
    model_name: str | None,
    model_id: str | None,
    patch: tuple[int, int, int] | None = None,
    patch_halo: tuple[int, int, int] | None = None,
    single_batch_mode: bool = True,
    device: str = "cuda",
    model_update: bool = False,
    disable_tqdm: bool = False,
    config_path: Path | None = None,
    model_weights_path: Path | None = None,
    tracker=None,
    amp: AmpSetting = "auto",
    channels_last_3d: bool = False,
) -> np.ndarray:
    """Generate prediction from raw data using a specified 3D U-Net model.

    This function handles both single and multi-channel outputs from the model,
    returning appropriately shaped arrays based on the output channel configuration.
    The raw volume is reflect-padded up to the aligned domain and the prediction
    is cropped back, so the returned shape always equals the input shape.

    For Bioimage.IO Model Zoo models, weights are downloaded and loaded into `UNet3D` or `UNet2D`
    in `panseg.functionals.training.model`, i.e. `bioimageio.core` is not used. `biio_prediction()` uses
    `bioimageio.core` for loading and running models.

    Args:
        raw (np.ndarray): Raw input data.
        Input_layout (ImageLayout): The layout of the input data.
        model_name (str | None): The name of the model to use.
        model_id (str | None): The ID of the model from the BioImage.IO model zoo.
        patch (tuple[int, int, int] | None, optional): Patch size for prediction.
            `None` derives a patch aligned to `geometry.increment` and sized so
            `patch + 2 * halo` fits the probed model-input budget. Defaults to None.
        patch_halo (tuple[int, int, int] | None, optional): Halo size around patches.
            `None` uses `geometry.halo`, the minimal halo that makes an aligned patch
            exact; a manual halo is used verbatim (no rounding, no alignment check).
            Defaults to None.
        single_batch_mode (bool, optional): Whether to use a single batch for prediction. Defaults to True.
        device (str, optional): The computation device ('cpu', 'cuda', etc.). Defaults to 'cuda'.
        model_update (bool, optional): Whether to update the model to the latest version. Defaults to False.
        disable_tqdm (bool, optional): If True, disables the tqdm progress bar. Defaults to False.
        config_path (Path | None, optional): Path to the model configuration file. Defaults to None.
        model_weights_path (Path | None, optional): Path to the model weights file. Defaults to None.
        amp (AmpSetting, optional): precision mode (``"auto"``: bf16 autocast on
            supported CUDA devices, else fp32; ``"off"``: always fp32; the
            YAML-boolean spellings of these names also resolve, see
            `validate_amp`). The memory probes size patches in the same mode.
            Outputs are fp32 in either mode. Defaults to "auto".
        channels_last_3d (bool, optional): opt in to running 3D models on CUDA
            in the channels_last_3d memory format (kept off on CPU and for 2D
            models). The memory probes size patches in the same layout.
            Outputs are unaffected. Defaults to False.

    Returns:
        np.ndarray: The predicted boundaries as a 3D (Z, Y, X) or 4D (C, Z, Y, X) array, normalized between 0 and 1.

    Raises:
        ValueError: If neither `model_name`, `model_id`, nor `config_path` are provided.
        ValueError: If the patch or halo shape cannot run on the model.
    """
    amp = validate_amp(amp)
    model, model_config, model_path = load_native_unet_architecture(
        model_name=model_name,
        model_id=model_id,
        model_update=model_update,
        config_path=config_path,
        model_weights_path=model_weights_path,
    )
    load_native_unet_weights(model, model_path)

    plan = resolve_native_unet_plan(
        raw.shape,
        input_layout,
        model,
        model_config,
        patch=patch,
        patch_halo=patch_halo,
        device=device,
        amp=amp,
        channels_last_3d=channels_last_3d,
        log_plan=True,
    )

    predictor = ArrayPredictor(
        model=model,
        in_channels=plan.in_channels,
        out_channels=plan.out_channels,
        device=device,
        patch=plan.patch,
        patch_halo=plan.patch_halo,
        single_batch_mode=single_batch_mode,
        headless=False,
        verbose_logging=False,
        disable_tqdm=disable_tqdm,
        tracker=tracker,
        amp=amp,
        channels_last_3d=channels_last_3d,
    )

    if plan.multichannel_input:  # if multi-channel input
        raw = fix_layout_to_CZYX(raw, plan.input_layout)
        multichannel_input = True
    else:
        raw = fix_layout_to_ZYX(raw, plan.input_layout)
        multichannel_input = False
    raw = raw.astype("float32")
    augs = get_test_augmentations(
        raw
    )  # normalization stats of the original raw, before the domain pad
    raw = pad_to_shape(raw, plan.domain_shape)
    slice_builder = SliceBuilder(
        raw, label_dataset=None, patch_shape=plan.patch, stride_shape=plan.stride
    )
    test_dataset = ArrayDataset(
        raw,
        slice_builder,
        augs,
        halo_shape=plan.patch_halo,
        multichannel=multichannel_input,
        verbose_logging=False,
    )

    prediction = predictor(test_dataset)
    # `raw` was reflect-padded up to the phase-aligned domain, so the map covers
    # the padded extent; the public API returns the raw extent. The last three
    # axes are spatial even for 2D models (singleton z), so C stays untouched.
    z, y, x = plan.raw_shape
    return prediction[..., :z, :y, :x]
