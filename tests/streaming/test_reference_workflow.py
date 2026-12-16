"""Ticket 36: explicit reference streaming workflow and composite aio GASP run.

The reference chain is ``import_image_task -> unet_prediction_task ->
dt_watershed_task(stacked=True) -> clustering_segmentation_task(mode="gasp",
post_min_size > 0) -> export_image_task`` with a tiny generated local CPU model
at a fixed manual patch plan and deterministic HDF5 fixtures.  All model and
image fixtures are generated inside the tests with fixed seeds; no binary
fixtures are committed.
"""

from __future__ import annotations

import gc
import math
import pickle
import warnings
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import h5py
import numpy as np
import pytest
import yaml

import panseg.core.image as image_module
import panseg.functionals.segmentation.gasp_streaming as gasp_streaming_module
import panseg.functionals.segmentation.streaming as watershed_streaming_module
import panseg.io.h5 as h5_module
from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
)
from panseg.core.streaming import StreamingUnsupportedError, streaming_mode
from panseg.functionals.dataprocessing import fix_layout
from panseg.functionals.prediction.streaming import is_streaming_unet_output
from panseg.headless.headless import run_headless_workflow
from panseg.io.h5 import H5StreamingWriter
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.io_tasks import export_image_task, import_image_task
from panseg.tasks.prediction_tasks import unet_prediction_task
from panseg.tasks.segmentation_tasks import (
    aio_watershed_task,
    clustering_segmentation_task,
    dt_watershed_task,
)
from panseg.tasks.workflow_handler import workflow_handler
from tests.streaming.harness import (
    SliceLoggedSource,
    TinyCPUModel,
    build_tiny_cpu_model,
)

REFERENCE_SHAPE = (3, 8, 10)
REFERENCE_CHUNKS = (2, 3, 4)
REFERENCE_LAYOUT = "ZYX"
REFERENCE_VOXEL_SIZE = (0.5, 0.25, 0.25)
REFERENCE_BETA = 0.9
REFERENCE_POST_MIN_SIZE = 10
REFERENCE_WATERSHED_MIN_SIZE = 2


@pytest.fixture(autouse=True)
def _clean_dag():
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    yield
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)


def _reference_data() -> np.ndarray:
    rng = np.random.default_rng(7)
    data = rng.random(REFERENCE_SHAPE).astype(np.float32)
    data[1:2, 2:6, 3:8] = 0.15
    return data


def _write_reference_input(path: Path, data: np.ndarray) -> Path:
    with h5py.File(path, "w") as h5_file:
        dataset = h5_file.create_dataset("raw", data=data, chunks=REFERENCE_CHUNKS)
        dataset.attrs["axis_order"] = REFERENCE_LAYOUT
        dataset.attrs["element_size_um"] = REFERENCE_VOXEL_SIZE
    return path


def _reference_fixture(tmp_path: Path) -> tuple[Path, np.ndarray, TinyCPUModel]:
    data = _reference_data()
    input_path = _write_reference_input(tmp_path / "input.h5", data)
    model = build_tiny_cpu_model(tmp_path / "model", seed=0)
    return input_path, data, model


def _run_reference_chain(
    input_path: Path,
    model: TinyCPUModel,
    export_directory: Path,
    *,
    streaming: bool,
):
    with streaming_mode(streaming), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        imported = import_image_task(
            input_path=input_path,
            key="raw",
            image_name="reference",
            semantic_type="raw",
            stack_layout=REFERENCE_LAYOUT,
        )
        predictions = unet_prediction_task(
            image=imported,
            model_name=None,
            model_id=None,
            patch=model.patch,
            patch_halo=model.patch_halo,
            device="cpu",
            config_path=model.config_path,
            model_weights_path=model.weights_path,
            disable_tqdm=True,
        )
        prediction = predictions[0] if isinstance(predictions, list) else predictions
        watershed = dt_watershed_task(
            image=prediction,
            stacked=True,
            min_size=REFERENCE_WATERSHED_MIN_SIZE,
            pixel_pitch=(1.0, 2.0, 3.0),
            blockwise=False,
        )
        segmentation = clustering_segmentation_task(
            image=prediction,
            over_segmentation=watershed,
            mode="gasp",
            beta=REFERENCE_BETA,
            post_min_size=REFERENCE_POST_MIN_SIZE,
        )
        export_image_task(
            image=segmentation,
            export_directory=export_directory,
            name_pattern="result",
            key="segmentation",
            scale_to_origin=False,
            export_format="h5",
            data_type="uint32",
        )
    return imported, prediction, watershed, segmentation


def _release_chain(images) -> None:
    for image in images:
        if isinstance(image, PanSegImage):
            image.release_runtime_resources()


def _record_temp_artifacts(monkeypatch):
    recorded = {"mkstemp": [], "mkdtemp": []}
    real_mkstemp = gasp_streaming_module.tempfile.mkstemp
    real_mkdtemp = watershed_streaming_module.tempfile.mkdtemp

    def recording_mkstemp(*args, **kwargs):
        fd, path = real_mkstemp(*args, **kwargs)
        recorded["mkstemp"].append(Path(path))
        return fd, path

    def recording_mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        recorded["mkdtemp"].append(Path(path))
        return path

    monkeypatch.setattr(gasp_streaming_module.tempfile, "mkstemp", recording_mkstemp)
    monkeypatch.setattr(
        watershed_streaming_module.tempfile, "mkdtemp", recording_mkdtemp
    )
    return recorded


def _record_h5_reads(monkeypatch):
    calls = []
    original = h5_module.read_h5_region

    def spy(path, key, selection):
        calls.append((path, key, selection))
        return original(path, key, selection)

    monkeypatch.setattr(h5_module, "read_h5_region", spy)
    return calls


def _instrument_gasp_lifecycle(monkeypatch):
    counts = {
        "solve_task": 0,
        "solve_core": 0,
        "active_boundary_source": 0,
        "copy_lazy_blocks": 0,
        "writer_writes": 0,
    }
    original_solve_task = gasp_streaming_module._solve_timepoint_task
    original_solve_core = gasp_streaming_module._solve_timepoint_core
    original_active_boundary = gasp_streaming_module._active_boundary_source
    original_copy_blocks = gasp_streaming_module._copy_lazy_blocks_to_memmap
    original_write_region = H5StreamingWriter.write_region

    def recording_solve_task(*args, **kwargs):
        counts["solve_task"] += 1
        return original_solve_task(*args, **kwargs)

    def recording_solve_core(*args, **kwargs):
        counts["solve_core"] += 1
        return original_solve_core(*args, **kwargs)

    @contextmanager
    def recording_active_boundary(*args, **kwargs):
        counts["active_boundary_source"] += 1
        with original_active_boundary(*args, **kwargs) as source:
            yield source

    def recording_copy_blocks(*args, **kwargs):
        counts["copy_lazy_blocks"] += 1
        return original_copy_blocks(*args, **kwargs)

    def recording_write_region(self, selection, block):
        counts["writer_writes"] += 1
        return original_write_region(self, selection, block)

    monkeypatch.setattr(
        gasp_streaming_module, "_solve_timepoint_task", recording_solve_task
    )
    monkeypatch.setattr(
        gasp_streaming_module, "_solve_timepoint_core", recording_solve_core
    )
    monkeypatch.setattr(
        gasp_streaming_module, "_active_boundary_source", recording_active_boundary
    )
    monkeypatch.setattr(
        gasp_streaming_module, "_copy_lazy_blocks_to_memmap", recording_copy_blocks
    )
    monkeypatch.setattr(H5StreamingWriter, "write_region", recording_write_region)
    return counts


def _region_volume(selection, shape) -> int:
    volume = 1
    for entry, extent in zip(selection, shape):
        start, stop, step = entry.indices(extent)
        volume *= max(0, len(range(start, stop, step)))
    return volume


def _assert_bounded_h5_reads(calls, shape=REFERENCE_SHAPE, chunks=REFERENCE_CHUNKS):
    assert calls
    full_volume = math.prod(shape)
    chunk_volume = math.prod(chunks)
    for _path, _key, selection in calls:
        assert len(selection) == len(shape)
        volume = _region_volume(selection, shape)
        assert 0 < volume <= chunk_volume < full_volume
        for entry, extent in zip(selection, shape):
            start, stop, step = entry.indices(extent)
            assert step == 1
            assert 0 <= start < stop <= extent


def _reference_workflow_config(
    input_path: Path, export_directory: Path, model: TinyCPUModel, *, streaming: bool
) -> dict:
    return {
        "infos": {
            "description": "Ticket 36 generated reference streaming workflow",
            "inputs_schema": {
                "input_path": {
                    "description": "Generated HDF5 input",
                    "required": True,
                    "is_input_file": True,
                    "task": "import_image_task",
                },
                "export_directory": {
                    "description": "Output directory",
                    "required": True,
                    "is_input_file": False,
                    "task": "export_image_task",
                },
                "name_pattern": {
                    "description": "Output name pattern",
                    "required": False,
                    "is_input_file": False,
                    "task": "export_image_task",
                },
            },
        },
        "inputs": {
            "input_path": str(input_path),
            "export_directory": str(export_directory),
            "name_pattern": "result",
        },
        "streaming": streaming,
        "list_tasks": [
            {
                "func": "import_image_task",
                "id": str(uuid4()),
                "images_inputs": {"input_path": "input_path"},
                "outputs": ["reference"],
                "parameters": {
                    "key": "raw",
                    "image_name": "reference",
                    "semantic_type": "raw",
                    "stack_layout": REFERENCE_LAYOUT,
                },
                "node_type": "root",
                "skip": False,
            },
            {
                "func": "unet_prediction_task",
                "id": str(uuid4()),
                "images_inputs": {"image": "reference"},
                "outputs": ["reference__prediction_0"],
                "parameters": {
                    "model_name": None,
                    "model_id": None,
                    "patch": list(model.patch),
                    "patch_halo": list(model.patch_halo),
                    "single_batch_mode": True,
                    "device": "cpu",
                    "model_update": False,
                    "disable_tqdm": True,
                    "config_path": str(model.config_path),
                    "model_weights_path": str(model.weights_path),
                },
                "node_type": "node",
                "skip": False,
            },
            {
                "func": "dt_watershed_task",
                "id": str(uuid4()),
                "images_inputs": {"image": "reference__prediction_0"},
                "outputs": ["reference_watershed"],
                "parameters": {
                    "threshold": 0.5,
                    "sigma_seeds": 1.0,
                    "stacked": True,
                    "sigma_weights": 2.0,
                    "min_size": REFERENCE_WATERSHED_MIN_SIZE,
                    "alpha": 1.0,
                    "pixel_pitch": [1.0, 2.0, 3.0],
                    "apply_nonmax_suppression": False,
                    "blockwise": False,
                    "is_nuclei_image": False,
                },
                "node_type": "node",
                "skip": False,
            },
            {
                "func": "clustering_segmentation_task",
                "id": str(uuid4()),
                "images_inputs": {
                    "image": "reference__prediction_0",
                    "over_segmentation": "reference_watershed",
                },
                "outputs": ["reference_gasp"],
                "parameters": {
                    "mode": "gasp",
                    "beta": REFERENCE_BETA,
                    "post_min_size": REFERENCE_POST_MIN_SIZE,
                },
                "node_type": "node",
                "skip": False,
            },
            {
                "func": "export_image_task",
                "id": str(uuid4()),
                "images_inputs": {
                    "image": "reference_gasp",
                    "export_directory": "export_directory",
                    "name_pattern": "name_pattern",
                },
                "outputs": [],
                "parameters": {
                    "key": "segmentation",
                    "scale_to_origin": False,
                    "export_format": "h5",
                    "data_type": "uint32",
                },
                "node_type": "leaf",
                "skip": False,
            },
        ],
    }


def test_reference_workflow_is_lazy_with_zero_io_until_export_sink(
    tmp_path, monkeypatch
):
    input_path, _data, model = _reference_fixture(tmp_path)
    read_calls = _record_h5_reads(monkeypatch)
    temp_artifacts = _record_temp_artifacts(monkeypatch)
    export_dir = tmp_path / "streamed"

    with monkeypatch.context() as patch:
        # Any fallback to eager pixel loading would hit this immediately.
        patch.setattr(
            PanSegImage,
            "get_data",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("streaming reference chain fell back to eager get_data")
            ),
        )
        with streaming_mode(True), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            imported = import_image_task(
                input_path=input_path,
                key="raw",
                image_name="reference",
                semantic_type="raw",
                stack_layout=REFERENCE_LAYOUT,
            )
            predictions = unet_prediction_task(
                image=imported,
                model_name=None,
                model_id=None,
                patch=model.patch,
                patch_halo=model.patch_halo,
                device="cpu",
                config_path=model.config_path,
                model_weights_path=model.weights_path,
                disable_tqdm=True,
            )
            prediction = predictions[0]
            watershed = dt_watershed_task(
                image=prediction,
                stacked=True,
                min_size=REFERENCE_WATERSHED_MIN_SIZE,
                pixel_pitch=(1.0, 2.0, 3.0),
                blockwise=False,
            )
            segmentation = clustering_segmentation_task(
                image=prediction,
                over_segmentation=watershed,
                mode="gasp",
                beta=REFERENCE_BETA,
                post_min_size=REFERENCE_POST_MIN_SIZE,
            )

            # Graph construction is fully lazy: no pixel reads, no private
            # staging files/directories and no destination writes.
            assert read_calls == []
            assert temp_artifacts == {"mkstemp": [], "mkdtemp": []}
            assert not export_dir.exists()
            for image in (imported, prediction, watershed, segmentation):
                assert image.is_lazy
                assert image.shape == REFERENCE_SHAPE
                assert image.image_layout == ImageLayout.ZYX
            assert segmentation.semantic_type == SemanticType.SEGMENTATION
            assert segmentation.dtype == np.dtype("uint32")

            export_image_task(
                image=segmentation,
                export_directory=export_dir,
                name_pattern="result",
                key="segmentation",
                scale_to_origin=False,
                export_format="h5",
                data_type="uint32",
            )
            assert (export_dir / "result.h5").exists()

            _assert_bounded_h5_reads(read_calls)
            assert temp_artifacts["mkstemp"]
            assert temp_artifacts["mkdtemp"]
            # Boundary/projection/superpixel staging cleanup after explicit
            # resource release of the chain images.
            segmentation.release_runtime_resources()
            watershed.release_runtime_resources()
            prediction.release_runtime_resources()
            imported.release_runtime_resources()
            gc.collect()
            assert all(not path.exists() for path in temp_artifacts["mkstemp"])
            assert all(not path.exists() for path in temp_artifacts["mkdtemp"])

    expected_dir = tmp_path / "eager"
    eager_images = _run_reference_chain(
        input_path, model, expected_dir, streaming=False
    )
    try:
        with (
            h5py.File(expected_dir / "result.h5", "r") as expected_file,
            h5py.File(export_dir / "result.h5", "r") as streamed_file,
        ):
            expected = expected_file["segmentation"]
            actual = streamed_file["segmentation"]
            assert actual.shape == expected.shape == REFERENCE_SHAPE
            assert actual.dtype == expected.dtype == np.dtype("uint32")
            assert actual.chunks is not None
            np.testing.assert_array_equal(actual[...], expected[...])
            streamed_values = actual[...]
            assert len(np.unique(streamed_values)) > 1
            assert not np.any(streamed_values == 0)
            assert actual.attrs["axis_order"] == REFERENCE_LAYOUT
            np.testing.assert_allclose(
                actual.attrs["element_size_um"], REFERENCE_VOXEL_SIZE
            )
            assert expected.attrs["axis_order"] == REFERENCE_LAYOUT
    finally:
        _release_chain(eager_images)
    assert list(export_dir.iterdir()) == [export_dir / "result.h5"]


def test_headless_reference_workflow_smoke_streams_end_to_end(tmp_path, monkeypatch):
    input_path, _data, model = _reference_fixture(tmp_path)
    expected_dir = tmp_path / "expected"
    eager_images = _run_reference_chain(
        input_path, model, expected_dir, streaming=False
    )
    _release_chain(eager_images)

    workflow_path = tmp_path / "reference_workflow.yaml"
    export_dir = tmp_path / "streamed"
    config = _reference_workflow_config(input_path, export_dir, model, streaming=True)
    workflow_path.write_text(yaml.safe_dump(config, sort_keys=False))

    read_calls = _record_h5_reads(monkeypatch)
    temp_artifacts = _record_temp_artifacts(monkeypatch)
    eager_load_calls = []

    def fail_eager_load(*args, **kwargs):
        eager_load_calls.append("eager")
        raise AssertionError("headless reference workflow fell back to eager import")

    monkeypatch.setattr(image_module, "smart_load_with_vs", fail_eager_load)
    monkeypatch.setattr(
        PanSegImage,
        "get_data",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("headless streaming workflow called eager get_data")
        ),
    )
    run_headless_workflow(workflow_path)

    assert eager_load_calls == []
    assert read_calls
    _assert_bounded_h5_reads(read_calls)
    output_path = export_dir / "result.h5"
    assert output_path.exists()
    assert list(export_dir.iterdir()) == [output_path]
    assert temp_artifacts["mkstemp"]
    assert temp_artifacts["mkdtemp"]
    gc.collect()
    gc.collect()
    assert all(not path.exists() for path in temp_artifacts["mkstemp"])
    assert all(not path.exists() for path in temp_artifacts["mkdtemp"])

    with (
        h5py.File(expected_dir / "result.h5", "r") as expected_file,
        h5py.File(output_path, "r") as streamed_file,
    ):
        expected = expected_file["segmentation"]
        actual = streamed_file["segmentation"]
        assert actual.shape == expected.shape == REFERENCE_SHAPE
        assert actual.dtype == expected.dtype == np.dtype("uint32")
        np.testing.assert_array_equal(actual[...], expected[...])
        assert actual.attrs["axis_order"] == REFERENCE_LAYOUT


def _aio_fixture(shape=(3, 8, 10), seed=55):
    rng = np.random.default_rng(seed)
    data = (rng.random(shape) * 0.8 + 0.1).astype(np.float32)
    chunks = (1, shape[-2], shape[-1])
    source = SliceLoggedSource(data)
    voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    properties = ImageProperties(
        name="boundary",
        semantic_type=SemanticType.PREDICTION,
        voxel_size=voxel_size,
        original_voxel_size=voxel_size,
        image_layout=ImageLayout.ZYX,
    )
    return data, PanSegImage(source.to_dask(chunks=chunks), properties), source


def test_reference_export_solves_and_stages_boundary_once_across_writer_blocks(
    tmp_path, monkeypatch
):
    input_path, _data, model = _reference_fixture(tmp_path)
    read_calls = _record_h5_reads(monkeypatch)
    temp_artifacts = _record_temp_artifacts(monkeypatch)
    counts = _instrument_gasp_lifecycle(monkeypatch)
    export_dir = tmp_path / "streamed"

    with streaming_mode(True), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        imported = import_image_task(
            input_path=input_path,
            key="raw",
            image_name="reference",
            semantic_type="raw",
            stack_layout=REFERENCE_LAYOUT,
        )
        predictions = unet_prediction_task(
            image=imported,
            model_name=None,
            model_id=None,
            patch=model.patch,
            patch_halo=model.patch_halo,
            device="cpu",
            config_path=model.config_path,
            model_weights_path=model.weights_path,
            disable_tqdm=True,
        )
        prediction = predictions[0]
        assert is_streaming_unet_output(prediction.lazy_data)
        watershed = dt_watershed_task(
            image=prediction,
            stacked=True,
            min_size=REFERENCE_WATERSHED_MIN_SIZE,
            pixel_pitch=(1.0, 2.0, 3.0),
            blockwise=False,
        )
        segmentation = clustering_segmentation_task(
            image=prediction,
            over_segmentation=watershed,
            mode="gasp",
            beta=REFERENCE_BETA,
            post_min_size=REFERENCE_POST_MIN_SIZE,
        )
        assert all(value == 0 for value in counts.values())
        export_image_task(
            image=segmentation,
            export_directory=export_dir,
            name_pattern="result",
            key="segmentation",
            scale_to_origin=False,
            export_format="h5",
            data_type="uint32",
        )
        assert (export_dir / "result.h5").exists()
        assert counts["writer_writes"] == 8
        assert counts["solve_task"] == counts["writer_writes"]
        assert counts["solve_core"] == 1
        assert counts["active_boundary_source"] == 1
        assert counts["copy_lazy_blocks"] == 1
        boundary_staging = [
            path
            for path in temp_artifacts["mkstemp"]
            if path.name.startswith("panseg-gasp-boundary-")
        ]
        projection_staging = [
            path
            for path in temp_artifacts["mkstemp"]
            if path.name.startswith("panseg-gasp-")
            and not path.name.startswith("panseg-gasp-boundary-")
        ]
        assert len(boundary_staging) == 1
        assert len(projection_staging) == 1
        assert not boundary_staging[0].exists()
        # Repeated/sub-plane writer blocks keep the projection staging file
        # alive until explicit release or GC.
        assert projection_staging[0].exists()
        _assert_bounded_h5_reads(read_calls)
        _release_chain((segmentation, watershed, prediction, imported))
        gc.collect()
        assert not projection_staging[0].exists()
        assert all(not path.exists() for path in temp_artifacts["mkstemp"])
        assert all(not path.exists() for path in temp_artifacts["mkdtemp"])


def test_streaming_unet_provenance_is_unforgeable_and_drops_on_derive(tmp_path):
    input_path, _data, model = _reference_fixture(tmp_path)
    with streaming_mode(True), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        imported = import_image_task(
            input_path=input_path,
            key="raw",
            image_name="reference",
            semantic_type="raw",
            stack_layout=REFERENCE_LAYOUT,
        )
        predictions = unet_prediction_task(
            image=imported,
            model_name=None,
            model_id=None,
            patch=model.patch,
            patch_halo=model.patch_halo,
            device="cpu",
            config_path=model.config_path,
            model_weights_path=model.weights_path,
            disable_tqdm=True,
        )
    prediction = predictions[0]
    lazy = prediction.lazy_data
    assert is_streaming_unet_output(lazy)
    assert not is_streaming_unet_output(lazy * 2)
    assert not is_streaming_unet_output(lazy.T)
    assert not is_streaming_unet_output(lazy[0])
    derived = lazy * 2
    setattr(derived, "_panseg_streaming_unet_output", True)
    derived._panseg_streaming_unet_metadata = {"unet": True}
    assert not is_streaming_unet_output(derived)
    unpickled = pickle.loads(pickle.dumps(lazy))
    assert not is_streaming_unet_output(unpickled)

    # Explicit metadata-only fix_layout propagation preserves provenance for
    # the reference path while a direct Dask derived expression does not.
    promoted = fix_layout(lazy, "ZYX", "CZYX")
    assert promoted is not lazy
    assert is_streaming_unet_output(promoted)
    assert not is_streaming_unet_output(lazy[None, ...])
    fixed_back = fix_layout(promoted, "CZYX", "ZYX")
    assert fixed_back is not promoted
    assert is_streaming_unet_output(fixed_back)

    # A forged attribute/metadata on an otherwise unmarked derived expression
    # is refused before any pixel read by the GASP admission check.
    boundary_source = SliceLoggedSource(_data_seekable_boundary())
    superpixels = _reference_labels()
    superpixel_source = SliceLoggedSource(superpixels)
    boundary_array = (boundary_source.to_dask(chunks=(1, 8, 10)) * 2).astype(np.float32)
    setattr(boundary_array, "_panseg_streaming_unet_output", True)
    properties = ImageProperties(
        name="forged_boundary",
        semantic_type=SemanticType.PREDICTION,
        voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
        original_voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
        image_layout=ImageLayout.ZYX,
    )
    boundary_image = PanSegImage(boundary_array, properties)
    superpixel_image = PanSegImage(
        superpixel_source.to_dask(chunks=(1, 8, 10)),
        ImageProperties(
            name="superpixels",
            semantic_type=SemanticType.SEGMENTATION,
            voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
            original_voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
            image_layout=ImageLayout.ZYX,
        ),
    )
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError):
            clustering_segmentation_task(
                image=boundary_image,
                over_segmentation=superpixel_image,
                mode="gasp",
                beta=REFERENCE_BETA,
                post_min_size=0,
            )
    assert boundary_source.request_count == 0
    assert superpixel_source.request_count == 0
    _release_chain((imported, prediction))


def _data_seekable_boundary() -> np.ndarray:
    return _reference_data()


def _reference_labels() -> np.ndarray:
    z, y, x = np.indices(REFERENCE_SHAPE)
    return (z * 20 + (y // 2) * 5 + (x // 2)).astype(np.uint32)


@pytest.mark.slow
def test_composite_aio_watershed_gasp_equivalence_and_superpixel_cleanup(
    monkeypatch,
):
    data, image, source = _aio_fixture()
    created_dirs = []
    real_mkdtemp = watershed_streaming_module.tempfile.mkdtemp

    def recording_mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        created_dirs.append(Path(path))
        return path

    monkeypatch.setattr(
        watershed_streaming_module.tempfile, "mkdtemp", recording_mkdtemp
    )
    projection_staging = _record_temp_artifacts(monkeypatch)["mkstemp"]
    params = {
        "nuclei": None,
        "stacked": True,
        "blockwise": False,
        "min_size": 2,
        "beta": 0.9,
        "mode": "gasp",
    }
    with streaming_mode(True), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        composite = aio_watershed_task(image=image, **params)
        assert composite.is_lazy
        assert composite.shape == data.shape
        assert composite.dtype == np.dtype("uint32")
        assert composite.name == "boundary_gasp"
        assert source.request_count == 0
        assert created_dirs == []
        assert projection_staging == []
        computed = np.asarray(composite.lazy_data)
    assert created_dirs
    assert all(not path.exists() for path in created_dirs)
    assert not any(path.exists() for path in projection_staging)
    assert source.request_count > 0
    full_volume = math.prod(data.shape)
    for region in source.requests:
        assert 0 < _region_volume(region, data.shape) < full_volume
        assert region[0].stop - region[0].start == 1

    eager_image = PanSegImage(np.asarray(data), image.properties)
    with streaming_mode(False), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = aio_watershed_task(image=eager_image, **params).get_data()
    np.testing.assert_array_equal(computed, expected)
    assert len(np.unique(computed)) > 1
    assert not np.any(computed == 0)
    composite.release_runtime_resources()
    gc.collect()
    assert all(not path.exists() for path in projection_staging)
