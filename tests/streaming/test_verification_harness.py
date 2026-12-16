"""Ticket 36: shared harness checks for mode, dispatch, executor and export.

Covers the seams owned by this ticket rather than algorithm parity suites:
workflow YAML save/load and headless streaming selection, representative
unsupported dispatch categories on both task entry paths, bounded timepoint
executor admission/pairing/release/progress rules, and failed or cancelled
streaming export publication/cleanup with a counting bounded sink.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from uuid import uuid4

import h5py
import numpy as np
import pytest
import yaml

import panseg.core.image as image_module
import panseg.io.adapters as adapters_module
import panseg.io.h5 as h5_module
from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
    save_image,
)
from panseg.core.streaming import (
    BUDGET_ENV_VAR,
    StreamingUnsupportedError,
    WorkingSet,
    check_working_set,
    is_streaming,
    streaming_mode,
)
from panseg.core.timepoint_executor import (
    BoundedTimepointExecutor,
    run_bounded_timepoints,
)
from panseg.headless.headless import run_headless_workflow
from panseg.io.adapters import register_streaming_writer
from panseg.io.h5 import H5StreamingReader
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.io_tasks import export_image_task, import_image_task
from panseg.tasks.prediction_tasks import biio_prediction_task
from panseg.tasks.segmentation_tasks import (
    clustering_segmentation_task,
    dt_watershed_task,
)
from panseg.tasks.workflow_handler import WorkflowHandler, workflow_handler
from tests.streaming.harness import (
    CountingBoundedWriterSink,
    SliceLoggedSource,
    counting_writer_factory,
)


@pytest.fixture(autouse=True)
def _clean_workflow():
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    yield
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)


@pytest.fixture
def restore_writer_registry():
    adapters_module._ensure_builtin_adapters()
    saved = dict(adapters_module._WRITER_SPECS)
    try:
        yield
    finally:
        adapters_module._WRITER_SPECS.clear()
        adapters_module._WRITER_SPECS.update(saved)


def _lazy_image(
    data,
    layout="ZYX",
    *,
    chunks=None,
    name="lazy",
    semantic_type=SemanticType.RAW,
    t_spacing=None,
):
    data = np.asarray(data)
    source = SliceLoggedSource(data)
    if chunks is None:
        chunks = tuple(max(1, size // 2) for size in data.shape)
    voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        original_voxel_size=voxel_size,
        image_layout=ImageLayout(layout),
        t_spacing=t_spacing,
    )
    return PanSegImage(source.to_dask(chunks=chunks), properties), source


def _write_h5(path, data, *, chunks, layout="ZYX"):
    with h5py.File(path, "w") as h5_file:
        dataset = h5_file.create_dataset("raw", data=np.asarray(data), chunks=chunks)
        dataset.attrs["axis_order"] = layout
        dataset.attrs["element_size_um"] = (0.5, 0.25, 0.125)
    return path


def _import_export_config(input_path, export_directory, *, streaming=None):
    config = {
        "infos": {
            "description": "Harness import/export workflow",
            "inputs_schema": {
                "input_path": {
                    "description": "Input HDF5",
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
        "list_tasks": [
            {
                "func": "import_image_task",
                "id": str(uuid4()),
                "images_inputs": {"input_path": "input_path"},
                "outputs": ["imported"],
                "parameters": {
                    "key": "raw",
                    "image_name": "imported",
                    "semantic_type": "raw",
                    "stack_layout": "ZYX",
                },
                "node_type": "root",
                "skip": False,
            },
            {
                "func": "export_image_task",
                "id": str(uuid4()),
                "images_inputs": {
                    "image": "imported",
                    "export_directory": "export_directory",
                    "name_pattern": "name_pattern",
                },
                "outputs": [],
                "parameters": {
                    "key": "raw",
                    "scale_to_origin": False,
                    "export_format": "h5",
                    "data_type": "float32",
                },
                "node_type": "leaf",
                "skip": False,
            },
        ],
    }
    if streaming is not None:
        config["streaming"] = streaming
    return config


def _reader_selection_bounded(selection, shape, chunks):
    full_volume = math.prod(shape)
    length_volume = 1
    for entry, extent, chunk in zip(selection, shape, chunks):
        start, stop, step = entry.indices(extent)
        length = len(range(start, stop, step))
        assert 0 < length <= min(extent, chunk)
        assert step == 1
        length_volume *= length
    assert 0 < length_volume < full_volume


def test_streaming_yaml_roundtrip_and_headless_replay_selection(tmp_path, monkeypatch):
    shape = (3, 5, 6)
    chunks = (2, 3, 4)
    rng = np.random.default_rng(36)
    data = rng.random(shape).astype(np.float32)
    data.flat[0] = 0.0
    data.flat[-1] = 1.0
    input_path = _write_h5(tmp_path / "input.h5", data, chunks=chunks)

    streaming_path = tmp_path / "streaming.yaml"
    streaming_config = _import_export_config(
        input_path, tmp_path / "streamed", streaming=True
    )
    streaming_path.write_text(yaml.safe_dump(streaming_config, sort_keys=False))

    loaded = WorkflowHandler().from_yaml(streaming_path)
    assert loaded.dag.streaming is True
    roundtrip_path = tmp_path / "roundtrip.yaml"
    loaded.save_to_yaml(roundtrip_path)
    assert yaml.safe_load(roundtrip_path.read_text())["streaming"] is True
    assert WorkflowHandler().from_yaml(roundtrip_path).dag.streaming is True

    legacy_path = tmp_path / "legacy.yaml"
    legacy_path.write_text("infos: {}\ninputs: {}\nlist_tasks: []\n")
    assert WorkflowHandler().from_yaml(legacy_path).dag.streaming is False
    eager_config = _import_export_config(input_path, tmp_path / "eager")
    eager_path = tmp_path / "eager.yaml"
    eager_path.write_text(yaml.safe_dump(eager_config, sort_keys=False))
    assert WorkflowHandler().from_yaml(eager_path).dag.streaming is False

    lazy_calls = []
    read_calls = []
    original_lazy = H5StreamingReader.lazy_array
    original_read = h5_module.read_h5_region

    def spy_lazy(self, *args, **kwargs):
        lazy_calls.append(self.path)
        return original_lazy(self, *args, **kwargs)

    def spy_read(path, key, selection):
        read_calls.append((path, key, selection))
        return original_read(path, key, selection)

    monkeypatch.setattr(H5StreamingReader, "lazy_array", spy_lazy)
    monkeypatch.setattr(h5_module, "read_h5_region", spy_read)
    with monkeypatch.context() as patch:
        patch.setattr(
            image_module,
            "smart_load_with_vs",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("streaming headless replay fell back to eager import")
            ),
        )
        run_headless_workflow(streaming_path)
    streamed_output = tmp_path / "streamed" / "result.h5"
    assert streamed_output.exists()
    assert lazy_calls == [input_path]
    assert read_calls
    for _path, _key, selection in read_calls:
        _reader_selection_bounded(selection, shape, chunks)

    lazy_calls.clear()
    read_calls.clear()
    eager_loads = []
    original_smart_load = image_module.smart_load_with_vs

    def spy_eager_load(*args, **kwargs):
        eager_loads.append("called")
        return original_smart_load(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(image_module, "smart_load_with_vs", spy_eager_load)
        run_headless_workflow(eager_path)
    eager_output = tmp_path / "eager" / "result.h5"
    assert eager_output.exists()
    assert eager_loads == ["called"]
    assert lazy_calls == []
    assert read_calls == []
    with (
        h5py.File(eager_output, "r") as eager_file,
        h5py.File(streamed_output, "r") as streamed_file,
    ):
        eager_dataset = eager_file["raw"]
        streamed_dataset = streamed_file["raw"]
        np.testing.assert_array_equal(streamed_dataset[...], eager_dataset[...])
        assert streamed_dataset.attrs["axis_order"] == "ZYX"


def _assert_both_paths_refuse(task_func, task_name, kwargs, reason_fragment):
    registered = workflow_handler.func_registry.get_func(task_name)
    for caller in (task_func, registered):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            caller(**kwargs)
        assert exc_info.value.task_name == task_name
        assert reason_fragment.lower() in exc_info.value.reason.lower()
        assert exc_info.value.reason


def test_unsupported_dispatch_cases_refuse_before_reads_no_fallback(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        PanSegImage,
        "get_data",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("unsupported streaming dispatch fell back to eager")
        ),
    )
    fallback_calls = []

    def fail_eager_load(*args, **kwargs):
        fallback_calls.append("eager")
        raise AssertionError("unsupported streaming import fell back to eager")

    monkeypatch.setattr(image_module, "smart_load_with_vs", fail_eager_load)

    with streaming_mode(True):
        # Deferred task with no streaming capability.
        yx_image, yx_source = _lazy_image(
            np.zeros((4, 5), dtype=np.float32), layout="YX", chunks=(2, 3)
        )
        _assert_both_paths_refuse(
            biio_prediction_task,
            "biio_prediction_task",
            {
                "image": yx_image,
                "model_id": "offline-not-a-real-model",
                "device": "cpu",
            },
            "not supported",
        )
        assert yx_source.request_count == 0

        # Deferred algorithm mode.
        shape = (3, 8, 10)
        boundary, boundary_source = _lazy_image(
            np.zeros(shape, dtype=np.float32),
            layout="ZYX",
            chunks=(1, 4, 5),
            semantic_type=SemanticType.PREDICTION,
        )
        superpixels, superpixel_source = _lazy_image(
            np.ones(shape, dtype=np.uint16),
            layout="ZYX",
            chunks=(1, 4, 5),
            semantic_type=SemanticType.SEGMENTATION,
        )
        _assert_both_paths_refuse(
            clustering_segmentation_task,
            "clustering_segmentation_task",
            {
                "image": boundary,
                "over_segmentation": superpixels,
                "mode": "multicut",
                "beta": 0.5,
                "post_min_size": 0,
            },
            "multicut",
        )
        assert boundary_source.request_count == 0
        assert superpixel_source.request_count == 0

        # Ineligible input layout: reader metadata refuses before reads.
        read_calls = []
        original_read = h5_module.read_h5_region

        def spy_read(path, key, selection):
            read_calls.append((path, key, selection))
            return original_read(path, key, selection)

        monkeypatch.setattr(h5_module, "read_h5_region", spy_read)
        wrong_layout_path = _write_h5(
            tmp_path / "wrong_layout.h5",
            np.zeros((3, 4, 5), dtype=np.float32),
            chunks=(2, 2, 3),
        )
        _assert_both_paths_refuse(
            import_image_task,
            "import_image_task",
            {
                "input_path": wrong_layout_path,
                "key": "raw",
                "image_name": "wrong_layout",
                "semantic_type": "raw",
                "stack_layout": "YX",
            },
            "layout",
        )
        assert read_calls == []

        # Existing destination is ineligible and untouched before any read.
        export_dir = tmp_path / "existing_export"
        export_dir.mkdir()
        existing_target = export_dir / "existing.h5"
        original_bytes = b"existing-destination"
        existing_target.write_bytes(original_bytes)
        export_image, export_source = _lazy_image(
            np.zeros((4, 6), dtype=np.float32),
            layout="YX",
            chunks=(2, 3),
        )
        _assert_both_paths_refuse(
            export_image_task,
            "export_image_task",
            {
                "image": export_image,
                "export_directory": export_dir,
                "name_pattern": "existing",
                "key": "unused",
                "scale_to_origin": False,
                "export_format": "h5",
                "data_type": "uint16",
            },
            "fresh destination",
        )
        assert export_source.request_count == 0
        assert existing_target.read_bytes() == original_bytes
        assert list(export_dir.iterdir()) == [existing_target]

        # Working unit over the configured budget.
        with monkeypatch.context() as patch:
            patch.setenv(BUDGET_ENV_VAR, "1")
            _assert_both_paths_refuse(
                dt_watershed_task,
                "dt_watershed_task",
                {
                    "image": boundary,
                    "stacked": True,
                    "blockwise": False,
                    "pixel_pitch": (1.0, 2.0, 3.0),
                },
                "host memory budget",
            )
        assert boundary_source.request_count == 0

        # Blockwise watershed is refused in streaming without mode fallback.
        _assert_both_paths_refuse(
            dt_watershed_task,
            "dt_watershed_task",
            {
                "image": boundary,
                "stacked": True,
                "blockwise": True,
                "pixel_pitch": (1.0, 2.0, 3.0),
            },
            "blockwise",
        )
        assert boundary_source.request_count == 0

    assert fallback_calls == []
    assert workflow_handler.dag.list_tasks == []


@dataclass
class _FrameResult:
    index: int
    value: object = None


class _Tracker:
    total = 0
    progress = 0


def test_bounded_timepoint_executor_admission_pairing_release_progress():
    first_data = np.arange(3 * 2 * 4 * 4, dtype=np.uint16).reshape(3, 2, 4, 4)
    second_data = first_data + 100
    first, first_source = _lazy_image(
        first_data,
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=2.0,
        name="first",
    )
    second, second_source = _lazy_image(
        second_data,
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=2.0,
        name="second",
    )
    still, still_source = _lazy_image(
        np.full((2, 4, 4), 7, dtype=np.uint16),
        layout="ZYX",
        chunks=(1, 2, 2),
        name="still",
    )

    tracker = _Tracker()
    executor = BoundedTimepointExecutor("harness_tp")
    plan = executor.plan(
        {"first": first, "second": second, "still": still}, broadcast=True
    )
    assert plan.n_timepoints == 3
    assert tracker.total == 0 and tracker.progress == 0
    assert (
        first_source.request_count
        == second_source.request_count
        == still_source.request_count
        == 0
    )

    events = []
    published = []
    still_ids = []
    admission_modes = []
    frame_modes = []

    def admission(index, frame_kwargs):
        admission_modes.append(is_streaming())
        check_working_set("harness_tp", WorkingSet(task_scratch=1))
        events.append(("admit", index))

    def frame_fn(**frame_kwargs):
        image = frame_kwargs["first"]
        index = int(image.name.rsplit("_t", 1)[1])
        second_image = frame_kwargs["second"]
        still_image = frame_kwargs["still"]
        frame_modes.append(is_streaming())
        still_ids.append(id(still_image))
        events.append(("read", index))
        value = (
            int(image.materialize_data()[0, 0, 0])
            + int(second_image.materialize_data()[0, 0, 0])
            + int(still_image.materialize_data()[0, 0, 0])
        )
        return _FrameResult(index, value)

    def publish(index, result):
        events.append(("publish", index))
        published.append((index, result.value))

    def release(result):
        events.append(("release", result.index))

    def progress(index):
        events.append(("progress", index))

    with streaming_mode(True):
        outcome = run_bounded_timepoints(
            "harness_tp",
            frame_fn,
            {"first": first, "second": second, "still": still},
            broadcast=True,
            max_in_flight=1,
            admission_check=admission,
            publish=publish,
            release=release,
            progress=progress,
            tracker=tracker,
        )
    assert outcome.completed == 3
    assert outcome.published == 3
    assert published == [(0, 107), (1, 171), (2, 235)]
    assert len(set(still_ids)) == 1
    assert admission_modes == [True, True, True]
    assert frame_modes == [True, True, True]
    expected_events = []
    for index in range(3):
        expected_events.extend(
            [
                ("admit", index),
                ("read", index),
                ("publish", index),
                ("release", index),
                ("progress", index),
            ]
        )
    assert events == expected_events
    assert tracker.total == 3 and tracker.progress == 3
    assert first_source.request_count > 0
    assert second_source.request_count > 0
    assert still_source.request_count > 0

    # Pairing, spacing and broadcast are enforced metadata-only before reads.
    first_source.reset()
    second_source.reset()
    still_source.reset()
    shorter_data = first_data[:2]
    shorter, shorter_source = _lazy_image(
        shorter_data,
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=2.0,
        name="shorter",
    )
    spaced, spaced_source = _lazy_image(
        first_data,
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=5.0,
        name="spaced",
    )
    with pytest.raises(ValueError, match="does not opt in to broadcasting"):
        run_bounded_timepoints(
            "mixed_probe", frame_fn, {"first": first, "still": still}
        )
    with pytest.raises(ValueError, match="different numbers of timepoints"):
        run_bounded_timepoints(
            "length_probe", frame_fn, {"first": first, "second": shorter}
        )
    with pytest.raises(ValueError, match="different t_spacing"):
        run_bounded_timepoints(
            "spacing_probe", frame_fn, {"first": first, "second": spaced}
        )
    assert (
        first_source.request_count
        == second_source.request_count
        == still_source.request_count
        == shorter_source.request_count
        == spaced_source.request_count
        == 0
    )

    # Admission at a later timepoint refuses before that frame's body reads.
    first_source.reset()
    second_source.reset()
    still_source.reset()
    refused_events = []

    def refusing_admission(index, frame_kwargs):
        refused_events.append(("admit", index))
        if index == 1:
            raise StreamingUnsupportedError("harness_tp", "frame 1 refused")

    def counted_frame_fn(**frame_kwargs):
        index = int(frame_kwargs["first"].name.rsplit("_t", 1)[1])
        refused_events.append(("read", index))
        frame_kwargs["first"].materialize_data()
        return _FrameResult(index)

    with streaming_mode(True), pytest.raises(StreamingUnsupportedError) as exc_info:
        BoundedTimepointExecutor(
            "harness_tp",
            admission_check=refusing_admission,
            release=lambda result: refused_events.append(("release", result.index)),
        ).run(
            counted_frame_fn,
            {"first": first, "second": second},
            broadcast=True,
            publish=lambda index, result: refused_events.append(("publish", index)),
        )
    assert exc_info.value.task_name == "harness_tp"
    assert refused_events == [
        ("admit", 0),
        ("read", 0),
        ("publish", 0),
        ("release", 0),
        ("admit", 1),
    ]
    assert ("read", 1) not in refused_events
    assert first_source.request_count > 0
    for region in first_source.requests:
        start, stop, _step = region[0].indices(first.shape[0])
        assert (start, stop) == (0, 1)


def test_failed_or_cancelled_streaming_export_publishes_nothing_and_keeps_existing(
    tmp_path, monkeypatch, restore_writer_registry
):
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    sentinel = export_dir / "keep.txt"
    sentinel.write_bytes(b"keep-existing")

    for error_kind, exception in (
        ("failure", RuntimeError("simulated counting sink failure")),
        ("cancellation", KeyboardInterrupt("simulated counting cancellation")),
    ):
        sink_factory = counting_writer_factory(
            chunk_shape=(2, 3),
            fail_at_write=1,
            failure_exception=exception,
        )
        format_name = f"counting_{error_kind}"
        register_streaming_writer(format_name, sink_factory, formats=(format_name,))
        image, source = _lazy_image(
            np.linspace(0.0, 1.0, 6 * 8, dtype=np.float32).reshape(6, 8),
            layout="YX",
            chunks=(2, 3),
        )
        target = export_dir / f"out_{error_kind}.{format_name}"
        with streaming_mode(True), pytest.raises(type(exception)):
            save_image(
                image,
                export_dir,
                f"out_{error_kind}",
                key="raw",
                scale_to_origin=False,
                export_format=format_name,
                data_type="uint16",
            )
        assert source.request_count > 0
        assert sink_factory.sinks
        sink = sink_factory.sinks[0]
        assert isinstance(sink, CountingBoundedWriterSink)
        assert not sink.published
        assert sink.aborted
        assert sink.writes
        assert sink.staging_path is None
        chunk_bytes = int(np.prod(sink.chunk_shape)) * np.dtype("uint16").itemsize
        assert sink.max_block_bytes <= chunk_bytes
        assert sink.max_in_flight_bytes <= sink.working_set().total_bytes
        assert all(not existed for existed in sink.target_existed_during_write)
        assert all(existed for existed in sink.staging_existed_during_write)
        assert not target.exists()
        assert sentinel.read_bytes() == b"keep-existing"
        assert sorted(export_dir.iterdir()) == [sentinel]

    # An existing target is refused before reads and left byte-identical.
    sink_factory = counting_writer_factory(chunk_shape=(2, 3))
    format_name = "counting_existing"
    register_streaming_writer(format_name, sink_factory, formats=(format_name,))
    existing_target = export_dir / f"existing.{format_name}"
    existing_target.write_bytes(b"existing-target")
    image, source = _lazy_image(
        np.zeros((4, 6), dtype=np.float32), layout="YX", chunks=(2, 3)
    )
    with streaming_mode(True):
        for caller in (
            export_image_task,
            workflow_handler.func_registry.get_func("export_image_task"),
        ):
            with pytest.raises(StreamingUnsupportedError) as exc_info:
                caller(
                    image=image,
                    export_directory=export_dir,
                    name_pattern="existing",
                    key="raw",
                    scale_to_origin=False,
                    export_format=format_name,
                    data_type="uint16",
                )
            assert exc_info.value.task_name == "export_image_task"
            assert "fresh destination" in exc_info.value.reason
    assert source.request_count == 0
    assert sink_factory.sinks == []
    assert existing_target.read_bytes() == b"existing-target"
    assert sorted(export_dir.iterdir()) == sorted([sentinel, existing_target])
