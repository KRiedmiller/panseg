"""Ticket 22: bounded timepoint executor and streaming @timepoint_map.

Covers admission-before-read, paired frame indexing, frame-count/spacing
checks, still-image broadcast, multi-output results, bounded in-flight work,
incremental release, progress only on completed frames, failure/cancellation
drain/discard/retain semantics, metadata-only no-split/no-read, lazy graph
construction with zero progress, and task-level streaming/eager parity.
"""

import threading
from dataclasses import dataclass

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
    check_working_set,
    is_streaming,
    streaming_mode,
)
from panseg.core.timepoint_executor import (
    BoundedTimepointExecutor,
    plan_timepoint_inputs,
    run_bounded_timepoints,
)
from panseg.io.voxelsize import VoxelSize
from panseg.tasks import task_tracker, timepoint_map
from panseg.tasks.workflow_handler import Task_message, workflow_handler
from tests.streaming.lazy_source import SliceLoggedSource


@dataclass
class _FrameResult:
    index: int
    payload: object = None


class _Tracker:
    total = 0
    progress = 0


def _make_lazy_image(
    data,
    layout="TYX",
    *,
    chunks=None,
    name="image",
    semantic_type=SemanticType.SEGMENTATION,
    t_spacing=None,
):
    data = np.asarray(data)
    source = SliceLoggedSource(data)
    if chunks is None:
        chunks = tuple(max(1, size // 2) for size in data.shape)
    array = source.to_dask(chunks=chunks)
    voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        original_voxel_size=voxel_size,
        image_layout=ImageLayout(layout),
        t_spacing=t_spacing,
    )
    return PanSegImage(array, properties), source


def _make_eager_image(
    data,
    layout="TYX",
    *,
    name="image",
    semantic_type=SemanticType.SEGMENTATION,
    t_spacing=None,
):
    voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        original_voxel_size=voxel_size,
        image_layout=ImageLayout(layout),
        t_spacing=t_spacing,
    )
    return PanSegImage(np.asarray(data), properties)


def _frame_index(image: PanSegImage) -> int:
    return int(image.name.rsplit("_t", 1)[1])


@task_tracker(
    streaming=StreamingCapability(
        axes={"TYX"}, check=lambda kwargs: WorkingSet(task_scratch=1)
    )
)
@timepoint_map
def streaming_scale_task(
    image: PanSegImage, factor: float = 2.0, _tracker=None
) -> PanSegImage:
    return image.derive_new(image.lazy_data * factor, name=f"{image.name}_scaled")


@task_tracker(streaming=StreamingCapability(check=lambda kwargs: WorkingSet()))
@timepoint_map
def streaming_multi_output_task(image: PanSegImage, _tracker=None) -> list[PanSegImage]:
    data = image.lazy_data
    return [
        image.derive_new(data + 1, name=f"{image.name}_plus"),
        image.derive_new(data * 2, name=f"{image.name}_double"),
    ]


@task_tracker(streaming=StreamingCapability(check=lambda kwargs: WorkingSet()))
@timepoint_map(broadcast=True)
def streaming_pair_task(
    image1: PanSegImage, image2: PanSegImage, _tracker=None
) -> PanSegImage:
    return image1.derive_new(
        image1.lazy_data + image2.lazy_data,
        name=f"{image1.name}_sum",
    )


@task_tracker(streaming=StreamingCapability(check=lambda kwargs: WorkingSet()))
@timepoint_map
def streaming_no_broadcast_task(
    image: PanSegImage, other: PanSegImage, _tracker=None
) -> PanSegImage:
    return image.derive_new(
        image.lazy_data + other.lazy_data, name=f"{image.name}_combined"
    )


@task_tracker(streaming=StreamingCapability(check=lambda kwargs: WorkingSet()))
@timepoint_map
def streaming_metadata_only_task(image: PanSegImage, _tracker=None) -> PanSegImage:
    return image.derive_new(image.lazy_data, name=f"{image.name}_metadata")


@task_tracker(streaming=StreamingCapability(check=lambda kwargs: WorkingSet()))
@timepoint_map
def streaming_message_at_second_task(
    image: PanSegImage, _tracker=None
) -> PanSegImage | Task_message:
    if _frame_index(image) == 1:
        try:
            raise ValueError("inner streaming failure at t1")
        except ValueError as error:
            return Task_message(str(error), name="streaming_message_at_second_task")
    return image.derive_new(image.lazy_data, name=f"{image.name}_ok")


@pytest.fixture(autouse=True)
def _clean_registry_dag():
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    yield
    registry = workflow_handler.func_registry
    funcs = dict(registry._funcs)
    capabilities = dict(registry._streaming_capabilities)
    registry._funcs.clear()
    registry._funcs.update(funcs)
    registry._streaming_capabilities.clear()
    registry._streaming_capabilities.update(capabilities)
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)


# --- BoundedTimepointExecutor unit tests ---


def test_executor_admission_check_runs_before_frame_read_and_stops_refusal():
    image, source = _make_lazy_image(
        np.arange(3 * 2 * 4 * 4, dtype=np.float32).reshape(3, 2, 4, 4),
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=1.0,
    )
    events = []
    published = []
    released = []

    def admission(index, frame_kwargs):
        events.append(("admit", index))
        if index == 1:
            raise StreamingUnsupportedError("probe_executor", "frame 1 refused")

    def frame_fn(**frame_kwargs):
        frame = frame_kwargs["image"]
        index = _frame_index(frame)
        events.append(("read", index))
        frame.materialize_data()
        return _FrameResult(index)

    executor = BoundedTimepointExecutor(
        "probe_executor",
        admission_check=admission,
        release=lambda result: released.append(result.index),
    )
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        executor.run(
            frame_fn,
            {"image": image},
            publish=lambda index, result: published.append(result.index),
        )
    assert exc_info.value.task_name == "probe_executor"
    assert exc_info.value.reason == "frame 1 refused"
    # Frame 1 admission refuses before frame 1's body can read pixels; no
    # later frame is admitted.
    assert events == [("admit", 0), ("read", 0), ("admit", 1)]
    assert published == [0]
    assert released == [0]
    assert source.request_count > 0
    for request in source.requests:
        start, stop, _step = request[0].indices(image.shape[0])
        assert (start, stop) == (0, 1)


def test_executor_propagates_streaming_context_into_frame_bodies_and_rechecks(
    monkeypatch,
):
    image, source = _make_lazy_image(
        np.zeros((2, 2, 4, 4), dtype=np.float32),
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=1.0,
    )
    admission_modes = []
    frame_modes = []

    def admission(index, frame_kwargs):
        admission_modes.append(is_streaming())

    def frame_fn(**frame_kwargs):
        frame_modes.append(is_streaming())
        # A metadata-only working-set recheck is only active in streaming mode.
        check_working_set("context_probe", WorkingSet(task_scratch=1))
        return _FrameResult(_frame_index(frame_kwargs["image"]))

    with streaming_mode(True):
        outcome = BoundedTimepointExecutor(
            "context_probe",
            max_in_flight=2,
            admission_check=admission,
        ).run(frame_fn, {"image": image})
    assert outcome.completed == 2
    assert admission_modes == [True, True]
    assert frame_modes == [True, True]
    assert source.request_count == 0

    # With streaming mode propagated to the worker, an over-budget check in
    # the frame body is enforced instead of silently no-oping in eager mode.
    monkeypatch.setenv("PANSEG_STREAMING_BUDGET_BYTES", "4")
    rejected_modes = []

    def recheck_fn(**frame_kwargs):
        rejected_modes.append(is_streaming())
        check_working_set("context_probe", WorkingSet(task_scratch=5))
        return _FrameResult(_frame_index(frame_kwargs["image"]))

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            BoundedTimepointExecutor("context_probe").run(recheck_fn, {"image": image})
    assert exc_info.value.task_name == "context_probe"
    assert rejected_modes == [True]


def test_executor_pairs_timepoints_by_index_and_broadcasts_still_inputs():
    first, first_source = _make_lazy_image(
        np.arange(3 * 2 * 4 * 4, dtype=np.uint16).reshape(3, 2, 4, 4),
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=2.0,
        name="first",
    )
    second, second_source = _make_lazy_image(
        (np.arange(3 * 2 * 4 * 4, dtype=np.uint16) + 100).reshape(3, 2, 4, 4),
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=2.0,
        name="second",
    )
    still, still_source = _make_lazy_image(
        np.full((2, 4, 4), 7, dtype=np.uint16),
        layout="ZYX",
        chunks=(2, 2, 2),
        name="still",
    )
    seen_names = []

    def frame_fn(**frame_kwargs):
        a = frame_kwargs["first"]
        b = frame_kwargs["second"]
        seen_names.append((a.name, b.name))
        return (
            int(a.materialize_data()[0, 0, 0]),
            int(b.materialize_data()[0, 0, 0]),
        )

    collected = run_bounded_timepoints(
        "pair_probe", frame_fn, {"first": first, "second": second}, collect=True
    ).collected
    assert seen_names == [
        ("first_t0", "second_t0"),
        ("first_t1", "second_t1"),
        ("first_t2", "second_t2"),
    ]
    assert collected == [(0, 100), (32, 132), (64, 164)]
    assert first_source.request_count > 0
    assert second_source.request_count > 0

    still_ids = []

    def broadcast_fn(**frame_kwargs):
        still_ids.append(id(frame_kwargs["still"]))
        return int(frame_kwargs["first"].materialize_data()[0, 0, 0]) + int(
            frame_kwargs["still"].materialize_data()[0, 0, 0]
        )

    broadcast_outcome = run_bounded_timepoints(
        "broadcast_probe",
        broadcast_fn,
        {"first": first, "still": still},
        broadcast=True,
        collect=True,
    )
    assert broadcast_outcome.collected == [7, 39, 71]
    assert len(set(still_ids)) == 1
    assert still_source.request_count > 0


def test_executor_rejects_mixed_still_without_broadcast_and_spacing_or_count_mismatch():
    first, first_source = _make_lazy_image(
        np.zeros((3, 2, 4, 4), dtype=np.float32),
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=2.0,
        name="first",
    )
    still, still_source = _make_lazy_image(
        np.zeros((2, 4, 4), dtype=np.float32),
        layout="ZYX",
        chunks=(2, 2, 2),
        name="still",
    )
    shorter, shorter_source = _make_lazy_image(
        np.zeros((2, 2, 4, 4), dtype=np.float32),
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=2.0,
        name="shorter",
    )
    different_spacing, spacing_source = _make_lazy_image(
        np.zeros((3, 2, 4, 4), dtype=np.float32),
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=5.0,
        name="spaced",
    )
    calls = []

    def frame_fn(**kwargs):
        calls.append(1)
        return None

    with pytest.raises(ValueError, match="does not opt in to broadcasting"):
        run_bounded_timepoints(
            "mixed_probe", frame_fn, {"first": first, "still": still}
        )
    with pytest.raises(ValueError, match="different numbers of timepoints"):
        run_bounded_timepoints(
            "length_probe", frame_fn, {"first": first, "shorter": shorter}
        )
    with pytest.raises(ValueError, match="different t_spacing"):
        run_bounded_timepoints(
            "spacing_probe",
            frame_fn,
            {"first": first, "spaced": different_spacing},
        )
    assert calls == []
    assert (
        first_source.request_count
        == still_source.request_count
        == shorter_source.request_count
        == spacing_source.request_count
        == 0
    )


def test_executor_multi_output_results_and_collection():
    image, _source = _make_lazy_image(
        np.zeros((2, 4, 4), dtype=np.float32), chunks=(1, 2, 2), t_spacing=1.0
    )
    published = []

    def frame_fn(**kwargs):
        return (_FrameResult(0, "a"), _FrameResult(1, "b"))

    outcome = BoundedTimepointExecutor("multi_probe").run(
        frame_fn,
        {"image": image},
        publish=lambda index, result: published.append(result),
        collect=True,
    )
    assert outcome.completed == 2
    assert outcome.published == 2
    assert len(outcome.collected) == 2
    assert all(isinstance(result, tuple) and len(result) == 2 for result in published)
    assert outcome.collected == published


def test_executor_bounds_frames_in_flight_and_releases_incrementally():
    image, source = _make_lazy_image(
        np.zeros((4, 2, 4, 4), dtype=np.float32),
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=1.0,
    )
    events = []
    active = 0
    max_active = 0
    lock = threading.Lock()
    barrier = threading.Barrier(2, timeout=5)

    def concurrent_fn(**frame_kwargs):
        nonlocal active, max_active
        index = _frame_index(frame_kwargs["image"])
        with lock:
            active += 1
            max_active = max(max_active, active)
        events.append(("run", index))
        if index < 2:
            barrier.wait()
        with lock:
            active -= 1
        return _FrameResult(index)

    executor = BoundedTimepointExecutor(
        "bounded_probe",
        max_in_flight=2,
        release=lambda result: events.append(("release", result.index)),
    )
    outcome = executor.run(
        concurrent_fn,
        {"image": image},
        publish=lambda index, result: events.append(("publish", index)),
    )
    assert outcome.completed == 4
    assert max_active <= 2
    assert max_active == 2
    assert sorted(
        result_index for kind, result_index in events if kind == "publish"
    ) == [
        0,
        1,
        2,
        3,
    ]
    assert sorted(
        result_index for kind, result_index in events if kind == "release"
    ) == [
        0,
        1,
        2,
        3,
    ]

    ordered_events = []
    ordered_released = []

    sequential = BoundedTimepointExecutor(
        "sequential_probe",
        max_in_flight=1,
        release=lambda result: ordered_released.append(result.index),
    )

    def sequential_fn(**frame_kwargs):
        index = _frame_index(frame_kwargs["image"])
        ordered_events.append(("run", index))
        return _FrameResult(index)

    sequential.run(
        sequential_fn,
        {"image": image},
        publish=lambda index, result: ordered_events.append(("publish", index)),
    )
    assert ordered_released == [0, 1, 2, 3]
    # For every frame, release happens after publish and before the next run
    # is admitted (max_in_flight=1).
    assert ordered_events == [
        ("run", 0),
        ("publish", 0),
        ("run", 1),
        ("publish", 1),
        ("run", 2),
        ("publish", 2),
        ("run", 3),
        ("publish", 3),
    ]
    assert source.request_count == 0


@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt])
def test_executor_failure_or_cancellation_stops_admission_and_retains_published(
    error_type,
):
    image, _source = _make_lazy_image(
        np.zeros((3, 2, 4, 4), dtype=np.float32),
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=1.0,
    )
    admitted = []
    run_indices = []
    published = []
    released = []
    events = []
    tracker = _Tracker()

    def admission(index, frame_kwargs):
        admitted.append(index)

    def frame_fn(**frame_kwargs):
        index = _frame_index(frame_kwargs["image"])
        run_indices.append(index)
        if index == 1:
            if error_type is ValueError:
                raise error_type("boom at t1")
            raise error_type("cancel at t1")
        return _FrameResult(index)

    executor = BoundedTimepointExecutor(
        "failure_probe",
        admission_check=admission,
        release=lambda result: released.append(result.index),
    )

    def publish(index, result):
        published.append(index)
        events.append(("publish", index))

    with pytest.raises(error_type):
        executor.run(
            frame_fn,
            {"image": image},
            publish=publish,
            progress=lambda index: events.append(("progress", index)),
            tracker=tracker,
        )
    assert admitted == [0, 1]
    assert run_indices == [0, 1]
    assert published == [0]
    assert released == [0]
    assert tracker.total == 3
    assert tracker.progress == 1
    assert events == [("publish", 0), ("progress", 0)]


def test_executor_drains_pending_discards_unpublished_and_skips_later_admission():
    image, _source = _make_lazy_image(
        np.zeros((3, 2, 4, 4), dtype=np.float32),
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=1.0,
    )
    second_started = threading.Event()
    admitted = []
    published = []
    released = []

    def admission(index, frame_kwargs):
        admitted.append(index)

    def frame_fn(**frame_kwargs):
        index = _frame_index(frame_kwargs["image"])
        if index == 0:
            assert second_started.wait(timeout=5)
            raise ValueError("first frame fails after second started")
        if index == 1:
            second_started.set()
            return _FrameResult(index)
        raise AssertionError("frame 2 must not be admitted or run")

    executor = BoundedTimepointExecutor(
        "drain_probe",
        max_in_flight=2,
        admission_check=admission,
        release=lambda result: released.append(result.index),
    )
    with pytest.raises(ValueError, match="first frame fails"):
        executor.run(
            frame_fn,
            {"image": image},
            publish=lambda index, result: published.append(index),
        )
    assert admitted == [0, 1]
    assert published == []
    # Frame 1 finished in flight but was unpublished; it is drained/discarded.
    assert released == [1]


def test_executor_task_message_result_stops_and_returns_stopped_result():
    image, _source = _make_lazy_image(
        np.zeros((3, 2, 4, 4), dtype=np.float32),
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=1.0,
    )
    admitted = []
    published = []
    released = []
    tracker = _Tracker()

    def frame_fn(**frame_kwargs):
        index = _frame_index(frame_kwargs["image"])
        if index == 1:
            try:
                raise ValueError("inner failure")
            except ValueError as error:
                return Task_message(str(error), name="probe")
        return _FrameResult(index)

    executor = BoundedTimepointExecutor(
        "message_probe",
        admission_check=lambda index, kwargs: admitted.append(index),
        release=lambda result: (
            released.append(result.index) if isinstance(result, _FrameResult) else None
        ),
    )
    outcome = executor.run(
        frame_fn,
        {"image": image},
        publish=lambda index, result: published.append(index),
        tracker=tracker,
        progress=None,
    )
    assert isinstance(outcome.stopped_result, Task_message)
    assert outcome.stopped_result.message == "inner failure"
    assert admitted == [0, 1]
    assert published == [0]
    assert released == [0]
    assert outcome.completed == 1
    assert tracker.progress == 1


def test_executor_releases_at_most_once_when_progress_fails():
    image, _source = _make_lazy_image(
        np.zeros((2, 2, 4, 4), dtype=np.float32),
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=1.0,
    )
    released = []

    class FailingProgressTracker:
        total = 0

        def __init__(self):
            self._progress = 0

        @property
        def progress(self):
            return self._progress

        @progress.setter
        def progress(self, value):
            raise RuntimeError("progress failed")

    def frame_fn(**frame_kwargs):
        return _FrameResult(_frame_index(frame_kwargs["image"]))

    executor = BoundedTimepointExecutor(
        "progress_failure_probe",
        release=lambda result: released.append(result.index),
    )
    with pytest.raises(RuntimeError, match="progress failed"):
        executor.run(
            frame_fn,
            {"image": image},
            tracker=FailingProgressTracker(),
        )
    # The result was released once before tracker.progress raised; the error
    # cleanup must not release it a second time.
    assert released == [0]


def test_executor_releases_at_most_once_when_release_fails():
    image, _source = _make_lazy_image(
        np.zeros((2, 2, 4, 4), dtype=np.float32),
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=1.0,
    )
    release_calls = []

    def failing_release(result):
        release_calls.append(result.index)
        raise RuntimeError("release failed")

    def frame_fn(**frame_kwargs):
        return _FrameResult(_frame_index(frame_kwargs["image"]))

    executor = BoundedTimepointExecutor(
        "release_failure_probe",
        release=failing_release,
    )
    with pytest.raises(RuntimeError, match="release failed"):
        executor.run(frame_fn, {"image": image})
    # A release callback that raised was still attempted once; the competing
    # error path must not call it again.
    assert release_calls == [0]


def test_executor_progress_reports_completed_frames_and_graph_planning_is_zero():
    image, source = _make_lazy_image(
        np.zeros((3, 2, 4, 4), dtype=np.float32),
        layout="TZYX",
        chunks=(1, 1, 2, 2),
        t_spacing=1.0,
    )
    tracker = _Tracker()
    plan = plan_timepoint_inputs({"image": image}, task_name="progress_probe")
    assert plan.n_timepoints == 3
    assert source.request_count == 0
    assert tracker.total == 0 and tracker.progress == 0

    progress_events = []

    def frame_fn(**frame_kwargs):
        return _FrameResult(_frame_index(frame_kwargs["image"]))

    outcome = BoundedTimepointExecutor("progress_probe").run(
        frame_fn,
        {"image": image},
        publish=lambda index, result: progress_events.append(("publish", index)),
        progress=lambda index: progress_events.append(("progress", index)),
        tracker=tracker,
    )
    assert outcome.completed == 3
    assert tracker.total == 3 and tracker.progress == 3
    assert progress_events == [
        ("publish", 0),
        ("progress", 0),
        ("publish", 1),
        ("progress", 1),
        ("publish", 2),
        ("progress", 2),
    ]
    assert source.request_count == 0


# --- Task-level streaming @timepoint_map behavior ---


def test_task_level_streaming_lazy_parity_zero_progress_and_zero_reads():
    data = np.arange(3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4)
    lazy_image, source = _make_lazy_image(
        data, chunks=(1, 2, 2), t_spacing=2.0, name="input"
    )
    eager_image = _make_eager_image(data, t_spacing=2.0, name="input")

    with streaming_mode(False):
        eager = streaming_scale_task(image=eager_image, factor=3.0)
    assert not eager.is_lazy

    tracker = _Tracker()
    with streaming_mode(True):
        streamed = streaming_scale_task(image=lazy_image, factor=3.0, _tracker=tracker)
    assert streamed.is_lazy
    assert streamed.image_layout == ImageLayout.TYX
    assert streamed.shape == (3, 4, 4)
    assert streamed.name == eager.name == "input_scaled"
    assert streamed.properties.t_spacing == 2.0
    assert source.request_count == 0
    assert tracker.progress == 0
    assert tracker.total == 3
    np.testing.assert_array_equal(streamed.lazy_data.compute(), eager.get_data())
    assert source.request_count > 0
    assert all(
        not (
            request[0].start == 0
            and request[0].stop == data.shape[0]
            and request[1].start == 0
            and request[1].stop == data.shape[1]
            and request[2].start == 0
            and request[2].stop == data.shape[2]
        )
        for request in source.requests
    )


def test_task_level_streaming_multi_output_and_broadcast_parity():
    data = np.arange(2 * 4 * 4, dtype=np.float32).reshape(2, 4, 4)
    first, first_source = _make_lazy_image(
        data, chunks=(1, 2, 2), t_spacing=3.0, name="first"
    )
    second_data = np.arange(2 * 4 * 4, dtype=np.float32).reshape(2, 4, 4) + 10
    second, second_source = _make_lazy_image(
        second_data, chunks=(1, 2, 2), t_spacing=3.0, name="second"
    )
    still_data = np.full((4, 4), 5, dtype=np.float32)
    still, still_source = _make_lazy_image(
        still_data, layout="YX", chunks=(2, 2), name="still"
    )

    with streaming_mode(True):
        multiple = streaming_multi_output_task(image=first)
        summed = streaming_pair_task(image1=first, image2=second)
        broadcast = streaming_pair_task(image1=first, image2=still)
    assert len(multiple) == 2
    assert all(image.is_lazy for image in multiple)
    assert multiple[0].name == "first_plus"
    assert multiple[1].name == "first_double"
    assert multiple[0].properties.t_spacing == 3.0
    assert summed.is_lazy and summed.name == "first_sum"
    assert broadcast.is_lazy and broadcast.name == "first_sum"
    assert broadcast.properties.t_spacing == 3.0
    assert first_source.request_count == second_source.request_count == 0
    assert still_source.request_count == 0

    with streaming_mode(False):
        eager_multiple = streaming_multi_output_task(
            image=_make_eager_image(data, t_spacing=3.0, name="first")
        )
        eager_summed = streaming_pair_task(
            image1=_make_eager_image(data, t_spacing=3.0, name="first"),
            image2=_make_eager_image(second_data, t_spacing=3.0, name="second"),
        )
        eager_broadcast = streaming_pair_task(
            image1=_make_eager_image(data, t_spacing=3.0, name="first"),
            image2=_make_eager_image(still_data, layout="YX", name="still"),
        )
    np.testing.assert_array_equal(
        multiple[0].lazy_data.compute(), eager_multiple[0].get_data()
    )
    np.testing.assert_array_equal(
        multiple[1].lazy_data.compute(), eager_multiple[1].get_data()
    )
    np.testing.assert_array_equal(summed.lazy_data.compute(), eager_summed.get_data())
    np.testing.assert_array_equal(
        broadcast.lazy_data.compute(), eager_broadcast.get_data()
    )


def test_task_level_streaming_pairing_checks_before_frame_bodies():
    data = np.arange(3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4)
    first, first_source = _make_lazy_image(
        data, chunks=(1, 2, 2), t_spacing=1.0, name="first"
    )
    shorter, shorter_source = _make_lazy_image(
        data[:2], chunks=(1, 2, 2), t_spacing=1.0, name="shorter"
    )
    spaced, spaced_source = _make_lazy_image(
        data, chunks=(1, 2, 2), t_spacing=5.0, name="spaced"
    )
    still, still_source = _make_lazy_image(
        np.zeros((4, 4), dtype=np.float32), layout="YX", chunks=(2, 2), name="still"
    )
    registered = workflow_handler.func_registry.get_func("streaming_pair_task")
    no_broadcast = workflow_handler.func_registry.get_func(
        "streaming_no_broadcast_task"
    )
    with streaming_mode(True):
        with pytest.raises(ValueError, match="different numbers of timepoints"):
            registered(image1=first, image2=shorter)
        with pytest.raises(ValueError, match="different t_spacing"):
            registered(image1=first, image2=spaced)
        with pytest.raises(ValueError, match="does not opt in to broadcasting"):
            no_broadcast(image=first, other=still)
    assert (
        first_source.request_count
        == shorter_source.request_count
        == spaced_source.request_count
        == still_source.request_count
        == 0
    )


def test_task_level_metadata_only_streaming_does_not_split_or_read(
    monkeypatch,
):
    data = np.arange(3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4)
    image, source = _make_lazy_image(
        data, chunks=(1, 2, 2), t_spacing=4.0, name="metadata"
    )

    def fail_split(*args, **kwargs):
        raise AssertionError("metadata-only streaming must not split timepoints")

    def fail_materialize(*args, **kwargs):
        raise AssertionError("metadata-only streaming must not materialize pixels")

    monkeypatch.setattr(PanSegImage, "split_timepoints", fail_split)
    monkeypatch.setattr(PanSegImage, "materialize_data", fail_materialize)
    tracker = _Tracker()
    with streaming_mode(True):
        result = streaming_metadata_only_task(image=image, _tracker=tracker)
    assert result.is_lazy
    assert result.image_layout == ImageLayout.TYX
    assert result.shape == (3, 4, 4)
    assert result.name == "metadata_metadata"
    assert result.properties.t_spacing == 4.0
    assert source.request_count == 0
    assert tracker.progress == 0
    assert tracker.total == 3
    np.testing.assert_array_equal(result.lazy_data.compute(), data)
    assert source.request_count > 0


def test_task_level_streaming_task_message_stops_and_discards_unpublished():
    data = np.arange(3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4)
    image, source = _make_lazy_image(
        data, chunks=(1, 2, 2), t_spacing=1.0, name="message"
    )
    tracker = _Tracker()
    with streaming_mode(True):
        result = streaming_message_at_second_task(image=image, _tracker=tracker)
    assert isinstance(result, Task_message)
    assert result.message == "inner streaming failure at t1"
    assert source.request_count == 0
    assert tracker.progress == 0
    assert workflow_handler.dag.list_tasks == []
