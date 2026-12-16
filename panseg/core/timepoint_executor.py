"""Bounded timepoint execution seam for streaming workflows.

The executor owns the rules shared by frame-mapped streaming tasks:

* input pairing is resolved metadata-only before any frame work: every
  timeseries input must have the same timepoint count and time spacing, a
  still input next to a timeseries is rejected unless the caller opted in to
  broadcasting it over every timepoint, and each frame is built from a
  non-computing timepoint view of every timeseries input;
* each admitted timepoint is checked through the optional admission callback
  *before* the frame body runs (and therefore before any pixel read or
  allocation it performs);
* a bounded number of timepoints are in flight; completed frame results are
  published in index order through the optional publisher and then released
  unless retained through the release callback or requested collection;
* progress is reported only after a frame has completed (and been published
  when a publisher is supplied), never while planning or constructing a lazy
  graph;
* on failure, cancellation or a failure result (such as a ``Task_message``)
  new timepoints stop being admitted, already in-flight work is drained
  safely, unpublished results are discarded and previously published results
  remain published.

Later streaming algorithm tickets compose their per-frame work through
:class:`BoundedTimepointExecutor` (or :func:`iter_timepoint_frames`) and
:func:`plan_timepoint_inputs`; frame-mapped tasks reach it automatically
through ``@timepoint_map`` in streaming mode.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from functools import partial
from typing import Any

from panseg.core.image import PanSegImage


@dataclass(frozen=True)
class TimepointPlan:
    """Metadata-only plan for processing a task invocation per timepoint."""

    task_name: str
    n_timepoints: int
    shared_t_spacing: float | None
    timeseries_inputs: dict[str, PanSegImage]
    still_inputs: dict[str, PanSegImage]
    has_timeseries: bool


def plan_timepoint_inputs(
    kwargs: Mapping[str, Any],
    *,
    task_name: str,
    broadcast: bool = False,
) -> TimepointPlan:
    """Validate frame-pairing metadata before any timepoint is split or read.

    A still-only invocation yields one frame and passes through unchanged. A
    timeseries invocation enforces the existing equal-frame-count and
    equal-spacing checks; mixed still/timeseries inputs require ``broadcast``.
    No pixel data is touched and no timepoint views are materialized.
    """
    images = {
        name: value for name, value in kwargs.items() if isinstance(value, PanSegImage)
    }
    timeseries_inputs = {
        name: image for name, image in images.items() if image.is_timeseries
    }
    still_inputs = {
        name: image for name, image in images.items() if not image.is_timeseries
    }
    if not timeseries_inputs:
        return TimepointPlan(
            task_name=str(task_name),
            n_timepoints=1,
            shared_t_spacing=None,
            timeseries_inputs={},
            still_inputs=still_inputs,
            has_timeseries=False,
        )

    t_lengths = {
        name: image.shape[image.time_axis]  # type: ignore[index]
        for name, image in timeseries_inputs.items()
    }
    if len(set(t_lengths.values())) > 1:
        raise ValueError(
            f"Time series inputs to {task_name} have different numbers of "
            "timepoints: " + ", ".join(f"{name}={n}" for name, n in t_lengths.items())
        )
    n_timepoints = next(iter(t_lengths.values()))

    t_spacings = {
        name: image.properties.t_spacing for name, image in timeseries_inputs.items()
    }
    if len(set(t_spacings.values())) > 1:
        raise ValueError(
            f"Time series inputs to {task_name} have different t_spacing "
            "(seconds, None = unknown): "
            + ", ".join(f"{name}={spacing}" for name, spacing in t_spacings.items())
        )
    shared_t_spacing = next(iter(t_spacings.values()))

    if still_inputs and not broadcast:
        raise ValueError(
            f"Task {task_name} mixes timeseries and still image inputs: "
            f"{sorted(still_inputs)}. It does not opt in to broadcasting a "
            "still image to every timepoint."
        )
    return TimepointPlan(
        task_name=str(task_name),
        n_timepoints=n_timepoints,
        shared_t_spacing=shared_t_spacing,
        timeseries_inputs=timeseries_inputs,
        still_inputs=still_inputs,
        has_timeseries=True,
    )


def _build_frame_kwargs(
    plan: TimepointPlan, kwargs: Mapping[str, Any], index: int
) -> dict[str, Any]:
    if not plan.has_timeseries:
        return dict(kwargs)
    frame_kwargs = dict(kwargs)
    for name, image in plan.timeseries_inputs.items():
        timepoint = image.timepoint_view(index)
        timepoint.set_t_spacing(plan.shared_t_spacing)
        frame_kwargs[name] = timepoint
    # Still inputs stay as they are (explicit broadcast opt-in was checked).
    return frame_kwargs


def _is_task_message(result: Any) -> bool:
    # Local import avoids a core -> tasks import cycle at module load.
    try:
        from panseg.tasks.workflow_handler import Task_message
    except Exception:  # pragma: no cover - defensive for partial imports
        return False
    return isinstance(result, Task_message)


@dataclass
class TimepointExecutionResult:
    """Outcome of one bounded timepoint execution run."""

    n_timepoints: int
    completed: int = 0
    published: int = 0
    stopped_result: Any | None = None
    collected: list[Any] | None = None


@dataclass
class BoundedTimepointExecutor:
    """Run a frame body over timepoints with bounded work in flight.

    Args:
        task_name: Name used in refusal/error messages and progress hooks.
        max_in_flight: Maximum number of admitted frame bodies executing or
            awaiting ordered publication at once. Must be at least one.
        admission_check: Optional callback ``(index, frame_kwargs) -> None``
            called for every timepoint before its frame body is submitted or
            runs. Raising a streaming refusal stops admission and triggers the
            failure cleanup rules.
        release: Optional callback called with a frame result when the
            executor drops its reference (after publication without
            collection, or when discarding unpublished/drained results).
            Returned collected results and a stopped failure result are not
            released because the caller owns them.
    """

    task_name: str
    max_in_flight: int = 1
    admission_check: Callable[[int, Mapping[str, Any]], None] | None = None
    release: Callable[[Any], None] | None = None

    def __post_init__(self) -> None:
        if int(self.max_in_flight) < 1:
            raise ValueError("max_in_flight must be at least 1")
        self.max_in_flight = int(self.max_in_flight)

    def plan(
        self,
        kwargs: Mapping[str, Any],
        *,
        broadcast: bool = False,
    ) -> TimepointPlan:
        return plan_timepoint_inputs(
            kwargs, task_name=self.task_name, broadcast=broadcast
        )

    def iter_frames(
        self,
        kwargs: Mapping[str, Any],
        *,
        broadcast: bool = False,
    ) -> Iterator[tuple[int, dict[str, Any]]]:
        """Yield admitted ``(index, frame_kwargs)`` pairs one at a time.

        The plan is validated once metadata-only before the first yield, and
        the admission callback runs immediately before each frame is yielded.
        This is the seam used by lazy graph builders that compose per-frame
        work without executing or splitting pixel data upfront.
        """
        plan = self.plan(kwargs, broadcast=broadcast)
        for index in range(plan.n_timepoints):
            frame_kwargs = _build_frame_kwargs(plan, kwargs, index)
            if self.admission_check is not None:
                self.admission_check(index, frame_kwargs)
            yield index, frame_kwargs

    def _discard(self, result: Any) -> None:
        if self.release is not None:
            self.release(result)

    def _discard_safely(self, result: Any) -> None:
        """Release a discarded result without masking the primary failure."""
        try:
            self._discard(result)
        except BaseException:
            pass

    def run(
        self,
        frame_fn: Callable[..., Any],
        kwargs: Mapping[str, Any],
        *,
        broadcast: bool = False,
        publish: Callable[[int, Any], None] | None = None,
        collect: bool = False,
        progress: Callable[[int], None] | None = None,
        tracker: Any | None = None,
        failure_result: Callable[[Any], bool] | None = _is_task_message,
    ) -> TimepointExecutionResult:
        """Execute ``frame_fn`` over all timepoints with bounded in-flight work.

        Outcomes are published in index order. Progress (``progress`` and
        ``tracker.progress``) advances only after a frame completes and, when
        given, its publisher succeeds. On a raised exception or
        ``KeyboardInterrupt`` pending futures are cancelled/drained, their
        results discarded and the exception propagates; on a result matched by
        ``failure_result`` the same cleanup happens, the failure result is
        returned in ``stopped_result`` and later frames are never admitted.

        Frame bodies run on worker threads with a per-submission copy of the
        caller's context, so context variables such as streaming mode are
        visible and working-set rechecks inside a frame behave as at dispatch.

        ``failure_result`` classifies a frame result as a failure. It defaults
        to :func:`_is_task_message`; passing ``None`` selects that same default
        rather than disabling failure-result detection. Pass a predicate that
        always returns ``False`` to disable it explicitly.
        """
        plan = self.plan(kwargs, broadcast=broadcast)
        outcome = TimepointExecutionResult(
            n_timepoints=plan.n_timepoints,
            collected=[] if collect else None,
        )
        if tracker is not None:
            tracker.total = plan.n_timepoints
        if failure_result is None:
            failure_result = _is_task_message

        pending: deque[tuple[int, Future[Any]]] = deque()
        next_index = 0

        def submit_available(pool: ThreadPoolExecutor) -> None:
            nonlocal next_index
            while next_index < plan.n_timepoints and len(pending) < self.max_in_flight:
                index = next_index
                frame_kwargs = _build_frame_kwargs(plan, kwargs, index)
                if self.admission_check is not None:
                    # Admission always happens before this frame body can read.
                    self.admission_check(index, frame_kwargs)
                # ThreadPoolExecutor workers start with a fresh context; copy
                # the submitting context so context variables (notably
                # streaming mode for working-set rechecks) reach frame bodies.
                context = copy_context()
                future = pool.submit(context.run, partial(frame_fn, **frame_kwargs))
                pending.append((index, future))
                next_index += 1

        def drain_pending(pool: ThreadPoolExecutor) -> None:
            while pending:
                _index, future = pending.popleft()
                if future.cancel():
                    continue
                try:
                    result = future.result()
                except BaseException:
                    continue
                self._discard_safely(result)
                result = None
                del future

        pool = ThreadPoolExecutor(max_workers=self.max_in_flight)
        try:
            submit_available(pool)
            while pending:
                index, future = pending.popleft()
                try:
                    result = future.result()
                finally:
                    del future
                if failure_result is not None and failure_result(result):
                    outcome.stopped_result = result
                    drain_pending(pool)
                    return outcome
                released = False
                try:
                    if publish is not None:
                        publish(index, result)
                    outcome.completed += 1
                    outcome.published += 1
                    if collect:
                        outcome.collected.append(result)  # type: ignore[union-attr]
                    else:
                        # Mark before invoking release: a release callback that
                        # raises was still attempted and must not be retried by
                        # the error path below.
                        released = True
                        self._discard(result)
                    if tracker is not None:
                        tracker.progress += 1
                    if progress is not None:
                        progress(index)
                except BaseException:
                    if not released:
                        released = True
                        self._discard_safely(result)
                    raise
                finally:
                    result = None
                # A later in-flight timepoint may already have failed; do not
                # admit any new timepoint once that is known.
                for pending_index, pending_future in list(pending):
                    if not pending_future.done():
                        continue
                    pending_error = pending_future.exception()
                    if pending_error is not None:
                        raise pending_error
                    pending_result = pending_future.result()
                    if failure_result is not None and failure_result(pending_result):
                        pending.remove((pending_index, pending_future))
                        outcome.stopped_result = pending_result
                        drain_pending(pool)
                        return outcome
                submit_available(pool)
            return outcome
        except BaseException:
            drain_pending(pool)
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)


def run_bounded_timepoints(
    task_name: str,
    frame_fn: Callable[..., Any],
    kwargs: Mapping[str, Any],
    *,
    broadcast: bool = False,
    max_in_flight: int = 1,
    admission_check: Callable[[int, Mapping[str, Any]], None] | None = None,
    publish: Callable[[int, Any], None] | None = None,
    release: Callable[[Any], None] | None = None,
    collect: bool = False,
    progress: Callable[[int], None] | None = None,
    tracker: Any | None = None,
    failure_result: Callable[[Any], bool] | None = _is_task_message,
) -> TimepointExecutionResult:
    """Convenience wrapper creating and running a bounded timepoint executor.

    ``failure_result`` has the same semantics as in
    :meth:`BoundedTimepointExecutor.run`: the default and ``None`` both use the
    ``Task_message`` classifier; pass ``lambda result: False`` to disable it.
    """
    executor = BoundedTimepointExecutor(
        task_name,
        max_in_flight=max_in_flight,
        admission_check=admission_check,
        release=release,
    )
    return executor.run(
        frame_fn,
        kwargs,
        broadcast=broadcast,
        publish=publish,
        collect=collect,
        progress=progress,
        tracker=tracker,
        failure_result=failure_result,
    )


__all__ = [
    "BoundedTimepointExecutor",
    "TimepointExecutionResult",
    "TimepointPlan",
    "iter_timepoint_frames",
    "plan_timepoint_inputs",
    "run_bounded_timepoints",
]


def iter_timepoint_frames(
    kwargs: Mapping[str, Any],
    *,
    task_name: str,
    broadcast: bool = False,
    admission_check: Callable[[int, Mapping[str, Any]], None] | None = None,
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Module-level convenience wrapper around ``iter_frames``."""
    executor = BoundedTimepointExecutor(task_name, admission_check=admission_check)
    yield from executor.iter_frames(kwargs, broadcast=broadcast)
