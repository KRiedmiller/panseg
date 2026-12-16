import math

import dask.array as da
import numpy as np
import pytest

import panseg.core.streaming as streaming_module
from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
)
from panseg.core.streaming import (
    BUDGET_ENV_VAR,
    DEFAULT_FALLBACK_BUDGET_BYTES,
    DeviceWorkingSet,
    StreamingCapability,
    StreamingUnsupportedError,
    WorkingSet,
    check_device_working_set,
    check_working_set,
    host_memory_budget,
    max_chunk_bytes,
    remaining_host_memory,
    streaming_mode,
)
from panseg.io.voxelsize import VoxelSize
from panseg.tasks import task_tracker, timepoint_map
from panseg.tasks.io_tasks import export_image_task, merge_channels_task
from panseg.tasks.workflow_handler import workflow_handler
from tests.streaming.lazy_source import SliceLoggedSource


@pytest.fixture(autouse=True)
def _clean_task_registry_and_dag():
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
    data: np.ndarray,
    layout: str = "YX",
    *,
    chunks=None,
    name: str = "lazy",
    semantic_type: SemanticType = SemanticType.RAW,
    t_spacing: float | None = None,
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
        image_layout=ImageLayout(layout),
        original_voxel_size=voxel_size,
        t_spacing=t_spacing,
    )
    return PanSegImage(array, properties), source


def test_refusal_error_is_structured_standard_error():
    error = StreamingUnsupportedError("task_x", "needs more memory than available")

    assert isinstance(error, RuntimeError)
    assert isinstance(error, Exception)
    assert error.task_name == "task_x"
    assert error.reason == "needs more memory than available"
    assert error.task == "task_x"
    assert error.message == str(error)
    assert "task_x" in str(error)
    assert "needs more memory than available" in str(error)


def test_host_budget_env_override_is_read_per_call(monkeypatch, low_budget):
    low_budget(12345)
    assert host_memory_budget() == 12345

    monkeypatch.setenv(BUDGET_ENV_VAR, "6789")
    assert host_memory_budget() == 6789

    monkeypatch.delenv(BUDGET_ENV_VAR)
    monkeypatch.setattr(streaming_module, "available_memory_bytes", lambda: 4000)
    assert host_memory_budget() == 2000


def test_available_memory_uses_currently_available_pages(monkeypatch):
    def fake_sysconf(name):
        if name == "SC_AVPHYS_PAGES":
            return 100
        if name in ("SC_PAGE_SIZE", "SC_PAGESIZE"):
            return 4096
        if name == "SC_PHYS_PAGES":
            return 10**9
        raise ValueError(name)

    monkeypatch.setattr(streaming_module.os, "sysconf", fake_sysconf)
    monkeypatch.setattr(streaming_module, "_available_memory_windows", lambda: None)

    assert streaming_module.available_memory_bytes() == 100 * 4096


def test_available_memory_does_not_fall_back_to_total_ram(monkeypatch):
    def fake_sysconf(name):
        if name in ("SC_PAGE_SIZE", "SC_PAGESIZE"):
            return 4096
        if name == "SC_PHYS_PAGES":
            return 10**9
        raise ValueError(name)

    monkeypatch.delenv(BUDGET_ENV_VAR, raising=False)
    monkeypatch.setattr(streaming_module.os, "sysconf", fake_sysconf)
    monkeypatch.setattr(streaming_module, "_available_memory_windows", lambda: None)

    assert streaming_module.available_memory_bytes() is None
    assert host_memory_budget() == DEFAULT_FALLBACK_BUDGET_BYTES


def test_streaming_capability_rejects_bare_string_axes():
    with pytest.raises(TypeError, match="axes"):
        StreamingCapability(axes="YX")

    capability = StreamingCapability(axes={"yx", "Zyx"})
    assert capability.axes == frozenset({"YX", "ZYX"})


def test_host_budget_zero_override_rejects_any_positive_unit(low_budget):
    low_budget(0)
    assert host_memory_budget() == 0
    with streaming_mode(True):
        check_working_set("task_x", WorkingSet())
        with pytest.raises(StreamingUnsupportedError):
            check_working_set("task_x", WorkingSet(task_scratch=1))


@pytest.mark.parametrize("raw", ["-1", "not-a-number"])
def test_invalid_host_budget_override_raises(monkeypatch, raw):
    monkeypatch.setenv(BUDGET_ENV_VAR, raw)
    with pytest.raises(ValueError, match=BUDGET_ENV_VAR):
        host_memory_budget()


@pytest.mark.parametrize(
    "field_name",
    [
        "decoded_input",
        "halos",
        "rechunking",
        "task_scratch",
        "output_buffers",
        "browsing_cache",
        "displayed_data",
    ],
)
def test_working_set_accounts_for_every_memory_category(low_budget, field_name):
    working_set = WorkingSet(**{field_name: 7})
    assert working_set.total_bytes == 7
    assert working_set.components() == {field_name: 7}

    low_budget(6)
    with streaming_mode(True), pytest.raises(StreamingUnsupportedError) as exc_info:
        check_working_set("task_x", working_set)
    assert exc_info.value.task_name == "task_x"
    assert field_name in exc_info.value.reason


def test_working_set_sum_and_remaining_budget(low_budget):
    low_budget(100)
    working_set = WorkingSet(
        unit_name="one block",
        decoded_input=10,
        halos=5,
        rechunking=1,
        task_scratch=2,
        output_buffers=3,
        browsing_cache=4,
        displayed_data=1,
    )
    assert working_set.total_bytes == 26
    assert remaining_host_memory() == 100
    assert remaining_host_memory(30) == 70
    with streaming_mode(True):
        check_working_set("task_x", working_set)


def test_device_admission_is_separate_from_host_budget(low_budget):
    low_budget(10)
    device_set = DeviceWorkingSet(device="cuda:0", bytes=100)
    check_device_working_set("task_x", device_set, budget_bytes=1000)
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        check_device_working_set("task_x", device_set, budget_bytes=99)
    assert exc_info.value.task_name == "task_x"
    assert "cuda:0" in exc_info.value.reason
    assert host_memory_budget() == 10


def test_working_set_check_is_noop_in_eager_mode(monkeypatch):
    monkeypatch.setenv(BUDGET_ENV_VAR, "0")
    with streaming_mode(False):
        check_working_set("task_x", WorkingSet(task_scratch=10**9))


def test_max_chunk_bytes_covers_numpy_dask_rechunk_and_non_uniform_chunks():
    data = np.arange(5 * 6, dtype=np.uint16).reshape(5, 6)
    numpy_array = data
    dask_array = da.from_array(numpy_array, chunks=(2, 3))
    uniform_like = dask_array.rechunk((3, 1))
    non_uniform = da.from_array(numpy_array, chunks=((1, 3, 1), (2, 4)))

    itemsize = np.dtype(np.uint16).itemsize
    assert max_chunk_bytes(numpy_array) == data.nbytes
    assert max_chunk_bytes(dask_array) == 2 * 3 * itemsize
    assert max_chunk_bytes(uniform_like) == 3 * 1 * itemsize
    assert max_chunk_bytes(non_uniform) == 3 * 4 * itemsize


def test_max_chunk_bytes_handles_unknown_chunks_explicitly():
    data = np.arange(3 * 4, dtype=np.uint16).reshape(3, 4)
    dask_array = da.from_array(data, chunks=(2, 3))
    boolean_indexed = dask_array[dask_array[:, 0] > 1]

    assert math.isnan(boolean_indexed.shape[0])
    with pytest.raises(ValueError, match="unknown or non-integer chunk sizes"):
        max_chunk_bytes(boolean_indexed)

    class KnownShapeUnknownChunks:
        dtype = np.dtype(np.uint16)
        chunks = ((math.nan, math.nan), (3,))
        shape = (4, 6)
        ndim = 2

    # Fall back to the conservative full known-shape byte estimate.
    assert max_chunk_bytes(KnownShapeUnknownChunks()) == 4 * 6 * 2

    class UnknownShapeAndChunks:
        dtype = np.dtype(np.uint16)
        chunks = ((2.5,), (3,))
        shape = (math.nan,)
        ndim = 2
        nbytes = math.nan

    with pytest.raises(ValueError, match="unknown or non-integer chunk sizes"):
        max_chunk_bytes(UnknownShapeAndChunks())


def test_undeclared_task_refused_before_body_on_both_paths():
    body_calls = []

    @task_tracker
    def probe_undeclared_task(image: PanSegImage) -> PanSegImage:
        body_calls.append("body")
        return image.derive_new(image.materialize_data(), name=f"{image.name}_out")

    image, source = make_lazy_image(np.zeros((4, 4), dtype=np.float32))
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as gui_exc:
            probe_undeclared_task(image=image)
        assert gui_exc.value.task_name == "probe_undeclared_task"
        assert gui_exc.value.reason

        registered = workflow_handler.func_registry.get_func("probe_undeclared_task")
        with pytest.raises(StreamingUnsupportedError) as headless_exc:
            registered(image=image)
        assert headless_exc.value.task_name == "probe_undeclared_task"
        assert headless_exc.value.reason

    assert body_calls == []
    assert source.request_count == 0


def test_timepoint_wrapper_is_not_entered_before_refusal(monkeypatch):
    body_calls = []

    @task_tracker
    @timepoint_map
    def probe_timeseries_task(image: PanSegImage) -> PanSegImage:
        body_calls.append("body")
        return image.derive_new(image.materialize_data(), name=f"{image.name}_out")

    image, source = make_lazy_image(
        np.zeros((2, 4, 4), dtype=np.float32),
        layout="TYX",
        chunks=(1, 2, 2),
        t_spacing=1.0,
    )

    def fail_split(*args, **kwargs):
        raise AssertionError("timepoint wrapper was entered before admission")

    monkeypatch.setattr(PanSegImage, "split_timepoints", fail_split)

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError):
            probe_timeseries_task(image=image)
        registered = workflow_handler.func_registry.get_func("probe_timeseries_task")
        with pytest.raises(StreamingUnsupportedError):
            registered(image=image)

    assert body_calls == []
    assert source.request_count == 0


def test_capability_inspects_axes_parameters_and_declared_working_unit(
    low_budget,
):
    seen_kwargs = []
    body_calls = []
    declared = WorkingSet(
        unit_name="one XY plane",
        decoded_input=10,
        halos=5,
        rechunking=1,
        task_scratch=2,
        output_buffers=3,
        browsing_cache=4,
        displayed_data=1,
    )

    def check(kwargs):
        seen_kwargs.append(dict(kwargs))
        if kwargs["mode"] == "bad":
            raise StreamingUnsupportedError(
                "probe_declared_task", "unsupported mode 'bad'"
            )
        return declared

    @task_tracker(streaming=StreamingCapability(axes={"YX"}, check=check))
    def probe_declared_task(image: PanSegImage, mode: str = "ok") -> PanSegImage:
        body_calls.append(mode)
        return image.derive_new(image.lazy_data, name=f"{image.name}_{mode}_out")

    yx_image, yx_source = make_lazy_image(np.zeros((4, 4), dtype=np.float32))
    zyx_image, zyx_source = make_lazy_image(
        np.zeros((2, 4, 4), dtype=np.float32), layout="ZYX", chunks=(1, 2, 2)
    )

    low_budget(declared.total_bytes - 1)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as over_exc:
            probe_declared_task(image=yx_image)
        assert over_exc.value.task_name == "probe_declared_task"
        assert "host memory budget" in over_exc.value.reason
        registered = workflow_handler.func_registry.get_func("probe_declared_task")
        with pytest.raises(StreamingUnsupportedError) as headless_exc:
            registered(image=yx_image)
        assert headless_exc.value.task_name == "probe_declared_task"
        assert "host memory budget" in headless_exc.value.reason
    assert body_calls == []
    assert yx_source.request_count == 0
    # Omitted default parameters are visible to the capability check.
    assert seen_kwargs[-1]["mode"] == "ok"
    assert seen_kwargs[-1]["image"] is yx_image

    low_budget(declared.total_bytes)
    with streaming_mode(True):
        probe_declared_task(image=yx_image)
    assert body_calls == ["ok"]
    assert yx_source.request_count == 0

    low_budget(1000)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as axes_exc:
            probe_declared_task(image=zyx_image)
        assert axes_exc.value.task_name == "probe_declared_task"
        assert "ZYX" in axes_exc.value.reason

        with pytest.raises(StreamingUnsupportedError) as mode_exc:
            probe_declared_task(image=yx_image, mode="bad")
        assert mode_exc.value.task_name == "probe_declared_task"
        assert "mode" in mode_exc.value.reason
    assert body_calls == ["ok"]
    assert zyx_source.request_count == 0


def test_any_over_budget_working_unit_rejects(low_budget):
    @task_tracker(
        streaming=StreamingCapability(
            check=lambda kwargs: [
                WorkingSet("metadata", task_scratch=1),
                WorkingSet("scratch", task_scratch=100),
            ]
        )
    )
    def probe_multi_unit_task(image: PanSegImage) -> PanSegImage:
        return image.derive_new(image.lazy_data, name=f"{image.name}_out")

    image, source = make_lazy_image(np.zeros((4, 4), dtype=np.float32))
    low_budget(50)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            probe_multi_unit_task(image=image)
        assert exc_info.value.task_name == "probe_multi_unit_task"
        registered = workflow_handler.func_registry.get_func("probe_multi_unit_task")
        with pytest.raises(StreamingUnsupportedError) as headless_exc:
            registered(image=image)
        assert headless_exc.value.task_name == "probe_multi_unit_task"
    assert source.request_count == 0


def test_re_registering_task_without_capability_clears_stale_capability():
    @task_tracker(streaming=StreamingCapability(check=lambda kwargs: WorkingSet()))
    def probe_reregistered_task() -> None:
        pass

    registry = workflow_handler.func_registry
    assert registry.get_streaming_capability("probe_reregistered_task") is not None

    @task_tracker
    def probe_reregistered_task() -> None:
        pass

    assert registry.get_streaming_capability("probe_reregistered_task") is None
    with streaming_mode(True), pytest.raises(StreamingUnsupportedError):
        probe_reregistered_task()


def test_data_dependent_recheck_refuses_before_allocation_or_read(low_budget):
    low_budget(100)
    body_entries = []

    @task_tracker(
        streaming=StreamingCapability(
            check=lambda kwargs: WorkingSet("metadata", decoded_input=1)
        )
    )
    def probe_recheck_task(image: PanSegImage, extra_bytes: int) -> PanSegImage:
        body_entries.append(extra_bytes)
        check_working_set(
            "probe_recheck_task",
            WorkingSet("data-dependent scratch", task_scratch=extra_bytes),
            context="before allocation",
        )
        return image.derive_new(image.materialize_data(), name=f"{image.name}_out")

    image, source = make_lazy_image(np.zeros((4, 4), dtype=np.float32))
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as gui_exc:
            probe_recheck_task(image=image, extra_bytes=1000)
        assert gui_exc.value.task_name == "probe_recheck_task"
        assert "data-dependent scratch" in gui_exc.value.reason

        registered = workflow_handler.func_registry.get_func("probe_recheck_task")
        with pytest.raises(StreamingUnsupportedError) as headless_exc:
            registered(image=image, extra_bytes=1000)
        assert headless_exc.value.task_name == "probe_recheck_task"

    assert body_entries == [1000, 1000]
    assert source.request_count == 0


def test_direct_gui_merge_admitted_lazily_and_export_refused_before_reads(tmp_path):
    left, left_source = make_lazy_image(np.zeros((4, 4), dtype=np.float32))
    right, right_source = make_lazy_image(
        np.ones((4, 4), dtype=np.float32), name="right"
    )

    with streaming_mode(True):
        merged = merge_channels_task(image_0=left, image_1=right)
        assert merged.is_lazy
        assert merged.image_layout == ImageLayout.CYX
        assert merged.shape == (2, 4, 4)

        with pytest.raises(StreamingUnsupportedError) as export_exc:
            export_image_task(
                image=left,
                export_directory=tmp_path,
                name_pattern="{image_name}_export",
                export_format="png",
                scale_to_origin=False,
            )
        assert export_exc.value.task_name == "export_image_task"

    assert left_source.request_count == 0
    assert right_source.request_count == 0
    assert list(tmp_path.iterdir()) == []
