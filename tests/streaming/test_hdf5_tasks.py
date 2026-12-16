from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

import panseg.core.image as image_module
import panseg.io.h5 as h5_module
import panseg.tasks.io_tasks as io_tasks_module
from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
    import_image,
    plan_streaming_import,
    save_image,
)
from panseg.core.streaming import StreamingUnsupportedError, streaming_mode
from panseg.headless.headless import run_headless_workflow
from panseg.io.h5 import H5StreamingReader, H5StreamingWriter
from panseg.io.tiff import create_tiff
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.io_tasks import export_image_task, import_image_task
from panseg.tasks.workflow_handler import Task_message, workflow_handler
from tests.streaming.lazy_source import SliceLoggedSource


@pytest.fixture(autouse=True)
def _clean_workflow_dag():
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    yield
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)


@pytest.fixture
def h5_read_spy(monkeypatch):
    calls = []
    original = h5_module.read_h5_region

    def spy(path, key, selection):
        calls.append((path, key, selection))
        return original(path, key, selection)

    monkeypatch.setattr(h5_module, "read_h5_region", spy)
    return calls


def _write_h5(
    path,
    data,
    key="raw",
    *,
    chunks=None,
    axis_order="ZYX",
    voxel_size=(0.5, 0.25, 0.25),
    t_spacing=None,
    **create_kwargs,
):
    data = np.asarray(data)
    with h5py.File(path, "w") as h5_file:
        if "/" in key:
            group_path, name = key.rsplit("/", 1)
            group = h5_file.require_group(group_path)
        else:
            group, name = h5_file, key
        dataset = group.create_dataset(name, data=data, chunks=chunks, **create_kwargs)
        if axis_order is not None:
            dataset.attrs["axis_order"] = axis_order
        if voxel_size is not None:
            dataset.attrs["element_size_um"] = voxel_size
        if t_spacing is not None:
            dataset.attrs["t_spacing"] = t_spacing
            dataset.attrs["t_spacing_unit"] = "s"
    return path


def _is_full_region(selection, shape):
    return all(
        isinstance(entry, slice)
        and entry.start in (None, 0)
        and entry.stop in (None, extent)
        and entry.step in (None, 1)
        for entry, extent in zip(selection, shape)
    )


def _selection_shape(selection, shape):
    result = []
    for entry, extent in zip(selection, shape):
        start, stop, _step = entry.indices(extent)
        result.append(max(0, stop - start))
    return tuple(result)


def _attrs_dict_equal(left, right):
    if set(left) != set(right):
        return False
    for key in left:
        left_value, right_value = left[key], right[key]
        if isinstance(left_value, (np.ndarray, list, tuple)) or isinstance(
            right_value, (np.ndarray, list, tuple)
        ):
            if not np.array_equal(left_value, right_value):
                return False
        elif left_value != right_value:
            return False
    return True


def _make_lazy_image(
    data,
    *,
    layout=ImageLayout.YX,
    semantic_type=SemanticType.RAW,
    chunks=None,
    voxel_size=None,
    original_voxel_size=None,
    t_spacing=None,
    name="lazy",
):
    data = np.asarray(data)
    source = SliceLoggedSource(data)
    if chunks is None:
        chunks = tuple(max(1, size // 2) for size in data.shape)
    array = source.to_dask(chunks=chunks)
    voxel_size = voxel_size or VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        original_voxel_size=original_voxel_size or voxel_size,
        image_layout=layout,
        t_spacing=t_spacing,
    )
    return PanSegImage(array, properties), source


@pytest.mark.parametrize(
    "storage",
    ["contiguous", "chunked_aligned", "chunked_uneven"],
)
def test_streaming_import_hdf5_lazy_bounded_and_matches_eager(
    tmp_path, monkeypatch, h5_read_spy, storage
):
    data = np.linspace(1.0, 95.0, 4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    if storage == "contiguous":
        chunks = None
    elif storage == "chunked_aligned":
        chunks = (2, 5, 3)
    else:
        chunks = (3, 2, 4)
    path = _write_h5(
        tmp_path / "input.h5",
        data,
        key="raw",
        chunks=chunks,
        axis_order="ZYX",
        voxel_size=(0.5, 0.25, 0.125),
    )

    with streaming_mode(False):
        eager = import_image(
            path=path,
            key="raw",
            image_name="image",
            semantic_type="raw",
            stack_layout="ZYX",
        )
    assert isinstance(eager, PanSegImage)
    assert not eager.is_lazy

    def _fail_eager_load(*args, **kwargs):
        raise AssertionError("streaming import called the eager load path")

    monkeypatch.setattr(image_module, "smart_load_with_vs", _fail_eager_load)

    with streaming_mode(True):
        streamed = import_image_task(
            input_path=path,
            key="raw",
            image_name="image",
            semantic_type="raw",
            stack_layout="ZYX",
        )

    assert isinstance(streamed, PanSegImage)
    assert streamed.is_lazy
    assert streamed.shape == data.shape
    assert streamed.image_layout == ImageLayout.ZYX
    assert streamed.voxel_size == VoxelSize(voxels_size=(0.5, 0.25, 0.125))
    assert h5_read_spy == []
    with pytest.raises(ValueError, match="lazy"):
        streamed.get_data()

    selection = (slice(1, 3), slice(1, 4), slice(2, 5))
    computed = streamed.lazy_data[selection].compute()
    np.testing.assert_array_equal(computed, eager.get_data()[selection])
    assert h5_read_spy
    assert all(
        not _is_full_region(region, data.shape) for _path, _key, region in h5_read_spy
    )
    if chunks is not None:
        for _path, _key, region in h5_read_spy:
            lengths = _selection_shape(region, data.shape)
            assert all(
                length <= min(extent, chunk)
                for length, extent, chunk in zip(lengths, data.shape, chunks)
            )
    np.testing.assert_array_equal(streamed.lazy_data.compute(), eager.get_data())
    assert all(
        not _is_full_region(region, data.shape) for _path, _key, region in h5_read_spy
    )


def test_streaming_import_axis_order_metadata_and_explicit_layout(
    tmp_path, h5_read_spy
):
    data = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    with_axis_metadata = _write_h5(
        tmp_path / "with_axis.h5", data, key="nested/raw", axis_order="ZYX"
    )

    with streaming_mode(True):
        explicit = import_image_task(
            input_path=with_axis_metadata,
            key="nested/raw",
            semantic_type="segmentation",
            stack_layout="ZYX",
            image_name="explicit",
        )
        from_metadata = import_image_task(
            input_path=with_axis_metadata,
            key="nested/raw",
            semantic_type="segmentation",
            stack_layout="",
            image_name="metadata",
        )
    for image in (explicit, from_metadata):
        assert isinstance(image, PanSegImage)
        assert image.is_lazy
    assert h5_read_spy == []
    for image in (explicit, from_metadata):
        np.testing.assert_array_equal(image.lazy_data.compute(), data)
    assert h5_read_spy
    assert all(
        not _is_full_region(region, data.shape) for _path, _key, region in h5_read_spy
    )
    h5_read_spy.clear()

    without_axis_metadata = _write_h5(
        tmp_path / "no_axis.h5", data, key="raw", axis_order=None
    )
    with streaming_mode(True):
        explicit_only = import_image_task(
            input_path=without_axis_metadata,
            key="raw",
            semantic_type="segmentation",
            stack_layout="ZYX",
            image_name="explicit_only",
        )
    assert isinstance(explicit_only, PanSegImage)
    assert h5_read_spy == []
    np.testing.assert_array_equal(explicit_only.lazy_data.compute(), data)
    h5_read_spy.clear()

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            import_image_task(
                input_path=without_axis_metadata,
                key="raw",
                semantic_type="segmentation",
                stack_layout="",
                image_name="ambiguous",
            )
    assert exc_info.value.task_name == "import_image_task"
    assert "ambiguous" in exc_info.value.reason
    assert h5_read_spy == []


def test_streaming_import_shared_axis_slicing_inversion_and_channels(
    tmp_path, h5_read_spy
):
    cases = [
        (
            np.arange(5 * 6 * 7, dtype=np.uint16).reshape(5, 6, 7),
            "-zyx",
            "raw",
        ),
        (
            np.linspace(0, 10, 4 * 3 * 8 * 9, dtype=np.float32).reshape(4, 3, 8, 9),
            "tzyx[:2,:,1:5,2:7]",
            "raw",
        ),
        (
            np.arange(2 * 4 * 6 * 8, dtype=np.uint16).reshape(2, 4, 6, 8),
            "CZYX",
            "segmentation",
        ),
    ]
    for index, (data, stack_layout, semantic_type) in enumerate(cases):
        if stack_layout.startswith("t"):
            axis_order = "TZYX"
        elif stack_layout == "CZYX":
            axis_order = "CZYX"
        else:
            axis_order = "ZYX"
        path = _write_h5(
            tmp_path / f"case{index}.h5",
            data,
            key="raw",
            chunks=tuple(max(1, size // 2) for size in data.shape),
            axis_order=axis_order,
            t_spacing=2.0 if stack_layout.startswith("t") else None,
        )
        with streaming_mode(False):
            eager = import_image(
                path=path,
                key="raw",
                image_name=f"case{index}",
                semantic_type=semantic_type,
                stack_layout=stack_layout,
            )
        with streaming_mode(True):
            streamed = import_image_task(
                input_path=path,
                key="raw",
                image_name=f"case{index}",
                semantic_type=semantic_type,
                stack_layout=stack_layout,
            )
        eager_list = eager if isinstance(eager, list) else [eager]
        streamed_list = streamed if isinstance(streamed, list) else [streamed]
        assert len(streamed_list) == len(eager_list)
        assert h5_read_spy == []
        for eager_image, streamed_image in zip(eager_list, streamed_list):
            assert streamed_image.is_lazy
            assert streamed_image.image_layout == eager_image.image_layout
            assert streamed_image.shape == eager_image.shape
            assert streamed_image.voxel_size == eager_image.voxel_size
            assert (
                streamed_image.properties.t_spacing == eager_image.properties.t_spacing
            )
            assert streamed_image.name == eager_image.name
            np.testing.assert_array_equal(
                streamed_image.lazy_data.compute(), eager_image.get_data()
            )
        assert h5_read_spy
        assert all(
            not _is_full_region(region, data.shape)
            for _path, _key, region in h5_read_spy
        )
        h5_read_spy.clear()

    # A singleton selected time axis is squeezed after selection like eager.
    singleton_data = np.arange(1 * 3 * 5 * 6, dtype=np.uint16).reshape(1, 3, 5, 6)
    singleton_path = _write_h5(
        tmp_path / "singleton.h5",
        singleton_data,
        key="raw",
        chunks=(1, 2, 2, 2),
        axis_order="TZYX",
        t_spacing=3.0,
    )
    with streaming_mode(False):
        eager_singleton = import_image(
            path=singleton_path,
            key="raw",
            image_name="single",
            semantic_type="segmentation",
            stack_layout="TZYX[:1,:,:,:]",
        )
    with streaming_mode(True):
        streamed_singleton = import_image_task(
            input_path=singleton_path,
            key="raw",
            image_name="single",
            semantic_type="segmentation",
            stack_layout="TZYX[:1,:,:,:]",
        )
    assert isinstance(eager_singleton, PanSegImage)
    assert isinstance(streamed_singleton, PanSegImage)
    assert eager_singleton.image_layout == ImageLayout.ZYX
    assert streamed_singleton.image_layout == ImageLayout.ZYX
    assert streamed_singleton.properties.t_spacing is None
    assert eager_singleton.properties.t_spacing is None
    np.testing.assert_array_equal(
        streamed_singleton.lazy_data.compute(), eager_singleton.get_data()
    )


def test_streaming_import_refusals_before_pixel_reads(
    tmp_path, monkeypatch, h5_read_spy
):
    tiff_path = tmp_path / "image.tiff"
    create_tiff(tiff_path, np.zeros((4, 4), dtype=np.float32), VoxelSize(), layout="YX")

    def _fail_eager_load(*args, **kwargs):
        raise AssertionError("unsupported streaming import fell back to eager")

    monkeypatch.setattr(image_module, "smart_load_with_vs", _fail_eager_load)

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as direct_error:
            import_image_task(
                input_path=tiff_path,
                key=None,
                image_name="tiff",
                semantic_type="raw",
                stack_layout="YX",
            )
        assert direct_error.value.task_name == "import_image_task"
        assert "format" in direct_error.value.reason
        registered = workflow_handler.func_registry.get_func("import_image_task")
        with pytest.raises(StreamingUnsupportedError) as headless_error:
            registered(
                input_path=tiff_path,
                key=None,
                image_name="tiff",
                semantic_type="raw",
                stack_layout="YX",
            )
        assert headless_error.value.task_name == "import_image_task"

    data = np.arange(4 * 5 * 6, dtype=np.uint16).reshape(4, 5, 6)
    szip_path = _write_h5(
        tmp_path / "szip.h5", data, chunks=(2, 2, 3), compression="szip"
    )
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as filter_error:
            import_image_task(
                input_path=szip_path,
                key="raw",
                image_name="szip",
                semantic_type="segmentation",
                stack_layout="ZYX",
            )
    assert filter_error.value.task_name == "import_image_task"
    assert "filter" in filter_error.value.reason
    assert h5_read_spy == []

    wrong_layout_path = _write_h5(tmp_path / "wrong_layout.h5", data, chunks=(2, 3, 3))
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as layout_error:
            import_image_task(
                input_path=wrong_layout_path,
                key="raw",
                image_name="wrong",
                semantic_type="segmentation",
                stack_layout="YX",
            )
    assert layout_error.value.task_name == "import_image_task"
    assert "layout" in layout_error.value.reason
    assert h5_read_spy == []


def test_streaming_import_resizable_dataset_refused_before_reads(tmp_path, h5_read_spy):
    path = tmp_path / "resizable.h5"
    with h5py.File(path, "w") as h5_file:
        dataset = h5_file.create_dataset(
            "raw",
            data=np.zeros((4, 6), dtype=np.uint16),
            chunks=(2, 3),
            maxshape=(None, 6),
        )
        dataset.attrs["axis_order"] = "YX"

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            import_image_task(
                input_path=path,
                key="raw",
                image_name="resizable",
                semantic_type="raw",
                stack_layout="YX",
            )
    assert exc_info.value.task_name == "import_image_task"
    assert "resizable" in exc_info.value.reason
    assert h5_read_spy == []


@pytest.mark.parametrize("mismatch", ["shape", "voxel_size"])
def test_streaming_direct_sequence_mismatch_refused_before_reads(
    tmp_path, h5_read_spy, mismatch
):
    first = _write_h5(
        tmp_path / "a.h5",
        np.arange(4 * 6, dtype=np.uint16).reshape(4, 6),
        key="raw",
        axis_order="YX",
        voxel_size=(0.5, 0.25, 0.25),
    )
    second_data = (
        np.arange(3 * 6, dtype=np.uint16).reshape(3, 6)
        if mismatch == "shape"
        else np.arange(4 * 6, dtype=np.uint16).reshape(4, 6)
    )
    second = _write_h5(
        tmp_path / "b.h5",
        second_data,
        key="raw",
        axis_order="YX",
        voxel_size=(1.0, 0.25, 0.25),
    )

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            import_image(
                path=[first, second],
                key="raw",
                image_name="sequence",
                semantic_type="segmentation",
                stack_layout="TYX",
            )
    assert exc_info.value.task_name == "import_image"
    assert mismatch in exc_info.value.reason
    assert h5_read_spy == []


def test_streaming_direct_sequence_import_stacks_lazy_members(tmp_path, h5_read_spy):
    paths = []
    expected = []
    for index, stem in enumerate(("a1", "a2", "a10")):
        data = np.full((4, 6), index + 1, dtype=np.uint16)
        expected.append(data)
        paths.append(
            _write_h5(
                tmp_path / f"{stem}.h5",
                data,
                key="raw",
                axis_order="YX",
                voxel_size=(0.5, 0.25, 0.25),
            )
        )
    # Natural order is a1, a2, a10 even when the selection is unsorted.
    selected_paths = [paths[2], paths[0], paths[1]]
    ordered_data = expected

    with streaming_mode(True):
        image = import_image(
            path=selected_paths,
            key="raw",
            image_name="sequence",
            semantic_type="segmentation",
            stack_layout="TYX",
        )

    assert isinstance(image, PanSegImage)
    assert image.is_lazy
    assert image.image_layout == ImageLayout.TYX
    assert image.shape == (3, 4, 6)
    assert h5_read_spy == []
    np.testing.assert_array_equal(
        image.lazy_data.compute(), np.stack(ordered_data, axis=0)
    )
    assert h5_read_spy


def test_streaming_empty_selection_refused_before_body_and_reads(
    monkeypatch, h5_read_spy
):
    body_calls = []

    def fail_body(*args, **kwargs):
        body_calls.append((args, kwargs))
        raise AssertionError("task body must not run for an empty selection")

    monkeypatch.setattr(io_tasks_module, "import_image", fail_body)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as plan_exc:
            plan_streaming_import([], stack_layout="TYX", task_name="import_image_task")
        assert plan_exc.value.task_name == "import_image_task"
        assert "empty selection" in plan_exc.value.reason

        with pytest.raises(StreamingUnsupportedError) as task_exc:
            import_image_task(input_path=[], semantic_type="raw", stack_layout="TYX")
        assert task_exc.value.task_name == "import_image_task"

        with pytest.raises(StreamingUnsupportedError) as direct_exc:
            import_image(
                path=[], image_name="empty", semantic_type="raw", stack_layout="TYX"
            )
        assert direct_exc.value.task_name == "import_image"
        assert "empty selection" in direct_exc.value.reason

    assert body_calls == []
    assert h5_read_spy == []


def test_streaming_import_chunk_over_budget_refused_before_reads(
    tmp_path, h5_read_spy, low_budget
):
    data = np.zeros((5, 6, 7), dtype=np.uint16)
    path = _write_h5(tmp_path / "chunk.h5", data, chunks=(2, 3, 4))
    chunk_bytes = 2 * 3 * 4 * np.dtype("uint16").itemsize
    low_budget(chunk_bytes - 1)

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            import_image_task(
                input_path=path,
                key="raw",
                image_name="chunk",
                semantic_type="segmentation",
                stack_layout="ZYX",
            )
        assert exc_info.value.task_name == "import_image_task"
        assert "chunk" in exc_info.value.reason
        assert "budget" in exc_info.value.reason
        registered = workflow_handler.func_registry.get_func("import_image_task")
        with pytest.raises(StreamingUnsupportedError) as headless_error:
            registered(
                input_path=path,
                key="raw",
                image_name="chunk",
                semantic_type="segmentation",
                stack_layout="ZYX",
            )
        assert headless_error.value.task_name == "import_image_task"
    assert h5_read_spy == []


@pytest.mark.parametrize(
    "case,semantic_type,layout,dtype,t_spacing",
    [
        (
            "raw_uint16",
            SemanticType.RAW,
            ImageLayout.ZYX,
            "uint16",
            None,
        ),
        (
            "raw_uint8",
            SemanticType.RAW,
            ImageLayout.YX,
            "uint8",
            None,
        ),
        (
            "prediction_float32",
            SemanticType.PREDICTION,
            ImageLayout.TZYX,
            "float32",
            2.5,
        ),
        (
            "labels_uint16",
            SemanticType.SEGMENTATION,
            ImageLayout.ZYX,
            "uint16",
            None,
        ),
    ],
)
def test_streaming_export_matches_eager_metadata_and_bounded_aligned_writes(
    tmp_path,
    monkeypatch,
    case,
    semantic_type,
    layout,
    dtype,
    t_spacing,
):
    shape = {
        "raw_uint16": (4, 6, 8),
        "raw_uint8": (6, 8),
        "prediction_float32": (2, 4, 6, 8),
        "labels_uint16": (3, 4, 6),
    }[case]
    if semantic_type == SemanticType.SEGMENTATION:
        data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape) % 13 + 5
    else:
        data = np.linspace(-1.5, 8.25, int(np.prod(shape)), dtype=np.float32).reshape(
            shape
        )
    chunks = tuple(max(1, size // 2) for size in shape)
    voxel_size = VoxelSize(voxels_size=(0.5, 0.25, 0.125))
    lazy_image, source = _make_lazy_image(
        data,
        layout=layout,
        semantic_type=semantic_type,
        chunks=chunks,
        voxel_size=voxel_size,
        t_spacing=t_spacing,
        name="input",
    )
    eager_image = PanSegImage(
        np.asarray(data),
        ImageProperties(
            name="input",
            semantic_type=semantic_type,
            voxel_size=voxel_size,
            original_voxel_size=voxel_size,
            image_layout=layout,
            t_spacing=t_spacing,
        ),
    )

    eager_dir = tmp_path / "eager"
    streamed_dir = tmp_path / "streamed"
    with streaming_mode(False):
        save_image(
            eager_image,
            eager_dir,
            "out",
            key="raw",
            scale_to_origin=False,
            export_format="h5",
            data_type=dtype,
        )

    opened = []
    writes = []
    target_existed_during_write = []
    original_open = H5StreamingWriter.open
    original_write = H5StreamingWriter.write_region

    with monkeypatch.context() as patch:

        def spy_open(self):
            opened.append(self)
            return original_open(self)

        def spy_write(self, selection, block):
            writes.append((selection, np.asarray(block).copy()))
            target_existed_during_write.append((streamed_dir / "out.h5").exists())
            return original_write(self, selection, block)

        patch.setattr(H5StreamingWriter, "open", spy_open)
        patch.setattr(H5StreamingWriter, "write_region", spy_write)

        def _fail_get_data(self, *args, **kwargs):
            raise AssertionError("streaming export called eager get_data()")

        patch.setattr(PanSegImage, "get_data", _fail_get_data)
        with streaming_mode(True):
            export_image_task(
                image=lazy_image,
                export_directory=streamed_dir,
                name_pattern="out",
                key="raw",
                scale_to_origin=False,
                export_format="h5",
                data_type=dtype,
            )

    assert len(opened) == 1
    writer = opened[0]
    assert len(writes) > 1
    assert target_existed_during_write == [False] * len(writes)
    chunk_shape = writer.chunk_shape
    for selection, block in writes:
        shape_of_selection = tuple(
            (entry.stop or extent) - (entry.start or 0)
            for entry, extent in zip(selection, shape)
        )
        assert block.shape == shape_of_selection
        assert all(
            entry.start % chunk == 0 for entry, chunk in zip(selection, chunk_shape)
        )
        block_bytes = block.nbytes
        assert block_bytes <= int(np.prod(chunk_shape)) * block.dtype.itemsize
    assert source.request_count > 0
    assert all(not _is_full_region(region, data.shape) for region in source.requests)
    assert list(streamed_dir.iterdir()) == [streamed_dir / "out.h5"]

    with (
        h5py.File(eager_dir / "out.h5", "r") as eager_file,
        h5py.File(streamed_dir / "out.h5", "r") as streamed_file,
    ):
        eager_dataset = eager_file["raw"]
        streamed_dataset = streamed_file["raw"]
        assert streamed_dataset.chunks is not None
        assert streamed_dataset.shape == eager_dataset.shape == shape
        assert streamed_dataset.dtype == eager_dataset.dtype
        np.testing.assert_array_equal(streamed_dataset[...], eager_dataset[...])
        assert _attrs_dict_equal(streamed_dataset.attrs, eager_dataset.attrs)
        assert streamed_dataset.attrs["axis_order"] == layout.value
        if semantic_type == SemanticType.SEGMENTATION:
            np.testing.assert_array_equal(streamed_dataset[...], data)
            assert np.any(streamed_dataset[...] > 1)


@pytest.mark.parametrize(
    "semantic_type,raw_dtype,export_dtype",
    [
        (SemanticType.RAW, "float32", "float32"),
        (SemanticType.RAW, "uint16", "uint16"),
        (SemanticType.SEGMENTATION, "uint16", "uint16"),
    ],
)
def test_streaming_export_reduces_bounds_once_and_reads_bounded_blocks(
    tmp_path, semantic_type, raw_dtype, export_dtype
):
    shape = (8, 12)
    size = int(np.prod(shape))
    if raw_dtype == "uint16":
        data = ((np.arange(size, dtype=np.uint16) % 29) * 17 + 3).reshape(shape)
    else:
        data = np.linspace(-1.5, 8.25, size, dtype=np.float32).reshape(shape)
    chunks = (2, 3)
    voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    lazy_image, source = _make_lazy_image(
        data,
        layout=ImageLayout.YX,
        semantic_type=semantic_type,
        chunks=chunks,
        voxel_size=voxel_size,
        name="input",
    )
    eager_image = PanSegImage(
        np.asarray(data),
        ImageProperties(
            name="input",
            semantic_type=semantic_type,
            voxel_size=voxel_size,
            original_voxel_size=voxel_size,
            image_layout=ImageLayout.YX,
        ),
    )
    eager_dir = tmp_path / "eager"
    streamed_dir = tmp_path / "streamed"

    with streaming_mode(False):
        save_image(
            eager_image,
            eager_dir,
            "out",
            key="raw",
            scale_to_origin=False,
            export_format="h5",
            data_type=export_dtype,
        )

    source.reset()
    with streaming_mode(True):
        save_image(
            lazy_image,
            streamed_dir,
            "out",
            key="raw",
            scale_to_origin=False,
            export_format="h5",
            data_type=export_dtype,
        )

    input_blocks = int(np.prod(data.shape)) // int(np.prod(chunks))
    if semantic_type == SemanticType.SEGMENTATION:
        # Labels cast directly with no global reduction pass.
        assert source.request_count <= input_blocks
        max_reads_per_block = 1
    else:
        # One bounded min/max reduction plus one bounded write pass.
        assert source.request_count <= 2 * input_blocks
        max_reads_per_block = 2
    region_counts = Counter(
        (region[0].start, region[0].stop, region[1].start, region[1].stop)
        for region in source.requests
    )
    assert region_counts
    assert max(region_counts.values()) <= max_reads_per_block
    assert all(not _is_full_region(region, data.shape) for region in source.requests)

    with (
        h5py.File(eager_dir / "out.h5", "r") as eager_file,
        h5py.File(streamed_dir / "out.h5", "r") as streamed_file,
    ):
        eager_dataset = eager_file["raw"]
        streamed_dataset = streamed_file["raw"]
        np.testing.assert_array_equal(streamed_dataset[...], eager_dataset[...])
        assert _attrs_dict_equal(streamed_dataset.attrs, eager_dataset.attrs)


def test_streaming_export_refuses_existing_destination_before_reads(
    tmp_path, monkeypatch
):
    image, source = _make_lazy_image(
        np.zeros((4, 6), dtype=np.float32), layout=ImageLayout.YX
    )
    destination = tmp_path / "existing.h5"
    original_bytes = b"existing-destination"
    destination.write_bytes(original_bytes)

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as direct_error:
            export_image_task(
                image=image,
                export_directory=tmp_path,
                name_pattern="existing",
                key="unused",
                scale_to_origin=False,
                export_format="h5",
                data_type="uint16",
            )
        assert direct_error.value.task_name == "export_image_task"
        assert "fresh destination" in direct_error.value.reason
        registered = workflow_handler.func_registry.get_func("export_image_task")
        with pytest.raises(StreamingUnsupportedError) as headless_error:
            registered(
                image=image,
                export_directory=tmp_path,
                name_pattern="existing",
                key="unused",
                scale_to_origin=False,
                export_format="h5",
                data_type="uint16",
            )
        assert headless_error.value.task_name == "export_image_task"
    assert source.request_count == 0
    assert destination.read_bytes() == original_bytes
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("error_kind", ["failure", "cancellation"])
def test_streaming_export_failure_and_cancellation_cleanup(
    tmp_path, monkeypatch, error_kind
):
    image, source = _make_lazy_image(
        np.linspace(0, 1, 4 * 6, dtype=np.float32).reshape(4, 6),
        layout=ImageLayout.YX,
        chunks=(2, 3),
    )
    export_dir = tmp_path / "export"
    calls = []
    original_write = H5StreamingWriter.write_region

    def failing_write(self, selection, block):
        calls.append(selection)
        if error_kind == "failure":
            raise RuntimeError("simulated write failure")
        raise KeyboardInterrupt("simulated cancellation")

    monkeypatch.setattr(H5StreamingWriter, "write_region", failing_write)
    try:
        with streaming_mode(True):
            if error_kind == "failure":
                with pytest.raises(RuntimeError, match="simulated write failure"):
                    save_image(
                        image,
                        export_dir,
                        "out",
                        key="raw",
                        scale_to_origin=False,
                        export_format="h5",
                        data_type="uint16",
                    )
            else:
                with pytest.raises(KeyboardInterrupt):
                    export_image_task(
                        image=image,
                        export_directory=export_dir,
                        name_pattern="out",
                        key="raw",
                        scale_to_origin=False,
                        export_format="h5",
                        data_type="uint16",
                    )
    finally:
        monkeypatch.setattr(H5StreamingWriter, "write_region", original_write)

    assert calls
    assert not (export_dir / "out.h5").exists()
    if export_dir.exists():
        assert list(export_dir.iterdir()) == []


def test_streaming_export_retries_staging_unlink_on_success(tmp_path, monkeypatch):
    image, _source = _make_lazy_image(
        np.arange(24, dtype=np.uint16).reshape(4, 6),
        layout=ImageLayout.YX,
        chunks=(2, 3),
    )
    export_dir = tmp_path / "export"
    failures = []
    original_unlink = Path.unlink

    def flaky_unlink(self, *args, **kwargs):
        if self.name.endswith(".staging") and not failures:
            failures.append(self)
            raise OSError("staging busy")
        return original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    with streaming_mode(True):
        save_image(
            image,
            export_dir,
            "out",
            key="raw",
            scale_to_origin=False,
            export_format="h5",
            data_type="uint16",
        )

    assert len(failures) == 1
    assert failures[0].parent == export_dir
    assert not failures[0].exists()
    destination = export_dir / "out.h5"
    assert destination.exists()
    assert list(export_dir.iterdir()) == [destination]


def test_streaming_export_unsupported_formats_and_params_refused_before_reads(
    tmp_path,
):
    data = np.zeros((4, 6), dtype=np.float32)
    image, source = _make_lazy_image(
        data, layout=ImageLayout.YX, semantic_type=SemanticType.RAW
    )
    label_image, label_source = _make_lazy_image(
        np.arange(24, dtype=np.uint16).reshape(4, 6) + 3,
        layout=ImageLayout.YX,
        semantic_type=SemanticType.SEGMENTATION,
    )
    scaled_image, scaled_source = _make_lazy_image(
        data,
        layout=ImageLayout.YX,
        voxel_size=VoxelSize(voxels_size=(0.5, 0.5, 0.5)),
        original_voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
    )
    cases = [
        (image, source, {"export_format": "tiff"}, "format"),
        (image, source, {"export_format": "ome.zarr"}, "format"),
        (image, source, {"export_format": "h5", "key": None}, "Key"),
        (
            label_image,
            label_source,
            {"export_format": "h5", "key": "raw", "data_type": "float32"},
            "label",
        ),
        (
            image,
            source,
            {
                "export_format": "h5",
                "key": "raw",
                "export_mesh": "glb",
            },
            "mesh",
        ),
        (
            scaled_image,
            scaled_source,
            {
                "export_format": "h5",
                "key": "raw",
                "scale_to_origin": True,
            },
            "resampling",
        ),
    ]
    for image_arg, source_arg, overrides, reason_fragment in cases:
        kwargs = {
            "image": image_arg,
            "export_directory": tmp_path,
            "name_pattern": "refused",
            "scale_to_origin": False,
            "export_format": "h5",
            "data_type": "uint16",
        }
        kwargs.update(overrides)
        with streaming_mode(True):
            with pytest.raises(StreamingUnsupportedError) as exc_info:
                export_image_task(**kwargs)
            assert exc_info.value.task_name == "export_image_task"
            assert reason_fragment.lower() in exc_info.value.reason.lower()
            registered = workflow_handler.func_registry.get_func("export_image_task")
            with pytest.raises(StreamingUnsupportedError) as headless_error:
                registered(**kwargs)
            assert headless_error.value.task_name == "export_image_task"
        assert source_arg.request_count == 0
        assert list(tmp_path.iterdir()) == []


def test_headless_streaming_hdf5_workflow_roundtrip(tmp_path, monkeypatch):
    data = np.linspace(0.5, 11.0, 4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    input_path = _write_h5(
        tmp_path / "input.h5",
        data,
        key="raw",
        chunks=(2, 3, 3),
        axis_order="ZYX",
        voxel_size=(0.5, 0.25, 0.25),
    )

    workflow_handler.clean_dag()
    with streaming_mode(False):
        eager_import = import_image_task(
            input_path=input_path,
            key="raw",
            semantic_type="raw",
            stack_layout="ZYX",
            image_name="input",
        )
        assert isinstance(eager_import, PanSegImage)
        export_image_task(
            image=eager_import,
            export_directory=tmp_path / "expected",
            name_pattern="result",
            key="raw",
            scale_to_origin=False,
            export_format="h5",
            data_type="uint16",
        )
    workflow_handler.set_streaming(True)
    workflow_path = tmp_path / "workflow.yaml"
    workflow_handler.save_to_yaml(workflow_path)
    config = yaml.safe_load(workflow_path.read_text())
    assert config["streaming"] is True
    output_dir = tmp_path / "streamed"
    config["inputs"] = {
        "input_path": str(input_path),
        "export_directory": str(output_dir),
        "name_pattern": "result",
    }
    workflow_path.write_text(yaml.safe_dump(config))

    lazy_calls = []
    original_lazy_array = H5StreamingReader.lazy_array

    def spy_lazy_array(self, *args, **kwargs):
        lazy_calls.append(self.path)
        return original_lazy_array(self, *args, **kwargs)

    monkeypatch.setattr(H5StreamingReader, "lazy_array", spy_lazy_array)
    read_calls = []
    original_read = h5_module.read_h5_region

    def spy_read(path, key, selection):
        read_calls.append((path, key, selection))
        return original_read(path, key, selection)

    monkeypatch.setattr(h5_module, "read_h5_region", spy_read)

    run_headless_workflow(workflow_path)

    assert lazy_calls == [input_path]
    assert read_calls
    assert all(
        not _is_full_region(region, data.shape) for _path, _key, region in read_calls
    )
    output_path = output_dir / "result.h5"
    assert output_path.exists()
    with (
        h5py.File(tmp_path / "expected" / "result.h5", "r") as expected_file,
        h5py.File(output_path, "r") as output_file,
    ):
        expected_dataset = expected_file["raw"]
        output_dataset = output_file["raw"]
        np.testing.assert_array_equal(output_dataset[...], expected_dataset[...])
        assert output_dataset.dtype == expected_dataset.dtype
        assert _attrs_dict_equal(output_dataset.attrs, expected_dataset.attrs)


def test_headless_streaming_import_refusal_is_structured_before_writes(tmp_path):
    input_path = tmp_path / "input.tiff"
    create_tiff(
        input_path,
        np.zeros((4, 4), dtype=np.float32),
        VoxelSize(),
        layout="YX",
    )
    workflow_handler.clean_dag()
    with streaming_mode(False):
        imported = import_image_task(
            input_path=input_path,
            key=None,
            semantic_type="raw",
            stack_layout="YX",
            image_name="input",
        )
        export_image_task(
            image=imported,
            export_directory=tmp_path / "expected",
            name_pattern="result",
            key="raw",
            scale_to_origin=False,
            export_format="h5",
            data_type="uint16",
        )
    workflow_handler.set_streaming(True)
    workflow_path = tmp_path / "workflow.yaml"
    workflow_handler.save_to_yaml(workflow_path)
    config = yaml.safe_load(workflow_path.read_text())
    output_dir = tmp_path / "refused_output"
    config["inputs"] = {
        "input_path": str(input_path),
        "export_directory": str(output_dir),
        "name_pattern": "result",
    }
    workflow_path.write_text(yaml.safe_dump(config))

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        run_headless_workflow(workflow_path)
    assert exc_info.value.task_name == "import_image_task"
    assert "format" in exc_info.value.reason
    assert not output_dir.exists()


def test_eager_hdf5_import_export_unchanged_when_streaming_off(tmp_path):
    data = np.linspace(1.0, 9.0, 3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    input_path = _write_h5(
        tmp_path / "eager.h5",
        data,
        key="raw",
        chunks=(2, 2, 3),
        axis_order="ZYX",
    )
    with streaming_mode(False):
        imported = import_image(
            path=input_path,
            key="raw",
            image_name="eager",
            semantic_type="raw",
            stack_layout="ZYX",
        )
        assert isinstance(imported, PanSegImage)
        assert not imported.is_lazy
        assert isinstance(imported.get_data(), np.ndarray)
        output_dir = tmp_path / "eager_output"
        save_image(
            imported,
            output_dir,
            "out",
            key="raw",
            scale_to_origin=False,
            export_format="h5",
            data_type="uint16",
        )
    assert (output_dir / "out.h5").exists()
    with h5py.File(output_dir / "out.h5", "r") as h5_file:
        assert "raw" in h5_file
        assert h5_file["raw"].dtype == np.dtype("uint16")
