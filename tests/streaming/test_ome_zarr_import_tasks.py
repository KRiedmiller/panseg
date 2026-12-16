"""Task-level streaming OME-Zarr import tests for GUI and headless dispatch."""

import h5py
import numpy as np
import pytest
import yaml

import panseg.core.image as image_module
import panseg.io.zarr_streaming as zarr_streaming
from panseg.core.image import (
    ImageLayout,
    PanSegImage,
    import_image,
    save_image,
)
from panseg.core.streaming import StreamingUnsupportedError, streaming_mode
from panseg.headless.headless import run_headless_workflow
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.io_tasks import export_image_task, import_image_task
from panseg.tasks.workflow_handler import workflow_handler
from tests.streaming.zarr_fixtures import (
    write_native_zarr,
    write_ome_zarr_image,
    write_ome_zarr_label,
    write_ome_zarr_pyramid,
)


@pytest.fixture(autouse=True)
def _clean_workflow_dag():
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    yield
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)


@pytest.fixture
def zarr_read_spy(monkeypatch):
    calls = []
    original = zarr_streaming.read_zarr_region

    def spy(path, array_path, selection):
        calls.append((path, array_path, selection))
        return original(path, array_path, selection)

    monkeypatch.setattr(zarr_streaming, "read_zarr_region", spy)
    return calls


def _is_full_region(selection, shape):
    return all(
        isinstance(entry, slice)
        and entry.start in (None, 0)
        and entry.stop in (None, extent)
        and entry.step in (None, 1)
        for entry, extent in zip(selection, shape)
    )


def _slice_length(selection, shape):
    lengths = []
    for entry, extent in zip(selection, shape):
        start, stop, _step = entry.indices(extent)
        lengths.append(max(0, stop - start))
    return tuple(lengths)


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


@pytest.mark.parametrize("version", ["0.4", "0.5"])
@pytest.mark.parametrize(
    "layout,shape,chunks,pixel_size,unit,expected_t_spacing",
    [
        (
            "ZYX",
            (4, 5, 6),
            (2, 2, 3),
            [0.5, 0.25, 0.125],
            ["micrometer", "micrometer", "micrometer"],
            None,
        ),
        (
            "TZYX",
            (3, 4, 5, 6),
            (1, 2, 2, 3),
            [2.5, 0.5, 0.25, 0.125],
            ["second", "micrometer", "micrometer", "micrometer"],
            2.5,
        ),
    ],
)
def test_streaming_import_ome_zarr_task_lazy_bounded_matches_eager(
    tmp_path,
    monkeypatch,
    zarr_read_spy,
    version,
    layout,
    shape,
    chunks,
    pixel_size,
    unit,
    expected_t_spacing,
):
    data = np.linspace(1.0, 95.0, int(np.prod(shape)), dtype=np.float32).reshape(shape)
    path = write_ome_zarr_image(
        tmp_path / f"input-{version}-{layout}.ome.zarr",
        data,
        layout=layout.lower(),
        version=version,
        pixel_size=pixel_size,
        unit=unit,
        chunks=chunks,
        key="raw",
    )

    with streaming_mode(False):
        eager = import_image(
            path=path,
            key="raw",
            image_name="image",
            semantic_type="raw",
            stack_layout=layout,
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
            stack_layout="",
        )

    assert isinstance(streamed, PanSegImage)
    assert streamed.is_lazy
    assert streamed.shape == data.shape
    assert streamed.image_layout == ImageLayout(layout)
    assert streamed.voxel_size == eager.voxel_size
    assert streamed.voxel_size == VoxelSize(voxels_size=(0.5, 0.25, 0.125))
    assert streamed.properties.t_spacing == eager.properties.t_spacing
    assert streamed.properties.t_spacing == expected_t_spacing
    assert streamed.properties.t_unit == "s"
    assert streamed.name == eager.name
    assert zarr_read_spy == []
    with pytest.raises(ValueError, match="lazy"):
        streamed.get_data()

    selection = tuple(
        slice(1, max(2, extent - 1)) if index == 0 else slice(1, extent - 1)
        for index, extent in enumerate(shape)
    )
    computed = streamed.lazy_data[selection].compute()
    np.testing.assert_array_equal(computed, eager.get_data()[selection])
    assert zarr_read_spy
    assert all(
        not _is_full_region(region, data.shape)
        for _path, _array, region in zarr_read_spy
    )
    assert all(
        _slice_length(region, data.shape) <= chunks
        for _path, _array, region in zarr_read_spy
    )
    np.testing.assert_array_equal(streamed.lazy_data.compute(), eager.get_data())


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_streaming_import_multiscale_and_label_groups_match_eager(
    tmp_path, monkeypatch, zarr_read_spy, version
):
    shape = (4, 5, 6)
    base = np.linspace(1.0, 90.0, int(np.prod(shape)), dtype=np.float32).reshape(shape)
    coarser = np.zeros((2, 2, 3), dtype=np.float32)
    label_data = (
        np.arange(int(np.prod(shape)), dtype=np.uint16).reshape(shape) % 4
    ) + 1
    path = write_ome_zarr_pyramid(
        tmp_path / f"multiscale-{version}.ome.zarr",
        [base, coarser],
        layout="zyx",
        version=version,
        pixel_size=[0.5, 0.25, 0.125],
        unit=["micrometer", "micrometer", "micrometer"],
        chunks=[(2, 2, 3), (1, 1, 2)],
        key="raw",
    )
    write_ome_zarr_label(
        path,
        label_data,
        label_name="segmentation",
        parent_key="raw",
        layout="zyx",
        version=version,
        pixel_size=[0.5, 0.25, 0.125],
        unit=["micrometer", "micrometer", "micrometer"],
        chunks=(2, 2, 3),
    )

    with streaming_mode(False):
        eager_image = import_image(
            path=path,
            key="raw",
            image_name="image",
            semantic_type="raw",
            stack_layout="ZYX",
        )
        eager_label = import_image(
            path=path,
            key="raw/labels/segmentation",
            image_name="label",
            semantic_type="segmentation",
            stack_layout="ZYX",
        )
    assert isinstance(eager_image, PanSegImage)
    assert isinstance(eager_label, PanSegImage)
    assert not eager_image.is_lazy
    assert not eager_label.is_lazy

    def _fail_eager_load(*args, **kwargs):
        raise AssertionError("streaming import called the eager load path")

    monkeypatch.setattr(image_module, "smart_load_with_vs", _fail_eager_load)

    with streaming_mode(True):
        streamed_image = import_image_task(
            input_path=path,
            key="raw",
            image_name="image",
            semantic_type="raw",
            stack_layout="",
        )
        streamed_label = import_image_task(
            input_path=path,
            key="raw/labels/segmentation",
            image_name="label",
            semantic_type="segmentation",
            stack_layout="",
        )

    assert isinstance(streamed_image, PanSegImage)
    assert isinstance(streamed_label, PanSegImage)
    assert streamed_image.is_lazy
    assert streamed_label.is_lazy
    assert streamed_image.shape == eager_image.shape == base.shape
    assert streamed_image.voxel_size == eager_image.voxel_size
    assert streamed_label.shape == eager_label.shape == shape
    assert streamed_label.voxel_size == eager_label.voxel_size
    assert streamed_label.image_layout == ImageLayout.ZYX
    assert zarr_read_spy == []
    np.testing.assert_array_equal(
        streamed_image.lazy_data.compute(), eager_image.get_data()
    )
    np.testing.assert_array_equal(
        streamed_label.lazy_data.compute(), eager_label.get_data()
    )
    assert all(
        not _is_full_region(region, shape) and array_path.endswith("/s0")
        for _path, array_path, region in zarr_read_spy
    )


def test_streaming_sequence_of_ome_zarr_members_stacks_lazy(tmp_path, zarr_read_spy):
    paths = []
    expected = []
    for index, stem in enumerate(("a1", "a2", "a10")):
        data = np.full((4, 5), index + 1, dtype=np.uint16)
        expected.append(data)
        paths.append(
            write_ome_zarr_image(
                tmp_path / f"{stem}.ome.zarr",
                data,
                layout="yx",
                version="0.5",
                pixel_size=[0.25, 0.25],
                unit=["micrometer", "micrometer"],
                chunks=(2, 2),
            )
        )
    with streaming_mode(True):
        image = import_image(
            path=[paths[2], paths[0], paths[1]],
            image_name="sequence",
            semantic_type="segmentation",
            stack_layout="TYX",
        )
    assert isinstance(image, PanSegImage)
    assert image.is_lazy
    assert image.image_layout == ImageLayout.TYX
    assert image.shape == (3, 4, 5)
    assert zarr_read_spy == []
    np.testing.assert_array_equal(image.lazy_data.compute(), np.stack(expected, axis=0))
    assert zarr_read_spy


def test_streaming_native_zarr_import_works_and_eager_unchanged(
    tmp_path, monkeypatch, zarr_read_spy
):
    data = np.arange(3 * 4 * 5, dtype=np.uint16).reshape(3, 4, 5)
    path = write_native_zarr(
        tmp_path / "native.zarr",
        data,
        key="raw",
        chunks=(2, 2, 3),
        axis_order="ZYX",
        voxel_size=(0.5, 0.25, 0.25),
    )
    with streaming_mode(False):
        eager = import_image(
            path=path,
            key="raw",
            image_name="native",
            semantic_type="segmentation",
            stack_layout="ZYX",
        )
        assert isinstance(eager, PanSegImage)
        assert not eager.is_lazy
        assert isinstance(eager.get_data(), np.ndarray)
    assert zarr_read_spy == []

    def _fail_eager_load(*args, **kwargs):
        raise AssertionError("streaming import called the eager load path")

    monkeypatch.setattr(image_module, "smart_load_with_vs", _fail_eager_load)
    with streaming_mode(True):
        streamed = import_image_task(
            input_path=path,
            key="raw",
            image_name="native",
            semantic_type="segmentation",
            stack_layout="",
        )
    assert streamed.is_lazy
    assert streamed.shape == data.shape
    assert streamed.image_layout == ImageLayout.ZYX
    assert streamed.voxel_size == VoxelSize(voxels_size=(0.5, 0.25, 0.25))
    assert zarr_read_spy == []
    np.testing.assert_array_equal(streamed.lazy_data.compute(), eager.get_data())
    assert all(
        not _is_full_region(region, data.shape)
        and _slice_length(region, data.shape) <= (2, 2, 3)
        for _path, _array, region in zarr_read_spy
    )


def test_streaming_ome_zarr_refusals_on_both_dispatch_paths_before_reads(
    tmp_path, monkeypatch, zarr_read_spy, low_budget
):
    invalid = tmp_path / "invalid.ome.zarr"
    group = __import__("zarr").open_group(store=str(invalid), mode="w", zarr_format=3)
    group.create_array("s0", data=np.zeros((4, 5, 6), dtype=np.uint16))
    del group

    def _fail_eager_load(*args, **kwargs):
        raise AssertionError("unsupported streaming import fell back to eager")

    monkeypatch.setattr(image_module, "smart_load_with_vs", _fail_eager_load)

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as direct_error:
            import_image_task(
                input_path=invalid,
                key=None,
                image_name="invalid",
                semantic_type="raw",
                stack_layout="ZYX",
            )
        assert direct_error.value.task_name == "import_image_task"
        assert "OME-Zarr" in direct_error.value.reason
        registered = workflow_handler.func_registry.get_func("import_image_task")
        with pytest.raises(StreamingUnsupportedError) as headless_error:
            registered(
                input_path=invalid,
                key=None,
                image_name="invalid",
                semantic_type="raw",
                stack_layout="ZYX",
            )
        assert headless_error.value.task_name == "import_image_task"
    assert zarr_read_spy == []

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as url_error:
            import_image(
                path="https://example.com/input.ome.zarr",
                key=None,
                image_name="url",
                semantic_type="raw",
                stack_layout="ZYX",
            )
        assert url_error.value.task_name == "import_image"
        assert "local" in url_error.value.reason
        assert "https://example.com/input.ome.zarr" in url_error.value.reason
    assert zarr_read_spy == []

    malformed_zarr = tmp_path / "malformed-ngff.zarr"
    zarr_group = __import__("zarr").open_group(
        store=str(malformed_zarr), mode="w", zarr_format=3
    )
    zarr_group.create_array("s0", data=np.zeros((4, 5), dtype=np.uint16))
    zarr_group.attrs["multiscales"] = [{"version": "0.5"}]
    del zarr_group
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as malformed_error:
            import_image_task(
                input_path=malformed_zarr,
                key=None,
                image_name="malformed",
                semantic_type="raw",
                stack_layout="ZYX",
            )
        assert malformed_error.value.task_name == "import_image_task"
        assert "OME-Zarr" in malformed_error.value.reason
        registered = workflow_handler.func_registry.get_func("import_image_task")
        with pytest.raises(StreamingUnsupportedError) as malformed_headless_error:
            registered(
                input_path=malformed_zarr,
                key=None,
                image_name="malformed",
                semantic_type="raw",
                stack_layout="ZYX",
            )
        assert malformed_headless_error.value.task_name == "import_image_task"
        assert "OME-Zarr" in malformed_headless_error.value.reason
    assert zarr_read_spy == []

    chunked = write_ome_zarr_image(
        tmp_path / "chunked.ome.zarr",
        np.zeros((5, 6, 7), dtype=np.uint16),
        layout="zyx",
        version="0.5",
        pixel_size=[0.5, 0.25, 0.25],
        unit=["micrometer"] * 3,
        chunks=(2, 3, 4),
    )
    chunk_bytes = 2 * 3 * 4 * np.dtype("uint16").itemsize
    low_budget(chunk_bytes - 1)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as budget_error:
            import_image_task(
                input_path=chunked,
                key=None,
                image_name="chunked",
                semantic_type="segmentation",
                stack_layout="ZYX",
            )
        assert budget_error.value.task_name == "import_image_task"
        assert "chunk" in budget_error.value.reason
        assert "budget" in budget_error.value.reason
        registered = workflow_handler.func_registry.get_func("import_image_task")
        with pytest.raises(StreamingUnsupportedError) as headless_budget_error:
            registered(
                input_path=chunked,
                key=None,
                image_name="chunked",
                semantic_type="segmentation",
                stack_layout="ZYX",
            )
        assert headless_budget_error.value.task_name == "import_image_task"
    assert zarr_read_spy == []


def test_headless_streaming_ome_zarr_import_to_hdf5_workflow(
    tmp_path, monkeypatch, zarr_read_spy
):
    data = np.linspace(0.5, 11.0, 4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    input_path = write_ome_zarr_image(
        tmp_path / "input.ome.zarr",
        data,
        layout="zyx",
        version="0.5",
        pixel_size=[0.5, 0.25, 0.125],
        unit=["micrometer", "micrometer", "micrometer"],
        chunks=(2, 2, 3),
        key="raw",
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
        assert not eager_import.is_lazy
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

    def _fail_eager_load(*args, **kwargs):
        raise AssertionError("headless streaming import called the eager path")

    monkeypatch.setattr(image_module, "smart_load_with_vs", _fail_eager_load)

    run_headless_workflow(workflow_path)

    assert zarr_read_spy
    assert all(
        not _is_full_region(region, data.shape) and array_path == "raw/s0"
        for _path, array_path, region in zarr_read_spy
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


def test_eager_ome_zarr_import_unchanged_when_streaming_off(tmp_path, zarr_read_spy):
    data = np.linspace(1.0, 9.0, 3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    path = write_ome_zarr_image(
        tmp_path / "eager.ome.zarr",
        data,
        layout="zyx",
        version="0.4",
        pixel_size=[0.5, 0.25, 0.25],
        unit=["micrometer", "micrometer", "micrometer"],
        chunks=(2, 2, 3),
        key="raw",
    )
    with streaming_mode(False):
        imported = import_image(
            path=path,
            key="raw",
            image_name="eager",
            semantic_type="raw",
            stack_layout="ZYX",
        )
        assert isinstance(imported, PanSegImage)
        assert not imported.is_lazy
        assert isinstance(imported.get_data(), np.ndarray)
        assert imported.get_data().shape == data.shape
    assert zarr_read_spy == []


def test_native_zarr_streaming_export_still_unsupported(tmp_path):
    data = np.arange(4 * 6, dtype=np.uint16).reshape(4, 6) + 1
    path = write_native_zarr(tmp_path / "native.zarr", data, key="raw", chunks=(2, 3))
    with streaming_mode(True):
        imported = import_image_task(
            input_path=path,
            key="raw",
            image_name="native",
            semantic_type="segmentation",
            stack_layout="YX",
        )
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            save_image(
                imported,
                tmp_path / "out",
                "native",
                key="raw",
                scale_to_origin=False,
                export_format="zarr",
                data_type="uint16",
            )
    assert exc_info.value.task_name == "export_image_task"
