"""Task/export tests for streaming TIFF and explicitly grouped TIFF sequences."""

from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml

import panseg.io.tiff_streaming as tiff_streaming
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
from panseg.io.tiff import read_ome_time_spacing, read_tiff_voxel_size
from panseg.io.tiff_streaming import TiffStreamingWriter
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.io_tasks import export_image_task, import_image_task
from panseg.tasks.workflow_handler import workflow_handler
from tests.streaming.lazy_source import SliceLoggedSource


@pytest.fixture(autouse=True)
def _clean_workflow_state():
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


@pytest.fixture
def tiff_read_spy(monkeypatch):
    calls = []

    def memmap_spy(path, series_index, selection):
        calls.append(("memmap", Path(path), series_index, selection))
        return original_memmap(path, series_index, selection)

    def zarr_spy(path, series_index, selection):
        calls.append(("zarr", Path(path), series_index, selection))
        return original_zarr(path, series_index, selection)

    original_memmap = tiff_streaming.read_tiff_memmap_region
    original_zarr = tiff_streaming.read_tiff_zarr_region
    monkeypatch.setattr(tiff_streaming, "read_tiff_memmap_region", memmap_spy)
    monkeypatch.setattr(tiff_streaming, "read_tiff_zarr_region", zarr_spy)
    return calls


def _write_tiff(path, data, *, compression=None, resolution=(2.0, 2.0), **kwargs):
    kwargs.setdefault("photometric", "minisblack")
    if compression is not None:
        kwargs["compression"] = compression
    tifffile.imwrite(path, np.asarray(data), resolution=resolution, **kwargs)
    return path


def _write_ome_tiff(
    path,
    data,
    *,
    axes,
    physical=(0.5, 0.25, 0.25),
    time_increment=None,
    **kwargs,
):
    z, y, x = physical
    metadata = {
        "axes": axes,
        "PhysicalSizeX": x,
        "PhysicalSizeXUnit": "um",
        "PhysicalSizeY": y,
        "PhysicalSizeYUnit": "um",
        "PhysicalSizeZ": z,
        "PhysicalSizeZUnit": "um",
    }
    if time_increment is not None:
        metadata["TimeIncrement"] = time_increment
        metadata["TimeIncrementUnit"] = "s"
    kwargs.setdefault("photometric", "minisblack")
    tifffile.imwrite(
        path,
        np.asarray(data),
        ome=True,
        metadata=metadata,
        resolution=(1.0 / max(x, 1e-9), 1.0 / max(y, 1e-9)),
        **kwargs,
    )
    return path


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


def _is_full_region(selection, shape):
    return all(
        isinstance(entry, slice)
        and entry.start in (None, 0)
        and entry.stop in (None, extent)
        and entry.step in (None, 1)
        for entry, extent in zip(selection, shape)
    )


def test_streaming_tiff_grouped_sequence_lazy_per_file_spatial_access_and_skip(
    tmp_path, tiff_read_spy
):
    corrupt = tmp_path / "a0.tiff"
    corrupt.write_bytes(b"not a tiff")
    paths = {}
    expected = {}
    for stem, value in (("a1", 1), ("a2", 2), ("a3", 3)):
        data = np.full((20, 20), value, dtype=np.uint16)
        data[4:8, 4:8] = value + 10
        expected[stem] = data
        paths[stem] = _write_tiff(
            tmp_path / f"{stem}.tiff",
            data,
            compression="zlib",
            tile=(16, 16),
        )

    with streaming_mode(True):
        image = import_image(
            path=[paths["a3"], corrupt, paths["a1"], paths["a2"]],
            key=None,
            image_name="sequence",
            semantic_type="segmentation",
            stack_layout="TYX[1:3,:,:]",
        )
    assert isinstance(image, PanSegImage)
    assert image.is_lazy
    assert image.image_layout == ImageLayout.TYX
    assert image.shape == (2, 20, 20)
    assert image.properties.t_spacing is None
    assert tiff_read_spy == []

    # Spatial access within one selected timepoint reads only that member.
    spatial = image.lazy_data[1, 4:8, 4:8].compute()
    np.testing.assert_array_equal(spatial, expected["a2"][4:8, 4:8])
    assert {path.name for _backend, path, _series, _selection in tiff_read_spy} == {
        "a2.tiff"
    }
    assert all(
        not _is_full_region(selection, (20, 20))
        for _backend, _path, _series, selection in tiff_read_spy
    )

    tiff_read_spy.clear()
    np.testing.assert_array_equal(
        image.lazy_data.compute(), np.stack([expected["a1"], expected["a2"]], axis=0)
    )
    assert {path.name for _backend, path, _series, _selection in tiff_read_spy} == {
        "a1.tiff",
        "a2.tiff",
    }
    assert "a0.tiff" not in {path.name for _b, path, _s, _sel in tiff_read_spy}


def test_streaming_tiff_grouped_sequence_selection_skips_missing_unselected(
    tmp_path, tiff_read_spy
):
    existing = _write_tiff(
        tmp_path / "a1.tiff",
        np.full((20, 20), 7, dtype=np.uint16),
        compression="zlib",
    )
    missing = tmp_path / "a0.tiff"
    with streaming_mode(True):
        image = import_image(
            path=[missing, existing],
            image_name="sequence",
            semantic_type="segmentation",
            stack_layout="TYX[1:2,:,:]",
        )
    assert isinstance(image, PanSegImage)
    assert image.image_layout == ImageLayout.YX
    assert image.shape == (20, 20)
    assert tiff_read_spy == []
    np.testing.assert_array_equal(image.lazy_data.compute(), np.full((20, 20), 7))
    assert {path.name for _b, path, _s, _sel in tiff_read_spy} == {"a1.tiff"}


@pytest.mark.parametrize(
    "case,stack_layout,field_fragment",
    [
        ("shape", "TYX", "shape"),
        ("channel count", "TCYX", "channel count"),
        ("voxel_size", "TYX", "voxel_size"),
        ("layout", "TCYX", "layout"),
    ],
)
def test_streaming_tiff_grouped_member_validation_before_reads(
    tmp_path, tiff_read_spy, case, stack_layout, field_fragment
):
    first_path = tmp_path / "first.tiff"
    second_path = tmp_path / "second_bad.tiff"
    if case == "shape":
        _write_tiff(first_path, np.zeros((20, 20), dtype=np.uint16))
        _write_tiff(second_path, np.zeros((21, 20), dtype=np.uint16))
    elif case == "channel count":
        _write_ome_tiff(
            first_path,
            np.zeros((2, 20, 20), dtype=np.uint16),
            axes="CYX",
        )
        _write_ome_tiff(
            second_path,
            np.zeros((3, 20, 20), dtype=np.uint16),
            axes="CYX",
        )
    elif case == "voxel_size":
        _write_ome_tiff(
            first_path,
            np.zeros((20, 20), dtype=np.uint16),
            axes="YX",
            physical=(0.5, 0.25, 0.25),
        )
        _write_ome_tiff(
            second_path,
            np.zeros((20, 20), dtype=np.uint16),
            axes="YX",
            physical=(1.0, 0.25, 0.25),
        )
    else:
        _write_ome_tiff(
            first_path,
            np.zeros((2, 20, 20), dtype=np.uint16),
            axes="CYX",
        )
        _write_ome_tiff(
            second_path,
            np.zeros((2, 20, 20), dtype=np.uint16),
            axes="ZYX",
        )

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as plan_exc:
            plan_streaming_import(
                [first_path, second_path],
                stack_layout=stack_layout,
                task_name="import_image_task",
            )
        assert plan_exc.value.task_name == "import_image_task"
        assert "second_bad.tiff" in plan_exc.value.reason
        assert field_fragment in plan_exc.value.reason
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            import_image_task(
                input_path=[first_path, second_path],
                key=None,
                semantic_type="segmentation",
                stack_layout=stack_layout,
                image_name="sequence",
            )
        assert exc_info.value.task_name == "import_image_task"
        assert "second_bad.tiff" in exc_info.value.reason
        assert field_fragment in exc_info.value.reason
    assert tiff_read_spy == []


@pytest.mark.parametrize(
    "layout,shape,semantic_type,raw_dtype,export_dtype,t_spacing",
    [
        (
            "TYX",
            (2, 20, 23),
            SemanticType.RAW,
            "float32",
            "uint16",
            2.5,
        ),
        (
            "TZYX",
            (2, 2, 20, 20),
            SemanticType.SEGMENTATION,
            "uint16",
            "uint16",
            None,
        ),
    ],
)
def test_streaming_tiff_export_roundtrip_matches_eager_metadata_values_and_bounded_writes(
    tmp_path,
    monkeypatch,
    layout,
    shape,
    semantic_type,
    raw_dtype,
    export_dtype,
    t_spacing,
):
    size = int(np.prod(shape))
    if semantic_type == SemanticType.SEGMENTATION:
        data = ((np.arange(size, dtype=np.uint16) % 13) + 5).reshape(shape)
    else:
        data = np.linspace(-1.5, 8.25, size, dtype=np.float32).reshape(shape)
    layout_enum = ImageLayout(layout)
    chunks = tuple(max(1, extent // 2) for extent in shape)
    voxel_size = VoxelSize(voxels_size=(0.5, 0.25, 0.125))
    lazy_image, source = _make_lazy_image(
        data,
        layout=layout_enum,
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
            image_layout=layout_enum,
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
            scale_to_origin=False,
            export_format="tiff",
            data_type=export_dtype,
        )

    opened = []
    writes = []
    target_existed_during_write = []
    original_open = TiffStreamingWriter.open
    original_write = TiffStreamingWriter.write_region

    with monkeypatch.context() as patch:

        def spy_open(self):
            opened.append(self)
            return original_open(self)

        def spy_write(self, selection, block):
            writes.append((selection, np.asarray(block).copy()))
            target_existed_during_write.append((streamed_dir / "out.ome.tiff").exists())
            return original_write(self, selection, block)

        patch.setattr(TiffStreamingWriter, "open", spy_open)
        patch.setattr(TiffStreamingWriter, "write_region", spy_write)

        def _fail_get_data(self, *args, **kwargs):
            raise AssertionError("streaming export called eager get_data()")

        patch.setattr(PanSegImage, "get_data", _fail_get_data)
        with streaming_mode(True):
            export_image_task(
                image=lazy_image,
                export_directory=streamed_dir,
                name_pattern="out",
                key=None,
                scale_to_origin=False,
                export_format="tiff",
                data_type=export_dtype,
            )

    assert len(opened) == 1
    writer = opened[0]
    assert len(writes) > 1
    assert target_existed_during_write == [False] * len(writes)
    for selection, block in writes:
        assert tuple(block.shape) == tuple(
            (entry.stop or extent) - (entry.start or 0)
            for entry, extent in zip(selection, shape)
        )
        assert all(
            entry.start % chunk == 0
            for entry, chunk in zip(selection, writer.chunk_shape)
        )
    assert source.request_count > 0
    assert all(not _is_full_region(region, data.shape) for region in source.requests)

    eager_path = eager_dir / "out.ome.tiff"
    streamed_path = streamed_dir / "out.ome.tiff"
    assert eager_path.exists()
    assert list(streamed_dir.iterdir()) == [streamed_path]
    with (
        tifffile.TiffFile(eager_path) as eager_tiff,
        tifffile.TiffFile(streamed_path) as streamed_tiff,
    ):
        assert streamed_tiff.series[0].axes == eager_tiff.series[0].axes == layout
        assert streamed_tiff.series[0].shape == eager_tiff.series[0].shape == shape
        assert str(streamed_tiff.series[0].dtype) == export_dtype
        assert streamed_tiff.series[0].dtype == eager_tiff.series[0].dtype
        assert streamed_tiff.series[0].keyframe.is_tiled is True
        assert streamed_tiff.imagej_metadata is None
        assert streamed_tiff.ome_metadata is not None
        np.testing.assert_array_equal(streamed_tiff.asarray(), eager_tiff.asarray())
    assert read_tiff_voxel_size(streamed_path) == read_tiff_voxel_size(eager_path)
    assert read_tiff_voxel_size(streamed_path) == voxel_size
    assert read_ome_time_spacing(streamed_path) == read_ome_time_spacing(eager_path)
    assert read_ome_time_spacing(streamed_path) == (
        t_spacing if "T" in layout else None,
        "s",
    )


def test_streaming_tiff_export_refuses_existing_and_unsupported_params_before_reads(
    tmp_path, monkeypatch
):
    image, source = _make_lazy_image(
        np.zeros((4, 20, 20), dtype=np.float32),
        layout=ImageLayout.TYX,
        chunks=(1, 10, 10),
        t_spacing=1.0,
    )
    scaled_image, scaled_source = _make_lazy_image(
        np.zeros((4, 20), dtype=np.float32),
        layout=ImageLayout.YX,
        voxel_size=VoxelSize(voxels_size=(0.5, 0.5, 0.5)),
        original_voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
    )
    label_image, label_source = _make_lazy_image(
        np.arange(4 * 20, dtype=np.uint16).reshape(4, 20) + 3,
        layout=ImageLayout.YX,
        semantic_type=SemanticType.SEGMENTATION,
    )

    destination = tmp_path / "existing.ome.tiff"
    original = b"existing-destination"
    destination.write_bytes(original)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            export_image_task(
                image=image,
                export_directory=tmp_path,
                name_pattern="existing",
                key=None,
                scale_to_origin=False,
                export_format="tiff",
                data_type="uint16",
            )
        assert exc_info.value.task_name == "export_image_task"
        assert "fresh destination" in exc_info.value.reason
        registered = workflow_handler.func_registry.get_func("export_image_task")
        with pytest.raises(StreamingUnsupportedError) as headless_error:
            registered(
                image=image,
                export_directory=tmp_path,
                name_pattern="existing",
                key=None,
                scale_to_origin=False,
                export_format="tiff",
                data_type="uint16",
            )
        assert headless_error.value.task_name == "export_image_task"
    assert source.request_count == 0
    assert destination.read_bytes() == original
    assert list(tmp_path.iterdir()) == [destination]

    cases = [
        (
            image,
            source,
            {"export_format": "tiff", "export_mesh": "glb"},
            "mesh",
        ),
        (
            scaled_image,
            scaled_source,
            {"export_format": "tiff", "scale_to_origin": True},
            "resampling",
        ),
        (
            label_image,
            label_source,
            {
                "export_format": "tiff",
                "scale_to_origin": False,
                "data_type": "float32",
            },
            "label",
        ),
        (
            image,
            source,
            {"export_format": "tiff", "data_type": "int16"},
            "data type",
        ),
    ]
    for image_arg, source_arg, overrides, fragment in cases:
        kwargs = {
            "image": image_arg,
            "export_directory": tmp_path,
            "name_pattern": "refused",
            "key": None,
            "scale_to_origin": False,
            "export_format": "tiff",
            "data_type": "uint16",
        }
        kwargs.update(overrides)
        with streaming_mode(True):
            with pytest.raises(StreamingUnsupportedError) as exc_info:
                export_image_task(**kwargs)
            assert exc_info.value.task_name == "export_image_task"
            assert fragment in exc_info.value.reason.lower()
        assert source_arg.request_count == 0
        assert list(tmp_path.iterdir()) == [destination]


def test_streaming_tiff_export_budget_refusal_reads_no_source_pixels(
    tmp_path, low_budget
):
    image, source = _make_lazy_image(
        np.zeros((2, 20, 20), dtype=np.float32),
        layout=ImageLayout.TYX,
        chunks=(1, 10, 10),
    )
    export_dir = tmp_path / "refused"
    low_budget(2 * 16 * 16 * np.dtype("uint16").itemsize - 1)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            export_image_task(
                image=image,
                export_directory=export_dir,
                name_pattern="out",
                key=None,
                scale_to_origin=False,
                export_format="tiff",
                data_type="uint16",
            )
        assert exc_info.value.task_name == "export_image_task"
        assert "budget" in exc_info.value.reason
        assert "tile" in exc_info.value.reason
        assert source.request_count == 0
        assert not export_dir.exists()
        with pytest.raises(StreamingUnsupportedError) as direct_exc:
            save_image(
                image,
                export_dir,
                "out",
                key=None,
                scale_to_origin=False,
                export_format="tiff",
                data_type="uint16",
            )
        assert "budget" in direct_exc.value.reason
    assert source.request_count == 0
    assert not export_dir.exists()


@pytest.mark.parametrize("error_kind", ["failure", "cancellation"])
def test_streaming_tiff_export_failure_and_cancellation_cleanup(
    tmp_path, monkeypatch, error_kind
):
    image, _source = _make_lazy_image(
        np.linspace(0, 1, 2 * 20 * 20, dtype=np.float32).reshape(2, 20, 20),
        layout=ImageLayout.TYX,
        chunks=(1, 10, 10),
    )
    export_dir = tmp_path / "export"
    calls = []

    def failing_write(self, selection, block):
        calls.append(selection)
        if error_kind == "failure":
            raise RuntimeError("simulated write failure")
        raise KeyboardInterrupt("simulated cancellation")

    monkeypatch.setattr(TiffStreamingWriter, "write_region", failing_write)
    with streaming_mode(True):
        if error_kind == "failure":
            with pytest.raises(RuntimeError, match="simulated write failure"):
                save_image(
                    image,
                    export_dir,
                    "out",
                    key=None,
                    scale_to_origin=False,
                    export_format="tiff",
                    data_type="uint16",
                )
        else:
            with pytest.raises(KeyboardInterrupt):
                export_image_task(
                    image=image,
                    export_directory=export_dir,
                    name_pattern="out",
                    key=None,
                    scale_to_origin=False,
                    export_format="tiff",
                    data_type="uint16",
                )
    assert calls
    assert not (export_dir / "out.ome.tiff").exists()
    if export_dir.exists():
        assert list(export_dir.iterdir()) == []


def test_headless_streaming_tiff_workflow_roundtrip(tmp_path, tiff_read_spy):
    data = np.linspace(0.5, 11.0, 2 * 2 * 20 * 20, dtype=np.float32).reshape(
        2, 2, 20, 20
    )
    input_path = _write_ome_tiff(
        tmp_path / "input.ome.tiff",
        data,
        axes="TZYX",
        physical=(0.5, 0.25, 0.125),
        time_increment=2.5,
        tile=(16, 16),
        compression="zlib",
    )

    workflow_handler.clean_dag()
    with streaming_mode(False):
        eager_import = import_image_task(
            input_path=input_path,
            key=None,
            semantic_type="raw",
            stack_layout="TZYX",
            image_name="input",
        )
        assert isinstance(eager_import, PanSegImage)
        export_image_task(
            image=eager_import,
            export_directory=tmp_path / "expected",
            name_pattern="result",
            key=None,
            scale_to_origin=False,
            export_format="tiff",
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

    run_headless_workflow(workflow_path)

    assert tiff_read_spy
    assert all(path == input_path for _backend, path, _series, _sel in tiff_read_spy)
    assert all(
        not _is_full_region(selection, data.shape)
        for _backend, _path, _series, selection in tiff_read_spy
    )
    output_path = output_dir / "result.ome.tiff"
    assert output_path.exists()
    with (
        tifffile.TiffFile(tmp_path / "expected" / "result.ome.tiff") as expected,
        tifffile.TiffFile(output_path) as output,
    ):
        assert output.series[0].axes == expected.series[0].axes == "TZYX"
        assert output.series[0].shape == expected.series[0].shape == data.shape
        assert output.series[0].keyframe.is_tiled is True
        np.testing.assert_array_equal(output.asarray(), expected.asarray())
    assert read_tiff_voxel_size(output_path) == VoxelSize(
        voxels_size=(0.5, 0.25, 0.125)
    )
    assert read_ome_time_spacing(output_path) == (2.5, "s")


def test_headless_streaming_grouped_tiff_series_with_time_selection(
    tmp_path, tiff_read_spy
):
    top = tmp_path / "inputs"
    series_dir = top / "series_a"
    series_dir.mkdir(parents=True)
    (series_dir / "a1.tiff").write_bytes(b"not a tiff")
    expected = []
    for stem, value in (("a2", 2), ("a3", 3)):
        data = np.full((20, 20), value, dtype=np.uint16)
        expected.append(data)
        _write_tiff(
            series_dir / f"{stem}.tiff", data, compression="zlib", tile=(16, 16)
        )

    recording = _write_ome_tiff(
        tmp_path / "record.ome.tiff",
        np.zeros((3, 20, 20), dtype=np.uint16),
        axes="TYX",
        physical=(0.5, 0.25, 0.25),
    )
    workflow_handler.clean_dag()
    with streaming_mode(False):
        imported = import_image_task(
            input_path=recording,
            key=None,
            semantic_type="segmentation",
            stack_layout="TYX[1:3]",
            image_name="recording",
        )
        assert isinstance(imported, PanSegImage)
        export_image_task(
            image=imported,
            export_directory=tmp_path / "record_out",
            name_pattern="{file_name}_export",
            key=None,
            scale_to_origin=False,
            export_format="tiff",
            data_type="uint16",
        )
    workflow_handler.set_streaming(True)
    workflow_path = tmp_path / "workflow.yaml"
    workflow_handler.save_to_yaml(workflow_path)
    config = yaml.safe_load(workflow_path.read_text())
    output_dir = tmp_path / "series_out"
    config["inputs"] = [
        {
            "input_path": str(top),
            "export_directory": str(output_dir),
            "name_pattern": "{file_name}_export",
        }
    ]
    workflow_path.write_text(yaml.safe_dump(config))

    run_headless_workflow(workflow_path)

    assert tiff_read_spy
    assert {path.name for _b, path, _s, _sel in tiff_read_spy} == {
        "a2.tiff",
        "a3.tiff",
    }
    outputs = list(output_dir.glob("*_export.ome.tiff"))
    assert len(outputs) == 1, outputs
    with tifffile.TiffFile(outputs[0]) as tiff:
        assert tiff.series[0].axes == "TYX"
        assert tiff.series[0].shape == (2, 20, 20)
        assert tiff.series[0].keyframe.is_tiled is True
        np.testing.assert_array_equal(tiff.asarray(), np.stack(expected, axis=0))
    assert read_ome_time_spacing(outputs[0]) == (None, "s")


def test_streaming_tiff_whole_plane_strip_import_refuses_subplane_slicing_before_reads(
    tmp_path, tiff_read_spy
):
    data = np.arange(2 * 8 * 10, dtype=np.uint16).reshape(2, 8, 10)
    path = _write_tiff(tmp_path / "planestrip.tiff", data, compression="zlib")
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            import_image(
                path=path,
                image_name="sliced",
                semantic_type="segmentation",
                stack_layout="ZYX[:, :4, :]",
            )
        assert exc_info.value.task_name == "import_image"
        assert "sub-plane" in exc_info.value.reason
        assert tiff_read_spy == []

        selected = import_image(
            path=path,
            image_name="plane",
            semantic_type="segmentation",
            stack_layout="ZYX[0:1]",
        )
    assert isinstance(selected, PanSegImage)
    assert selected.is_lazy
    assert selected.image_layout == ImageLayout.YX
    assert selected.shape == (8, 10)
    assert tiff_read_spy == []
    np.testing.assert_array_equal(selected.lazy_data.compute(), data[0])
    assert tiff_read_spy


def test_eager_tiff_import_export_unchanged_when_streaming_off(tmp_path):
    data = np.arange(2 * 20 * 20, dtype=np.uint16).reshape(2, 20, 20)
    input_path = _write_tiff(
        tmp_path / "eager.tiff", data, metadata={"axes": "ZYX"}, resolution=(4, 5)
    )
    with streaming_mode(False):
        imported = import_image(
            path=input_path,
            key=None,
            image_name="eager",
            semantic_type="raw",
            stack_layout="ZYX",
        )
        assert isinstance(imported, PanSegImage)
        assert not imported.is_lazy
        assert isinstance(imported.lazy_data, np.ndarray)
        output_dir = tmp_path / "eager_output"
        save_image(
            imported,
            output_dir,
            "out",
            key=None,
            scale_to_origin=False,
            export_format="tiff",
            data_type="uint16",
        )
    # The eager TIFF writer still keeps its ImageJ branch for a small non-T
    # stack instead of switching to the streaming tiled OME-TIFF writer.
    eager_path = output_dir / "out.tiff"
    assert eager_path.exists()
    with tifffile.TiffFile(eager_path) as tiff:
        assert tiff.imagej_metadata is not None
        assert tiff.ome_metadata is None
