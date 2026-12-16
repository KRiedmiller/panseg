"""Tests for the registered streaming reader/writer adapter seam."""

from pathlib import Path

import numpy as np
import pytest

import panseg.io.adapters as adapters
from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
    plan_streaming_export,
    save_image,
)
from panseg.core.streaming import (
    StreamingUnsupportedError,
    WorkingSet,
    streaming_mode,
)
from panseg.io.adapters import (
    DestinationMetadata,
    FormatWriter,
    create_streaming_writer,
    get_streaming_reader_spec,
    register_streaming_reader,
    register_streaming_writer,
)
from panseg.io.voxelsize import VoxelSize
from tests.streaming.lazy_source import SliceLoggedSource


@pytest.fixture(autouse=True)
def _restore_adapter_registries():
    adapters._ensure_builtin_adapters()
    reader_specs = dict(adapters._READER_SPECS)
    reader_extensions = dict(adapters._READER_EXTENSIONS)
    writer_specs = dict(adapters._WRITER_SPECS)
    yield
    adapters._READER_SPECS.clear()
    adapters._READER_SPECS.update(reader_specs)
    adapters._READER_EXTENSIONS.clear()
    adapters._READER_EXTENSIONS.update(reader_extensions)
    adapters._WRITER_SPECS.clear()
    adapters._WRITER_SPECS.update(writer_specs)


def _make_image(data, *, semantic_type=SemanticType.RAW, lazy=True):
    data = np.asarray(data)
    voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    properties = ImageProperties(
        name="input",
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        original_voxel_size=voxel_size,
        image_layout=ImageLayout.YX,
    )
    if not lazy:
        return PanSegImage(data, properties)
    source = SliceLoggedSource(data)
    chunks = tuple(max(1, size // 2) for size in data.shape)
    return PanSegImage(source.to_dask(chunks=chunks), properties), source


class _RecordingDummyWriter(FormatWriter):
    def __init__(
        self,
        *,
        path,
        key=None,
        shape=(),
        dtype="uint16",
        voxel_size=None,
        axis_order=None,
        t_spacing=None,
        t_spacing_unit="s",
        semantic_type=None,
        image_type=None,
        label_name=None,
        format_extras=None,
        task_name="dummy",
        working_set=None,
        **kwargs,
    ):
        self.path = Path(path)
        self.key = key
        self.shape = tuple(int(size) for size in shape)
        self.dtype = np.dtype(dtype)
        self.chunk_shape = self.shape
        self.task_name = task_name
        self.events = ["init"]
        self.destination = DestinationMetadata(
            path=self.path,
            key=key,
            shape=self.shape,
            dtype=self.dtype,
            voxel_size=voxel_size,
            axis_order=axis_order,
            t_spacing=t_spacing,
            t_spacing_unit=t_spacing_unit,
            semantic_type=semantic_type,
            image_type=image_type,
            label_name=label_name,
            format_extras=format_extras or {},
        )
        self.extra_kwargs = kwargs
        self._working_set = working_set or WorkingSet(
            "dummy write block", output_buffers=1
        )

    def open(self) -> None:
        self.events.append("open")

    def write_region(self, selection, block) -> None:
        self.events.append("write")

    def commit(self) -> None:
        self.events.append("commit")

    def abort(self) -> None:
        self.events.append("abort")

    def working_set(self) -> WorkingSet:
        self.events.append("working_set")
        return self._working_set


def test_reader_dispatch_uses_longest_registered_compound_suffix():
    register_streaming_reader(
        "probe_ome_zarr", [".ome.zarr"], lambda *args, **kwargs: None
    )
    register_streaming_reader("probe_zarr", [".zarr"], lambda *args, **kwargs: None)

    assert get_streaming_reader_spec("sample.ome.zarr").name == "probe_ome_zarr"
    assert get_streaming_reader_spec("sample.zarr").name == "probe_zarr"
    assert get_streaming_reader_spec("/tmp/sample.ome.zarr").name == "probe_ome_zarr"
    assert get_streaming_reader_spec("/tmp/sample.ome.zarr/plain") is None


def test_writer_factory_receives_destination_metadata_and_zarr_label_extras(tmp_path):
    captured = []

    def factory(**kwargs):
        captured.append(kwargs)
        return _RecordingDummyWriter(**kwargs)

    register_streaming_writer("probe_ome_zarr_writer", factory, formats=("ome.zarr",))
    label_image = _make_image(
        np.arange(24, dtype=np.uint16).reshape(4, 6) + 3,
        semantic_type=SemanticType.SEGMENTATION,
        lazy=False,
    )

    with streaming_mode(True):
        working_sets = plan_streaming_export(
            label_image,
            tmp_path,
            "out",
            key="raw",
            scale_to_origin=False,
            export_format="ome.zarr",
            data_type="uint16",
        )

    assert len(captured) == 1
    kwargs = captured[0]
    assert kwargs["path"] == tmp_path / "out.ome.zarr"
    assert kwargs["key"] == "raw"
    assert kwargs["semantic_type"] == "segmentation"
    assert kwargs["image_type"] == "labels"
    assert kwargs["label_name"] == "segmentation"
    assert kwargs["format_extras"] == {"label_name": "segmentation"}
    assert working_sets == [WorkingSet("dummy write block", output_buffers=1)]


def test_h5_streaming_writer_stores_destination_metadata(tmp_path):
    writer = create_streaming_writer(
        "h5",
        task_name="export_image_task",
        path=tmp_path / "out.h5",
        key="raw",
        shape=(4, 6),
        dtype="uint16",
        voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
        axis_order="YX",
        semantic_type="raw",
        image_type="image",
        label_name=None,
        format_extras={},
    )
    assert writer.semantic_type == "raw"
    assert writer.image_type == "image"
    assert writer.label_name is None
    assert writer.destination.semantic_type == "raw"
    assert writer.destination.image_type == "image"
    assert writer.destination.format_extras == {}


def test_streaming_export_aborts_after_successful_commit(tmp_path):
    created = []

    def factory(**kwargs):
        writer = _RecordingDummyWriter(**kwargs)
        created.append(writer)
        return writer

    register_streaming_writer("probe_success_cleanup", factory, formats=("probe",))
    image, _source = _make_image(np.arange(24, dtype=np.uint16).reshape(4, 6))

    with streaming_mode(True):
        save_image(
            image,
            tmp_path,
            "out",
            key="raw",
            scale_to_origin=False,
            export_format="probe",
            data_type="uint16",
        )

    assert len(created) == 1
    assert created[0].events[-2:] == ["commit", "abort"]


def test_direct_save_image_checks_working_set_before_open(tmp_path, low_budget):
    created = []

    def factory(**kwargs):
        writer = _RecordingDummyWriter(
            **kwargs,
            working_set=WorkingSet("dummy write block", output_buffers=100),
        )
        created.append(writer)
        return writer

    register_streaming_writer("probe_direct_save", factory, formats=("probe",))
    image, source = _make_image(np.zeros((4, 6), dtype=np.float32))
    low_budget(10)

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            save_image(
                image,
                tmp_path,
                "out",
                key="raw",
                scale_to_origin=False,
                export_format="probe",
                data_type="uint16",
            )

    assert exc_info.value.task_name == "export_image_task"
    assert "needs 100 bytes" in exc_info.value.reason
    assert "budget" in exc_info.value.reason
    assert len(created) == 1
    assert created[0].events[0] == "init"
    assert "working_set" in created[0].events
    assert "open" not in created[0].events
    assert "abort" in created[0].events
    assert source.request_count == 0
    assert list(tmp_path.iterdir()) == []
