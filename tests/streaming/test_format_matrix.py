"""Ticket 36: four slow streaming format/time-series acceptance cells.

Cells exercise the real format adapters end to end through
``import_image_task -> export_image_task`` with bounded read accounting,
bounded aligned writer groups, private staging publication/cleanup, and
logical metadata/value parity with eager export:

* chunked HDF5 ZYX -> OME-Zarr 0.5 ZYX
* OME-Zarr 0.4 ZYX -> chunked HDF5 ZYX
* OME-Zarr 0.4 TZYX -> OME-Zarr 0.5 TZYX
* HDF5 TZYX with an explicit time axis -> HDF5 TZYX

All fixtures are generated deterministically inside the tests with fixed seeds
and awkward chunk boundaries; no binary fixtures are committed.  TIFF layouts
and grouped sequences remain covered at the adapter/read-accounting level in
their own test modules.
"""

from __future__ import annotations

import math

import h5py
import numpy as np
import pytest
import zarr
from clearscale import OmeZarrGroup

import panseg.io.h5 as h5_module
import panseg.io.zarr_streaming as zarr_streaming
from panseg.core.streaming import streaming_mode
from panseg.io.h5 import H5StreamingWriter
from panseg.io.ome_zarr import (
    list_ome_zarr_keys,
    load_ome_zarr,
    read_ome_zarr_time_spacing,
    read_ome_zarr_voxel_size,
)
from panseg.io.ome_zarr_writer import OmeZarrStreamingWriter
from panseg.tasks.io_tasks import export_image_task, import_image_task
from panseg.tasks.workflow_handler import workflow_handler
from tests.streaming.zarr_fixtures import write_ome_zarr_image

pytestmark = pytest.mark.slow


@pytest.fixture(autouse=True)
def _clean_dag():
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    yield
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)


def _cell_data(shape: tuple[int, ...], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    data = rng.random(shape).astype(np.float32)
    data.flat[0] = 0.0
    data.flat[-1] = 1.0
    return data


def _write_h5_input(
    path,
    data,
    *,
    chunks,
    layout,
    voxel_size,
    t_spacing=None,
):
    with h5py.File(path, "w") as h5_file:
        dataset = h5_file.create_dataset("raw", data=np.asarray(data), chunks=chunks)
        dataset.attrs["axis_order"] = layout
        dataset.attrs["element_size_um"] = voxel_size
        if t_spacing is not None:
            dataset.attrs["t_spacing"] = t_spacing
            dataset.attrs["t_spacing_unit"] = "s"
    return path


def _record_reader(monkeypatch, module, attr, calls):
    original = getattr(module, attr)

    def spy(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(module, attr, spy)
    return calls


def _record_writer(monkeypatch, writer_cls):
    record = {
        "opens": [],
        "writes": [],
        "target_existed": [],
        "staging_existed": [],
    }
    original_open = writer_cls.open
    original_write = writer_cls.write_region

    def spy_open(self):
        result = original_open(self)
        record["opens"].append(self)
        record["staging_path"] = self.staging_path
        return result

    def spy_write(self, selection, block):
        block = np.asarray(block)
        record["writes"].append((selection, block))
        record["target_existed"].append(self.path.exists())
        record["staging_existed"].append(
            self.staging_path is not None and self.staging_path.exists()
        )
        return original_write(self, selection, block)

    monkeypatch.setattr(writer_cls, "open", spy_open)
    monkeypatch.setattr(writer_cls, "write_region", spy_write)
    return record


def _selection_lengths(selection, shape):
    lengths = []
    for entry, extent in zip(selection, shape):
        if isinstance(entry, slice):
            start, stop, step = entry.indices(extent)
            lengths.append(len(range(start, stop, step)))
        elif isinstance(entry, (int, np.integer)):
            lengths.append(1)
        else:
            raise AssertionError(f"unsupported index {entry!r}")
    return tuple(lengths)


def _assert_bounded_reads(calls, shape, chunks, *, expect_array_path=None):
    assert calls
    full_volume = math.prod(shape)
    bounded_chunks = tuple(min(extent, chunk) for extent, chunk in zip(shape, chunks))
    for call in calls:
        if len(call) == 3:
            _path, maybe_array_path, selection = call
        else:  # pragma: no cover - defensive
            raise AssertionError(f"unexpected reader spy call {call!r}")
        if expect_array_path is not None:
            assert maybe_array_path == expect_array_path
        lengths = _selection_lengths(selection, shape)
        volume = math.prod(lengths)
        assert 0 < volume < full_volume
        assert all(length <= bound for length, bound in zip(lengths, bounded_chunks))
        for entry, extent in zip(selection, shape):
            if isinstance(entry, slice):
                start, stop, step = entry.indices(extent)
                assert step in (None, 1)
                assert 0 <= start < stop <= extent


def _assert_staged_writer(record, *, export_dir, target, writer_cls, dtype):
    assert len(record["opens"]) == 1
    writer = record["opens"][0]
    assert isinstance(writer, writer_cls)
    assert writer.path == target
    staging_path = record["staging_path"]
    assert staging_path is not None
    assert len(record["writes"]) > 1
    assert record["target_existed"] == [False] * len(record["writes"])
    assert record["staging_existed"] == [True] * len(record["writes"])
    chunk_shape = writer.chunk_shape
    chunk_bytes = int(np.prod(chunk_shape)) * np.dtype(dtype).itemsize
    full_volume = math.prod(writer.shape)
    for selection, block in record["writes"]:
        expected_shape = _selection_lengths(selection, writer.shape)
        assert block.shape == expected_shape
        assert block.dtype == np.dtype(dtype)
        assert block.nbytes <= chunk_bytes
        assert math.prod(expected_shape) < full_volume
        for entry, chunk, extent in zip(selection, chunk_shape, writer.shape):
            assert entry.step in (None, 1)
            assert entry.start % chunk == 0
            assert entry.stop - entry.start <= chunk
            assert entry.stop <= extent
    assert writer.is_published
    assert staging_path.exists() is False
    assert target.exists()
    assert sorted(export_dir.iterdir()) == [target]


def _attrs_equal(left, right):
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


def _assert_h5_output(
    actual_path,
    expected_path,
    *,
    key,
    shape,
    dtype,
    layout,
    t_spacing=None,
):
    with (
        h5py.File(expected_path, "r") as expected_file,
        h5py.File(actual_path, "r") as actual_file,
    ):
        expected = expected_file[key]
        actual = actual_file[key]
        assert actual.shape == expected.shape == shape
        assert actual.dtype == expected.dtype == np.dtype(dtype)
        assert actual.chunks is not None
        np.testing.assert_array_equal(actual[...], expected[...])
        assert _attrs_equal(actual.attrs, expected.attrs)
        assert actual.attrs["axis_order"] == layout
        if "T" in layout:
            assert float(actual.attrs["t_spacing"]) == t_spacing
            assert actual.attrs["t_spacing_unit"] == "s"


def _assert_ome_zarr_output(
    actual_path,
    expected_path,
    *,
    key,
    shape,
    dtype,
    layout,
    t_spacing=None,
):
    assert list_ome_zarr_keys(actual_path) == list_ome_zarr_keys(expected_path) == [key]
    np.testing.assert_array_equal(
        load_ome_zarr(actual_path, key), load_ome_zarr(expected_path, key)
    )
    actual_values = load_ome_zarr(actual_path, key)
    assert actual_values.shape == shape
    assert actual_values.dtype == np.dtype(dtype)
    assert read_ome_zarr_voxel_size(actual_path, key) == read_ome_zarr_voxel_size(
        expected_path, key
    )
    assert read_ome_zarr_time_spacing(actual_path, key) == read_ome_zarr_time_spacing(
        expected_path, key
    )
    if "T" in layout:
        assert read_ome_zarr_time_spacing(actual_path, key) == (t_spacing, "s")
    root = zarr.open_group(store=str(actual_path), mode="r")
    group_metadata = OmeZarrGroup.from_group(root[key])
    assert group_metadata.version == "0.5"
    array = root[f"{key}/s0"]
    assert tuple(array.metadata.dimension_names) == tuple(layout.lower())
    assert array.shards is None
    # Single-resolution output: no pyramid levels were written.
    assert sorted(name for name in root[key].array_keys()) == ["s0"]


def _run_cell(
    tmp_path,
    monkeypatch,
    *,
    input_path,
    input_chunks,
    input_shape,
    input_layout,
    export_format,
    output_key,
    output_dtype,
    reader_kind,
    writer_cls,
    expected_array_path=None,
    t_spacing=None,
):
    read_calls = []
    if reader_kind == "h5":
        _record_reader(monkeypatch, h5_module, "read_h5_region", read_calls)
    else:
        _record_reader(monkeypatch, zarr_streaming, "read_zarr_region", read_calls)
    writer_record = _record_writer(monkeypatch, writer_cls)

    expected_dir = tmp_path / "expected"
    with streaming_mode(False):
        eager_image = import_image_task(
            input_path=input_path,
            key="raw",
            image_name="cell",
            semantic_type="raw",
            stack_layout=input_layout,
        )
        export_image_task(
            image=eager_image,
            export_directory=expected_dir,
            name_pattern="result",
            key=output_key,
            scale_to_origin=False,
            export_format=export_format,
            data_type=output_dtype,
        )

    export_dir = tmp_path / "streamed"
    with streaming_mode(True):
        streamed = import_image_task(
            input_path=input_path,
            key="raw",
            image_name="cell",
            semantic_type="raw",
            stack_layout=input_layout,
        )
        assert streamed.is_lazy
        export_image_task(
            image=streamed,
            export_directory=export_dir,
            name_pattern="result",
            key=output_key,
            scale_to_origin=False,
            export_format=export_format,
            data_type=output_dtype,
        )

    _assert_bounded_reads(
        read_calls,
        input_shape,
        input_chunks,
        expect_array_path=expected_array_path,
    )
    if export_format == "h5":
        target = export_dir / "result.h5"
        _assert_staged_writer(
            writer_record,
            export_dir=export_dir,
            target=target,
            writer_cls=writer_cls,
            dtype=output_dtype,
        )
        _assert_h5_output(
            target,
            expected_dir / "result.h5",
            key=output_key,
            shape=input_shape,
            dtype=output_dtype,
            layout=input_layout,
            t_spacing=t_spacing,
        )
    else:
        target = export_dir / "result.ome.zarr"
        _assert_staged_writer(
            writer_record,
            export_dir=export_dir,
            target=target,
            writer_cls=writer_cls,
            dtype=output_dtype,
        )
        _assert_ome_zarr_output(
            target,
            expected_dir / "result.ome.zarr",
            key=output_key,
            shape=input_shape,
            dtype=output_dtype,
            layout=input_layout,
            t_spacing=t_spacing,
        )


def test_chunked_hdf5_zyx_to_ome_zarr_05_zyx(tmp_path, monkeypatch):
    shape = (3, 8, 10)
    chunks = (2, 3, 4)
    data = _cell_data(shape, 31)
    input_path = _write_h5_input(
        tmp_path / "input.h5",
        data,
        chunks=chunks,
        layout="ZYX",
        voxel_size=(0.5, 0.25, 0.125),
    )
    _run_cell(
        tmp_path,
        monkeypatch,
        input_path=input_path,
        input_chunks=chunks,
        input_shape=shape,
        input_layout="ZYX",
        export_format="ome.zarr",
        output_key="raw",
        output_dtype="float32",
        reader_kind="h5",
        writer_cls=OmeZarrStreamingWriter,
    )


def test_ome_zarr_04_zyx_to_chunked_hdf5_zyx(tmp_path, monkeypatch):
    shape = (3, 7, 11)
    chunks = (2, 3, 5)
    data = _cell_data(shape, 32)
    input_path = write_ome_zarr_image(
        tmp_path / "input.ome.zarr",
        data,
        layout="zyx",
        version="0.4",
        pixel_size=[0.5, 0.25, 0.125],
        unit=["micrometer", "micrometer", "micrometer"],
        chunks=chunks,
        key="raw",
    )
    _run_cell(
        tmp_path,
        monkeypatch,
        input_path=input_path,
        input_chunks=chunks,
        input_shape=shape,
        input_layout="ZYX",
        export_format="h5",
        output_key="raw",
        output_dtype="float32",
        reader_kind="zarr",
        writer_cls=H5StreamingWriter,
        expected_array_path="raw/s0",
    )


def test_ome_zarr_04_tzyx_to_ome_zarr_05_tzyx(tmp_path, monkeypatch):
    shape = (3, 2, 5, 7)
    chunks = (1, 1, 2, 4)
    data = _cell_data(shape, 33)
    input_path = write_ome_zarr_image(
        tmp_path / "input.ome.zarr",
        data,
        layout="tzyx",
        version="0.4",
        pixel_size=[2.5, 0.5, 0.25, 0.125],
        unit=["second", "micrometer", "micrometer", "micrometer"],
        chunks=chunks,
        key="raw",
    )
    _run_cell(
        tmp_path,
        monkeypatch,
        input_path=input_path,
        input_chunks=chunks,
        input_shape=shape,
        input_layout="TZYX",
        export_format="ome.zarr",
        output_key="raw",
        output_dtype="float32",
        reader_kind="zarr",
        writer_cls=OmeZarrStreamingWriter,
        expected_array_path="raw/s0",
        t_spacing=2.5,
    )


def test_hdf5_tzyx_explicit_time_axis_to_hdf5_tzyx(tmp_path, monkeypatch):
    shape = (3, 2, 5, 7)
    chunks = (1, 1, 2, 4)
    data = _cell_data(shape, 34)
    input_path = _write_h5_input(
        tmp_path / "input.h5",
        data,
        chunks=chunks,
        layout="TZYX",
        voxel_size=(0.5, 0.25, 0.125),
        t_spacing=2.5,
    )
    _run_cell(
        tmp_path,
        monkeypatch,
        input_path=input_path,
        input_chunks=chunks,
        input_shape=shape,
        input_layout="TZYX",
        export_format="h5",
        output_key="raw",
        output_dtype="float32",
        reader_kind="h5",
        writer_cls=H5StreamingWriter,
        t_spacing=2.5,
    )
