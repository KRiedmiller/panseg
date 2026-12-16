"""Adapter-level tests for layout-qualified streaming TIFF read/write."""

import gc
import math
import os
import pickle

import numpy as np
import pytest
import tifffile
import zarr

import panseg.io.tiff_streaming as tiff_streaming
from panseg.core.streaming import StreamingUnsupportedError
from panseg.io.adapters import (
    DestinationMetadata,
    create_streaming_writer,
    get_streaming_reader_spec,
    get_streaming_writer_spec,
    iter_chunk_regions,
    open_streaming_reader,
    streaming_export_formats,
    streaming_reader_extensions,
)
from panseg.io.tiff import (
    TIFFStreamingReader,
    TIFFStreamingWriter,
    load_tiff,
    read_ome_time_spacing,
    read_tiff_voxel_size,
)
from panseg.io.tiff_streaming import TiffStreamingReader, TiffStreamingWriter
from panseg.io.voxelsize import VoxelSize


@pytest.fixture
def tiff_read_spy(monkeypatch):
    calls = []

    def memmap_spy(path, series_index, selection):
        calls.append(("memmap", path, series_index, selection))
        return original_memmap(path, series_index, selection)

    def zarr_spy(path, series_index, selection):
        calls.append(("zarr", path, series_index, selection))
        return original_zarr(path, series_index, selection)

    original_memmap = tiff_streaming.read_tiff_memmap_region
    original_zarr = tiff_streaming.read_tiff_zarr_region
    monkeypatch.setattr(tiff_streaming, "read_tiff_memmap_region", memmap_spy)
    monkeypatch.setattr(tiff_streaming, "read_tiff_zarr_region", zarr_spy)
    return calls


def _selection_length(selection, shape):
    lengths = []
    for entry, extent in zip(selection, shape):
        if isinstance(entry, slice):
            start, stop, step = entry.indices(extent)
            lengths.append(len(range(start, stop, step)))
        else:
            lengths.append(1)
    lengths.extend(shape[len(selection) :])
    return tuple(lengths)


def _selection_starts(selection, shape):
    starts = []
    for entry, extent in zip(selection, shape):
        if isinstance(entry, slice):
            start, _stop, _step = entry.indices(extent)
            starts.append(start)
        else:
            starts.append(int(entry) % extent)
    return tuple(starts)


def _is_full_region(selection, shape):
    return all(
        isinstance(entry, slice)
        and entry.start in (None, 0)
        and entry.stop in (None, extent)
        and entry.step in (None, 1)
        for entry, extent in zip(selection, shape)
    )


def _write_ome_tiff(
    path,
    data,
    *,
    axes="TZYX",
    tile=None,
    compression=None,
    rowsperstrip=None,
    resolution=None,
    bigtiff=None,
    **metadata,
):
    ome_metadata = {"axes": axes}
    ome_metadata.update(metadata)
    kwargs = {
        "ome": True,
        "photometric": "minisblack",
        "metadata": ome_metadata,
    }
    if tile is not None:
        kwargs["tile"] = tile
    if compression is not None:
        kwargs["compression"] = compression
    if rowsperstrip is not None:
        kwargs["rowsperstrip"] = rowsperstrip
    if resolution is not None:
        kwargs["resolution"] = resolution
    if bigtiff is not None:
        kwargs["bigtiff"] = bigtiff
    tifffile.imwrite(path, data, **kwargs)
    return path


def _write_raw_tiff(path, data, **kwargs):
    kwargs.setdefault("photometric", "minisblack")
    tifffile.imwrite(path, data, **kwargs)
    return path


def test_tiff_reader_and_writer_registration_and_aliases():
    assert ".tiff" in streaming_reader_extensions()
    assert ".tif" in streaming_reader_extensions()
    assert get_streaming_reader_spec("sample.tiff").name == "tiff"
    assert get_streaming_reader_spec("sample.tif").name == "tiff"
    assert get_streaming_writer_spec("tiff").factory is TiffStreamingWriter
    assert "tiff" in streaming_export_formats()
    assert TiffStreamingReader is tiff_streaming.TiffStreamingReader
    assert TIFFStreamingReader is TiffStreamingReader
    assert TIFFStreamingWriter is TiffStreamingWriter


def test_tiff_ome_tiled_metadata_and_lazy_reads_zero_until_compute(
    tmp_path, tiff_read_spy
):
    data = np.arange(2 * 2 * 20 * 20, dtype=np.uint16).reshape(2, 2, 20, 20)
    path = _write_ome_tiff(
        tmp_path / "tiled.ome.tiff",
        data,
        tile=(16, 16),
        compression="zlib",
        resolution=(1.0 / 0.25, 1.0 / 0.2),
        PhysicalSizeX=0.25,
        PhysicalSizeXUnit="um",
        PhysicalSizeY=0.2,
        PhysicalSizeYUnit="um",
        PhysicalSizeZ=0.5,
        PhysicalSizeZUnit="um",
        TimeIncrement=2.5,
        TimeIncrementUnit="s",
    )

    reader = open_streaming_reader(
        path, key="ignored", task_name="import_image_task", layout=None
    )
    assert reader.metadata.shape == data.shape
    assert reader.metadata.dtype == np.dtype("uint16")
    assert reader.metadata.axis_order == "TZYX"
    assert reader.metadata.voxel_size == VoxelSize(voxels_size=(0.5, 0.2, 0.25))
    assert reader.metadata.t_spacing == 2.5
    assert reader.metadata.t_unit == "s"
    assert reader.key == "ignored"
    assert reader.layout == "TZYX"
    assert reader.backend == "zarr"
    assert reader.storage_layout == "tiled"
    assert reader.is_tiled is True
    assert reader.is_plane_only is False
    assert reader.storage_chunk_shape == (1, 1, 16, 16)
    assert reader.read_chunk_shape == (1, 1, 16, 16)
    assert reader.working_set().decoded_input == 16 * 16 * 2
    assert tiff_read_spy == []

    lazy = reader.lazy_array()
    assert lazy.shape == data.shape
    assert lazy.dtype == np.dtype("uint16")
    assert tiff_read_spy == []
    np.testing.assert_array_equal(lazy.compute(), data)
    assert tiff_read_spy
    assert all(backend == "zarr" for backend, *_rest in tiff_read_spy)
    assert all(
        _selection_length(selection, data.shape) <= (1, 1, 16, 16)
        for _backend, _path, _series, selection in tiff_read_spy
    )

    result = reader.read_region((slice(0, 1), slice(0, 1), slice(4, 20), slice(4, 20)))
    np.testing.assert_array_equal(result, data[0:1, 0:1, 4:20, 4:20])


def test_tiff_raw_contiguous_uses_memmap_bounded_and_safe_delayed_reads(
    tmp_path, tiff_read_spy
):
    data = np.linspace(1.0, 95.0, 5 * 6 * 8, dtype=np.float32).reshape(5, 6, 8)
    path = _write_raw_tiff(
        tmp_path / "raw.tiff", data, metadata={"axes": "ZYX"}, resolution=(2, 3)
    )
    reader = open_streaming_reader(path, task_name="import_image_task", layout="ZYX")
    assert reader.backend == "memmap"
    assert reader.uses_memmap is True
    assert reader.storage_layout == "contiguous"
    assert reader.storage_chunk_shape is None
    assert reader.metadata.shape == data.shape
    assert reader.metadata.axis_order is None  # non-OME has no recorded layout
    assert reader.layout == "ZYX"
    assert reader.working_set().unit_name == "TIFF contiguous read block"
    assert tiff_read_spy == []

    lazy = reader.lazy_array()
    assert tiff_read_spy == []
    task_values = list(lazy.__dask_graph__().to_dict().values())
    read_tasks = [
        task
        for task in task_values
        if getattr(task, "func", None) is tiff_streaming.read_tiff_block
    ]
    assert read_tasks
    for task in read_tasks:
        assert str(path) in task.args
        assert not any(
            isinstance(value, (tifffile.TiffFile, np.memmap, zarr.Array))
            for value in task.args
        )
        assert isinstance(task.args[-1], tuple)

    np.testing.assert_array_equal(lazy.compute(), data)
    assert tiff_read_spy
    assert {backend for backend, *_rest in tiff_read_spy} == {"memmap"}
    assert all(
        not _is_full_region(selection, data.shape)
        for _backend, _path, _series, selection in tiff_read_spy
    )

    tiff_read_spy.clear()
    reader.close()
    del reader
    gc.collect()
    restored = pickle.loads(pickle.dumps(lazy))
    selection = (slice(1, 3), slice(2, 5), slice(1, 7))
    np.testing.assert_array_equal(restored[selection].compute(), data[selection])
    assert tiff_read_spy
    assert all(path == str(path) for _backend, path, _s, _sel in tiff_read_spy)


def test_tiff_tiled_compressed_edge_tiles_and_boundaries_preserve_values(
    tmp_path, tiff_read_spy
):
    data = np.arange(2 * 20 * 23, dtype=np.uint16).reshape(2, 20, 23)
    path = _write_raw_tiff(
        tmp_path / "tiled.tiff", data, tile=(16, 16), compression="zlib"
    )
    reader = open_streaming_reader(path, task_name="import_image_task", layout="TYX")
    assert reader.backend == "zarr"
    assert reader.storage_layout == "tiled"
    assert reader.storage_chunk_shape == (1, 16, 16)
    assert reader.working_set().decoded_input == 16 * 16 * 2

    np.testing.assert_array_equal(reader.lazy_array().compute(), data)
    assert tiff_read_spy
    for _backend, _path, _series, selection in tiff_read_spy:
        assert all(
            start % 16 == 0
            for start, chunk in zip(
                _selection_starts(selection, data.shape), (1, 16, 16)
            )
            if chunk > 1
        )
        assert _selection_length(selection, data.shape)[0] <= 1
        assert _selection_length(selection, data.shape)[1] <= 16
        assert _selection_length(selection, data.shape)[2] <= 16

    # A direct request crossing tile boundaries stays within amplification
    # limits and reads the exact requested values.
    tiff_read_spy.clear()
    region = (slice(0, 1), slice(4, 20), slice(4, 20))
    np.testing.assert_array_equal(reader.read_region(region), data[region])
    assert len(tiff_read_spy) == 1


def test_tiff_tiled_only_edge_tile_small_remainder_reads(tmp_path, tiff_read_spy):
    data = np.arange(17 * 17, dtype=np.uint16).reshape(17, 17)
    path = _write_raw_tiff(
        tmp_path / "edge17.tiff", data, tile=(16, 16), compression="zlib"
    )
    reader = open_streaming_reader(path, task_name="import_image_task", layout="YX")
    assert reader.backend == "zarr"
    assert reader.storage_layout == "tiled"
    lazy = reader.lazy_array()
    assert tiff_read_spy == []
    np.testing.assert_array_equal(lazy.compute(), data)
    edge_region = (slice(16, 17), slice(16, 17))
    np.testing.assert_array_equal(reader.read_region(edge_region), data[edge_region])


def test_tiff_bounded_strip_compressed_reads_and_boundaries(tmp_path, tiff_read_spy):
    data = np.arange(3 * 10 * 20, dtype=np.uint16).reshape(3, 10, 20)
    path = _write_ome_tiff(
        tmp_path / "strip.ome.tiff",
        data,
        axes="ZYX",
        compression="zlib",
        rowsperstrip=4,
    )
    reader = open_streaming_reader(path, task_name="import_image_task")
    assert reader.backend == "zarr"
    assert reader.storage_layout == "stripped"
    assert reader.is_plane_only is False
    assert reader.storage_chunk_shape == (1, 4, 20)
    assert reader.working_set().decoded_input == 4 * 20 * 2

    np.testing.assert_array_equal(reader.lazy_array().compute(), data)
    assert tiff_read_spy
    for _backend, _path, _series, selection in tiff_read_spy:
        lengths = _selection_length(selection, data.shape)
        assert lengths[0] <= 1
        assert lengths[1] <= 4
        assert lengths[2] <= 20

    tiff_read_spy.clear()
    region = (slice(0, 1), slice(2, 9), slice(0, 20))
    np.testing.assert_array_equal(reader.read_region(region), data[region])
    assert len(tiff_read_spy) == 1


def test_tiff_compressed_whole_plane_strip_plane_vs_subplane_amplification(
    tmp_path, tiff_read_spy
):
    data = np.arange(2 * 8 * 10, dtype=np.uint16).reshape(2, 8, 10)
    path = _write_raw_tiff(tmp_path / "planestrip.tiff", data, compression="zlib")
    reader = open_streaming_reader(path, task_name="import_image_task", layout="QYX")
    assert reader.backend == "zarr"
    assert reader.storage_layout == "stripped"
    assert reader.is_plane_only is True
    assert reader.storage_chunk_shape == (1, 8, 10)
    assert reader.working_set().decoded_input == 8 * 10 * 2
    assert tiff_read_spy == []

    # Sub-plane direct reads and split spatial chunks are refused before reads.
    for selection in (
        (slice(0, 1), slice(0, 4), slice(None)),
        (slice(0, 1), slice(None), slice(0, 5)),
        (slice(0, 1), slice(None), slice(None, None, 2)),
        (0, 3, slice(None)),
    ):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            reader.read_region(selection)
        assert "whole plane" in exc_info.value.reason
        assert "sub-plane" in exc_info.value.reason
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        reader.lazy_array(chunks=(1, 4, 10))
    assert (
        "sub-plane" in exc_info.value.reason or "whole-plane" in exc_info.value.reason
    )
    assert tiff_read_spy == []

    # Whole-plane / timepoint reads qualify.
    np.testing.assert_array_equal(
        reader.read_region((slice(0, 1), slice(None), slice(None))), data[0:1]
    )
    np.testing.assert_array_equal(
        reader.read_region((0, slice(None), slice(None))), data[0]
    )
    assert tiff_read_spy
    tiff_read_spy.clear()
    np.testing.assert_array_equal(reader.lazy_array().compute(), data)
    assert tiff_read_spy
    assert all(
        _selection_length(selection, data.shape) == (1, 8, 10)
        for _backend, _path, _series, selection in tiff_read_spy
    )

    # Dask slicing of an already-admitted lazy array decodes whole planes and
    # slices the decoded block; it never asks the strip reader for a sub-plane
    # storage read.
    tiff_read_spy.clear()
    sliced = reader.lazy_array()[0, 2:5, 3:7].compute()
    np.testing.assert_array_equal(sliced, data[0, 2:5, 3:7])
    assert tiff_read_spy
    assert all(
        _selection_length(selection, data.shape) == (1, 8, 10)
        for _backend, _path, _series, selection in tiff_read_spy
    )


@pytest.mark.parametrize(
    "kind,shape,kwargs,unit_name,decode_bytes",
    [
        (
            "tiled",
            (20, 20),
            {"tile": (16, 16), "compression": "zlib"},
            "decoded TIFF tile",
            16 * 16 * 2,
        ),
        (
            "strip",
            (10, 20),
            {"rowsperstrip": 4, "compression": "zlib"},
            "decoded TIFF strip",
            4 * 20 * 2,
        ),
    ],
)
def test_tiff_oversized_decode_refused_before_reads_or_open(
    tmp_path, tiff_read_spy, low_budget, kind, shape, kwargs, unit_name, decode_bytes
):
    data = np.zeros(shape, dtype=np.uint16)
    path = _write_raw_tiff(tmp_path / f"{kind}.tiff", data, **kwargs)
    low_budget(decode_bytes - 1)
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        open_streaming_reader(path, task_name="import_image_task", layout="YX")
    assert exc_info.value.task_name == "import_image_task"
    assert unit_name in exc_info.value.reason
    assert "budget" in exc_info.value.reason
    assert tiff_read_spy == []


def test_tiff_whole_plane_compressed_strip_over_budget_refused_before_reads(
    tmp_path, tiff_read_spy, low_budget
):
    path = _write_raw_tiff(
        tmp_path / "planestrip.tiff",
        np.zeros((2, 8, 10), dtype=np.uint16),
        compression="zlib",
    )
    low_budget(8 * 10 * 2 - 1)
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        open_streaming_reader(path, task_name="import_image_task", layout="QYX")
    assert "decoded TIFF strip" in exc_info.value.reason
    assert "budget" in exc_info.value.reason
    assert tiff_read_spy == []


def test_tiff_chunk_override_validation_and_budget(tmp_path, tiff_read_spy, low_budget):
    data = np.zeros((32, 32), dtype=np.uint16)
    tiled = _write_raw_tiff(
        tmp_path / "tiled.tiff", data, tile=(16, 16), compression="zlib"
    )
    reader = open_streaming_reader(tiled, task_name="import_image_task", layout="YX")
    assert reader.lazy_array(chunks=(16, 16)).shape == data.shape
    assert tiff_read_spy == []
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        reader.lazy_array(chunks=(32, 32))
    assert "spans multiple storage tiles" in exc_info.value.reason
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        reader.lazy_array(chunks=(1, 1))
    assert "amplification" in exc_info.value.reason
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        reader.lazy_array(chunks=(16, "bad"))
    assert "invalid TIFF read chunks" in exc_info.value.reason
    low_budget(16 * 16 * 2 - 1)
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        reader.lazy_array(chunks=(16, 16))
    assert "budget" in exc_info.value.reason
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        reader.read_region((slice(0, 16), slice(0, 16)))
    assert "budget" in exc_info.value.reason
    assert tiff_read_spy == []

    # Raw contiguous overrides keep arbitrary bounded slices but still respect
    # the host budget.
    raw = _write_raw_tiff(tmp_path / "raw.tiff", np.zeros((16, 16), dtype=np.uint16))
    low_budget(16 * 16 * 2)
    reader = open_streaming_reader(raw, task_name="import_image_task", layout="YX")
    assert tiff_read_spy == []
    low_budget(16 * 16 * 2 - 1)
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        reader.lazy_array(chunks=(16, 16))
    assert "budget" in exc_info.value.reason
    assert tiff_read_spy == []


def test_tiff_refuses_unsupported_filters_layouts_and_linked_ome_before_reads(
    tmp_path, tiff_read_spy, ome_timeseries_multifile
):
    linked = ome_timeseries_multifile[0]
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        open_streaming_reader(linked, task_name="import_image_task")
    assert "Multi-file OME-TIFF" in exc_info.value.reason

    lzma_path = _write_raw_tiff(
        tmp_path / "lzma.tiff",
        np.zeros((8, 10), dtype=np.uint16),
        compression="lzma",
    )
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        open_streaming_reader(lzma_path, task_name="import_image_task", layout="YX")
    assert "compression/filter" in exc_info.value.reason

    rgb_path = tmp_path / "rgb.tiff"
    tifffile.imwrite(
        rgb_path,
        np.zeros((8, 10, 3), dtype=np.uint8),
        photometric="rgb",
    )
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        open_streaming_reader(rgb_path, task_name="import_image_task", layout="YX")
    assert "grayscale" in exc_info.value.reason or "samples" in exc_info.value.reason

    predictor_path = _write_raw_tiff(
        tmp_path / "predictor.tiff",
        np.zeros((8, 10), dtype=np.float32),
        compression="zlib",
        predictor=True,
    )
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        open_streaming_reader(
            predictor_path, task_name="import_image_task", layout="YX"
        )
    assert "predictor" in exc_info.value.reason

    missing = tmp_path / "missing.tiff"
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        open_streaming_reader(missing, task_name="import_image_task", layout="YX")
    assert "not found" in exc_info.value.reason

    not_tiff = _write_raw_tiff(
        tmp_path / "image.tif.txt", np.zeros((4, 4), dtype=np.uint8)
    )
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        TiffStreamingReader(not_tiff, task_name="import_image_task", layout="YX")
    assert "not a TIFF" in exc_info.value.reason

    corrupt = tmp_path / "corrupt.tiff"
    corrupt.write_bytes(b"not a tiff")
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        open_streaming_reader(corrupt, task_name="import_image_task", layout="YX")
    assert (
        "cannot read TIFF metadata" in exc_info.value.reason
        or "TIFF" in exc_info.value.reason
    )
    assert tiff_read_spy == []


def test_tiff_selects_first_eligible_series_metadata_only(tmp_path, tiff_read_spy):
    gray = np.arange(8 * 10, dtype=np.uint16).reshape(8, 10)
    rgb = np.zeros((8, 10, 3), dtype=np.uint8)
    path = tmp_path / "multi-series.tiff"
    with tifffile.TiffWriter(path) as writer:
        writer.write(rgb, photometric="rgb")
        writer.write(gray, photometric="minisblack", metadata={"axes": "YX"})

    reader = open_streaming_reader(path, task_name="import_image_task", layout="YX")
    assert reader.series_index == 1
    assert reader.metadata.shape == gray.shape
    assert reader.metadata.dtype == np.dtype("uint16")
    assert tiff_read_spy == []
    np.testing.assert_array_equal(reader.lazy_array().compute(), gray)

    all_bad = _write_raw_tiff(
        tmp_path / "allbad.tiff",
        np.zeros((8, 10), dtype=np.uint16),
        compression="lzma",
    )
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        open_streaming_reader(all_bad, task_name="import_image_task", layout="YX")
    assert "no eligible streaming TIFF series" in exc_info.value.reason
    assert "compression" in exc_info.value.reason
    assert tiff_read_spy


def test_tiff_zarr_view_delayed_reads_have_no_live_handles(tmp_path, tiff_read_spy):
    data = np.arange(2 * 20 * 20, dtype=np.uint16).reshape(2, 20, 20)
    path = _write_raw_tiff(
        tmp_path / "tiled-delayed.tiff", data, tile=(16, 16), compression="zlib"
    )
    reader = open_streaming_reader(path, task_name="import_image_task", layout="TYX")
    lazy = reader.lazy_array()
    task_values = list(lazy.__dask_graph__().to_dict().values())
    read_tasks = [
        task
        for task in task_values
        if getattr(task, "func", None) is tiff_streaming.read_tiff_block
    ]
    assert read_tasks
    for task in read_tasks:
        assert str(path) in task.args
        assert not any(
            isinstance(value, (tifffile.TiffFile, np.memmap, zarr.Array))
            for value in task.args
        )
    reader.close()
    del reader
    gc.collect()
    restored = pickle.loads(pickle.dumps(lazy))
    selection = (slice(0, 1), slice(4, 8), slice(4, 8))
    np.testing.assert_array_equal(restored[selection].compute(), data[selection])


def test_tiff_bigtiff_input_contiguous_and_tiled_streaming(tmp_path, tiff_read_spy):
    raw_data = np.arange(2 * 5 * 6, dtype=np.uint16).reshape(2, 5, 6)
    raw_path = _write_raw_tiff(tmp_path / "big-raw.tiff", raw_data, bigtiff=True)
    with tifffile.TiffFile(raw_path) as tiff:
        assert tiff.is_bigtiff is True
    raw_reader = open_streaming_reader(
        raw_path, task_name="import_image_task", layout="ZYX"
    )
    assert raw_reader.backend == "memmap"
    assert raw_reader.metadata.shape == raw_data.shape
    np.testing.assert_array_equal(raw_reader.lazy_array().compute(), raw_data)
    assert tiff_read_spy

    tiled_data = np.arange(2 * 20 * 23, dtype=np.uint16).reshape(2, 20, 23)
    tiled_path = _write_ome_tiff(
        tmp_path / "big-tiled.ome.tiff",
        tiled_data,
        axes="TYX",
        tile=(16, 16),
        compression="zlib",
        bigtiff=True,
    )
    with tifffile.TiffFile(tiled_path) as tiff:
        assert tiff.is_bigtiff is True
    tiled_reader = open_streaming_reader(tiled_path, task_name="import_image_task")
    assert tiled_reader.backend == "zarr"
    assert tiled_reader.storage_layout == "tiled"
    assert tiled_reader.metadata.shape == tiled_data.shape
    assert tiled_reader.metadata.axis_order == "TYX"
    np.testing.assert_array_equal(tiled_reader.lazy_array().compute(), tiled_data)


@pytest.mark.parametrize(
    "compression,expected_backend,plane_only",
    [(None, "memmap", False), ("zlib", "zarr", True)],
)
def test_tiff_imagej_input_streams_contiguous_and_compressed(
    tmp_path, tiff_read_spy, compression, expected_backend, plane_only
):
    data = np.arange(3 * 5 * 6, dtype=np.uint16).reshape(3, 5, 6)
    path = tmp_path / f"imagej-{compression or 'raw'}.tif"
    kwargs = {
        "imagej": True,
        "photometric": "minisblack",
        "metadata": {"axes": "ZYX", "spacing": 0.5, "unit": "um"},
        "resolution": (2.0, 2.0),
    }
    if compression is not None:
        kwargs["compression"] = compression
    tifffile.imwrite(path, data, **kwargs)
    reader = open_streaming_reader(path, task_name="import_image_task", layout="ZYX")
    assert reader.backend == expected_backend
    assert reader.is_plane_only is plane_only
    assert reader.metadata.shape == data.shape
    assert reader.metadata.voxel_size == VoxelSize(voxels_size=(0.5, 0.5, 0.5))
    assert tiff_read_spy == []
    np.testing.assert_array_equal(reader.lazy_array().compute(), data)
    assert tiff_read_spy


@pytest.mark.parametrize("compression", [None, "lzw", "packbits"])
def test_tiff_tiled_supported_compressions_stream(tmp_path, tiff_read_spy, compression):
    data = np.arange(2 * 20 * 23, dtype=np.uint16).reshape(2, 20, 23)
    path = tmp_path / f"tiled-{compression or 'uncompressed'}.tiff"
    kwargs = {"tile": (16, 16)}
    if compression is not None:
        kwargs["compression"] = compression
    _write_raw_tiff(path, data, **kwargs)
    reader = open_streaming_reader(path, task_name="import_image_task", layout="TYX")
    assert reader.backend == "zarr"
    assert reader.storage_layout == "tiled"
    assert reader.is_tiled is True
    assert reader.metadata.shape == data.shape
    assert tiff_read_spy == []
    np.testing.assert_array_equal(reader.lazy_array().compute(), data)
    assert tiff_read_spy
    region = (slice(0, 1), slice(4, 20), slice(4, 20))
    np.testing.assert_array_equal(reader.read_region(region), data[region])


@pytest.mark.parametrize("kind", ["raw", "raw-4d", "ome"])
def test_tiff_singleton_axes_squeeze_matches_eager_load(tmp_path, tiff_read_spy, kind):
    if kind == "raw":
        data = np.arange(8 * 10, dtype=np.uint16).reshape(1, 8, 10)
        path = _write_raw_tiff(tmp_path / "raw-singleton.tiff", data)
        layout = "YX"
    elif kind == "raw-4d":
        data = np.arange(8 * 10, dtype=np.uint16).reshape(1, 1, 8, 10)
        path = _write_raw_tiff(tmp_path / "raw-singleton-4d.tiff", data)
        layout = "YX"
    else:
        data = np.arange(8 * 10, dtype=np.uint16).reshape(1, 8, 10)
        path = _write_ome_tiff(tmp_path / "ome-singleton.ome.tiff", data, axes="TYX")
        layout = None
    eager = load_tiff(path)
    reader = open_streaming_reader(path, task_name="import_image_task", layout=layout)
    assert reader.metadata.shape == eager.shape == (8, 10)
    lazy = reader.lazy_array()
    assert lazy.shape == eager.shape
    assert tiff_read_spy == []
    np.testing.assert_array_equal(lazy.compute(), eager)
    region = (slice(1, 4), slice(2, 6))
    np.testing.assert_array_equal(reader.read_region(region), eager[region])


def test_tiff_ome_zcyx_input_streams(tmp_path, tiff_read_spy):
    data = np.arange(2 * 3 * 20 * 20, dtype=np.uint16).reshape(2, 3, 20, 20)
    path = _write_ome_tiff(
        tmp_path / "zcyx.ome.tiff",
        data,
        axes="ZCYX",
        tile=(16, 16),
        compression="zlib",
    )
    reader = open_streaming_reader(path, task_name="import_image_task", layout=None)
    assert reader.metadata.axis_order == "ZCYX"
    assert reader.layout == "ZCYX"
    assert reader.metadata.shape == data.shape
    assert tiff_read_spy == []
    np.testing.assert_array_equal(reader.lazy_array().compute(), data)


def test_tiff_big_endian_raw_memmap_computes_native_dtype(tmp_path, tiff_read_spy):
    data = np.arange(2 * 5 * 6, dtype=np.uint16).reshape(2, 5, 6)
    path = tmp_path / "bigendian-raw.tiff"
    tifffile.imwrite(path, data, byteorder=">", photometric="minisblack")
    reader = open_streaming_reader(path, task_name="import_image_task", layout="ZYX")
    assert reader.backend == "memmap"
    assert reader.metadata.dtype == np.dtype("uint16")
    lazy = reader.lazy_array()
    assert lazy.dtype == reader.metadata.dtype
    computed = lazy.compute()
    assert computed.dtype == reader.metadata.dtype
    assert computed.dtype.isnative
    np.testing.assert_array_equal(computed, data)
    assert tiff_read_spy
    assert {backend for backend, *_rest in tiff_read_spy} == {"memmap"}
    direct = tiff_streaming.read_tiff_memmap_region(
        str(path),
        reader.series_index,
        (slice(0, 1), slice(None), slice(None)),
    )
    assert direct.dtype == reader.metadata.dtype
    assert direct.dtype.isnative
    np.testing.assert_array_equal(direct, data[0:1])


@pytest.mark.parametrize("compression", ["zlib", "lzw"])
def test_tiff_big_endian_tiled_compressed_dtype_parity(
    tmp_path, tiff_read_spy, compression
):
    data = np.arange(2 * 20 * 23, dtype=np.uint16).reshape(2, 20, 23)
    path = tmp_path / f"bigendian-tiled-{compression}.tiff"
    tifffile.imwrite(
        path,
        data,
        byteorder=">",
        photometric="minisblack",
        tile=(16, 16),
        compression=compression,
    )
    reader = open_streaming_reader(path, task_name="import_image_task", layout="TYX")
    assert reader.backend == "zarr"
    assert reader.storage_layout == "tiled"
    assert reader.metadata.dtype == np.dtype("uint16")
    lazy = reader.lazy_array()
    assert lazy.dtype == reader.metadata.dtype
    computed = lazy.compute()
    assert computed.dtype == reader.metadata.dtype
    assert computed.dtype.isnative
    np.testing.assert_array_equal(computed, data)


# --- Writer tests ---


def _writer_kwargs(path, **overrides):
    kwargs = {
        "path": path,
        "key": None,
        "shape": (2, 20, 20),
        "dtype": "uint16",
        "voxel_size": VoxelSize(voxels_size=(0.5, 0.25, 0.125)),
        "axis_order": "TYX",
        "t_spacing": 2.5,
        "t_spacing_unit": "s",
        "semantic_type": "raw",
        "image_type": "image",
        "label_name": None,
        "format_extras": {},
    }
    kwargs.update(overrides)
    return kwargs


def test_tiff_writer_factory_and_destination_metadata(tmp_path):
    path = tmp_path / "out.ome.tiff"
    writer = create_streaming_writer(
        "tiff",
        task_name="export_image_task",
        **_writer_kwargs(
            path,
            semantic_type="segmentation",
            image_type="labels",
            label_name="segmentation",
            format_extras={"label_name": "segmentation"},
        ),
    )
    assert isinstance(writer, TiffStreamingWriter)
    assert writer.destination == DestinationMetadata(
        path=path,
        key=None,
        shape=(2, 20, 20),
        dtype=np.dtype("uint16"),
        voxel_size=VoxelSize(voxels_size=(0.5, 0.25, 0.125)),
        axis_order="TYX",
        t_spacing=2.5,
        t_spacing_unit="s",
        semantic_type="segmentation",
        image_type="labels",
        label_name="segmentation",
        format_extras={"label_name": "segmentation"},
    )
    assert writer.semantic_type == "segmentation"
    assert writer.image_type == "labels"
    assert writer.tile_shape == (16, 16)
    assert writer.chunk_shape == (1, 16, 16)
    assert writer.use_bigtiff is False
    assert not path.exists()


@pytest.mark.parametrize(
    "overrides,reason_fragment",
    [
        ({"axis_order": None}, "Axis order is required"),
        ({"axis_order": "XYZ"}, "not a supported OME-TIFF layout"),
        ({"axis_order": "YX"}, "does not match dataset shape"),
        ({"shape": (0, 20)}, "positive extents"),
        ({"voxel_size": None, "t_spacing": -1.0}, "positive"),
        ({"tile_shape": (8, 8)}, "multiples of 16"),
        ({"tile_shape": (16, 16, 16)}, "multiples of 16"),
    ],
)
def test_tiff_writer_refuses_invalid_metadata_before_filesystem_changes(
    tmp_path, overrides, reason_fragment
):
    destination = tmp_path / "out.ome.tiff"
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        TiffStreamingWriter(
            task_name="export_image_task", **_writer_kwargs(destination, **overrides)
        )
    assert exc_info.value.task_name == "export_image_task"
    assert reason_fragment.lower() in exc_info.value.reason.lower()
    assert not destination.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "layout,shape,dtype,t_spacing",
    [
        ("YX", (20, 23), "uint16", None),
        ("CYX", (2, 20, 20), "uint8", None),
        ("ZYX", (3, 20, 20), "uint16", None),
        ("CZYX", (2, 3, 20, 20), "uint16", None),
        ("ZCYX", (2, 3, 20, 20), "uint16", None),
        ("TYX", (2, 20, 20), "uint16", 2.5),
        ("TCYX", (2, 2, 20, 20), "float32", 1.25),
        ("TZYX", (2, 3, 20, 20), "uint16", None),
        ("TCZYX", (2, 2, 3, 20, 20), "uint8", 4.0),
    ],
)
def test_tiff_writer_roundtrip_tiled_ome_metadata_axes_calibration_values(
    tmp_path, layout, shape, dtype, t_spacing
):
    path = tmp_path / f"{layout}.ome.tiff"
    data = (np.arange(np.prod(shape)) % 101).astype(dtype).reshape(shape)
    voxel_size = VoxelSize(voxels_size=(0.5, 0.25, 0.125), unit="um")
    writer = TiffStreamingWriter(
        **_writer_kwargs(
            path,
            shape=shape,
            dtype=dtype,
            axis_order=layout,
            t_spacing=t_spacing,
            voxel_size=voxel_size,
        )
    )
    with writer:
        for selection in iter_chunk_regions(writer.shape, writer.chunk_shape):
            writer.write_region(selection, data[selection])

    assert path.exists()
    assert writer.is_published is True
    assert writer.staging_path is None
    assert list(tmp_path.iterdir()) == [path]
    with tifffile.TiffFile(path) as tiff:
        series = tiff.series[0]
        assert series.axes == layout
        assert series.shape == shape
        assert series.dtype == np.dtype(dtype)
        assert series.keyframe.is_tiled is True
        assert tiff.imagej_metadata is None
        assert tiff.ome_metadata is not None
        assert tiff.is_bigtiff is False
        np.testing.assert_array_equal(tiff.asarray(), data)
    assert read_tiff_voxel_size(path) == voxel_size
    expected_spacing = t_spacing if "T" in layout else None
    assert read_ome_time_spacing(path) == (expected_spacing, "s")


def test_tiff_writer_bigtiff_threshold_test_seam(tmp_path, monkeypatch):
    path = tmp_path / "big.ome.tiff"
    monkeypatch.setattr(tiff_streaming, "BIGTIFF_THRESHOLD_BYTES", 100)
    writer = TiffStreamingWriter(
        **_writer_kwargs(path, shape=(20, 20), axis_order="YX", t_spacing=None)
    )
    assert writer.use_bigtiff is True
    data = np.arange(20 * 20, dtype=np.uint16).reshape(20, 20)
    with writer:
        for selection in iter_chunk_regions(writer.shape, writer.chunk_shape):
            writer.write_region(selection, data[selection])
    with tifffile.TiffFile(path) as tiff:
        assert tiff.is_bigtiff is True
        assert tiff.series[0].keyframe.is_tiled is True
        np.testing.assert_array_equal(tiff.asarray(), data)


def test_tiff_writer_bigtiff_threshold_counts_padding_and_metadata(
    tmp_path, monkeypatch
):
    shape = (17, 17)
    tile = (16, 16)
    tile_bytes = 16 * 16 * np.dtype("uint16").itemsize
    metadata_bytes = tiff_streaming._estimate_tiff_file_bytes(1, 4, 0)
    unpadded_estimate = metadata_bytes + math.prod(shape) * 2
    padded_estimate = tiff_streaming._estimate_tiff_file_bytes(1, 4, tile_bytes)
    assert unpadded_estimate < padded_estimate
    monkeypatch.setattr(
        tiff_streaming,
        "BIGTIFF_THRESHOLD_BYTES",
        (unpadded_estimate + padded_estimate) // 2,
    )
    padded_destination = tmp_path / "padded.ome.tiff"
    writer = TiffStreamingWriter(
        **_writer_kwargs(
            padded_destination,
            shape=shape,
            axis_order="YX",
            tile_shape=tile,
            t_spacing=None,
        )
    )
    # Unpadded data alone would fit below the threshold; padded tiles plus the
    # metadata reserve do not.
    assert writer.use_bigtiff is True

    monkeypatch.setattr(tiff_streaming, "BIGTIFF_THRESHOLD_BYTES", padded_estimate)
    fit_writer = TiffStreamingWriter(
        **_writer_kwargs(
            tmp_path / "fit.ome.tiff",
            shape=shape,
            axis_order="YX",
            tile_shape=tile,
            t_spacing=None,
        )
    )
    assert fit_writer.use_bigtiff is False


def test_tiff_writer_default_threshold_avoids_classic_for_padded_large_shape(
    tmp_path,
):
    shape = (46200, 46200)
    unpadded_bytes = math.prod(shape) * np.dtype("uint16").itemsize
    assert unpadded_bytes < tiff_streaming.BIGTIFF_THRESHOLD_BYTES
    destination = tmp_path / "huge.ome.tiff"
    writer = TiffStreamingWriter(
        **_writer_kwargs(
            destination,
            shape=shape,
            axis_order="YX",
            tile_shape=(256, 256),
            t_spacing=None,
        )
    )
    assert writer.estimated_file_bytes > tiff_streaming.BIGTIFF_THRESHOLD_BYTES
    assert writer.use_bigtiff is True
    assert not destination.exists()


def test_tiff_writer_handles_non_divisible_tile_edges(tmp_path):
    shape = (2, 37, 23)
    data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    path = tmp_path / "edges.ome.tiff"
    writer = TiffStreamingWriter(
        **_writer_kwargs(
            path,
            shape=shape,
            axis_order="TYX",
            tile_shape=(16, 16),
            t_spacing=None,
        )
    )
    assert writer.tile_shape == (16, 16)
    assert writer.chunk_shape == (1, 16, 16)
    assert writer._total_tiles == 2 * 3 * 2
    selections = []
    with writer:
        for selection in iter_chunk_regions(writer.shape, writer.chunk_shape):
            selections.append(selection)
            writer.write_region(selection, data[selection])
    assert len(selections) > 1
    with tifffile.TiffFile(path) as tiff:
        assert tiff.series[0].shape == shape
        np.testing.assert_array_equal(tiff.asarray(), data)


def test_tiff_writer_aligned_ordered_write_validation_and_incomplete_commit(
    tmp_path,
):
    path = tmp_path / "ordered.ome.tiff"
    writer = TiffStreamingWriter(
        **_writer_kwargs(path, shape=(20, 20), axis_order="YX")
    )
    writer.open()
    staging = writer.staging_path
    assert staging is not None and staging.exists()
    assert not path.exists()
    with pytest.raises(RuntimeError, match="not open"):
        TiffStreamingWriter(
            **_writer_kwargs(
                tmp_path / "other.ome.tiff", shape=(20, 20), axis_order="YX"
            )
        ).write_region((slice(0, 16), slice(0, 16)), np.zeros((16, 16), dtype="uint16"))
    with pytest.raises(ValueError, match="ordered tile order"):
        writer.write_region(
            (slice(16, 20), slice(0, 16)), np.zeros((4, 16), dtype="uint16")
        )
    with pytest.raises(ValueError, match="does not match region"):
        writer.write_region(
            (slice(0, 16), slice(0, 16)), np.zeros((16, 8), dtype="uint16")
        )
    with pytest.raises(ValueError, match="dtype"):
        writer.write_region(
            (slice(0, 16), slice(0, 16)), np.zeros((16, 16), dtype="uint8")
        )
    writer.write_region(
        (slice(0, 16), slice(0, 16)), np.zeros((16, 16), dtype="uint16")
    )
    with pytest.raises(RuntimeError, match="incomplete"):
        writer.commit()
    assert not path.exists()
    assert not staging.exists()
    with pytest.raises(RuntimeError, match="not open|has not been opened"):
        writer.commit()


def test_tiff_writer_fresh_destination_race_and_staging_cleanup(tmp_path):
    existing = tmp_path / "existing.ome.tiff"
    existing.write_bytes(b"existing-tiff-bytes")
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        TiffStreamingWriter(
            task_name="export_image_task",
            **_writer_kwargs(existing, shape=(20, 20), axis_order="YX"),
        )
    assert "fresh destination" in exc_info.value.reason
    assert existing.read_bytes() == b"existing-tiff-bytes"
    assert list(tmp_path.iterdir()) == [existing]

    symlink = tmp_path / "link.ome.tiff"
    symlink.symlink_to(existing)
    with pytest.raises(StreamingUnsupportedError, match="fresh destination"):
        TiffStreamingWriter(**_writer_kwargs(symlink, shape=(20, 20), axis_order="YX"))
    symlink.unlink()

    destination = tmp_path / "race.ome.tiff"
    writer = TiffStreamingWriter(
        **_writer_kwargs(destination, shape=(20, 20), axis_order="YX")
    )
    writer.open()
    staging = writer.staging_path
    assert staging is not None and staging.exists()
    assert sorted(tmp_path.iterdir()) == sorted([existing, staging])
    writer.write_region(
        (slice(0, 16), slice(0, 16)), np.zeros((16, 16), dtype="uint16")
    )
    destination.write_bytes(b"raced")
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        writer.commit()
    assert "fresh destination" in exc_info.value.reason
    assert not staging.exists()
    assert destination.read_bytes() == b"raced"
    writer.abort()
    assert sorted(tmp_path.iterdir()) == sorted([existing, destination])


def test_tiff_writer_abort_on_exception_leaves_no_partial_output(tmp_path):
    destination = tmp_path / "nested" / "dir" / "out.ome.tiff"
    writer = TiffStreamingWriter(
        **_writer_kwargs(destination, shape=(20, 20), axis_order="YX")
    )
    staging = []
    with pytest.raises(RuntimeError, match="boom"):
        with writer:
            staging.append(writer.staging_path)
            assert writer.is_open
            assert staging[0].exists()
            writer.write_region(
                (slice(0, 16), slice(0, 16)), np.zeros((16, 16), dtype="uint16")
            )
            raise RuntimeError("boom")
    assert not destination.exists()
    assert not staging[0].exists()
    assert not (tmp_path / "nested").exists()
    assert list(tmp_path.iterdir()) == []


def test_tiff_writer_staging_creation_failure_cleans_parent_dirs(tmp_path, monkeypatch):
    destination = tmp_path / "nested" / "dir" / "out.ome.tiff"
    writer = TiffStreamingWriter(
        **_writer_kwargs(destination, shape=(20, 20), axis_order="YX")
    )

    def fail_staging(directory, target_name):
        raise OSError("simulated staging creation failure")

    monkeypatch.setattr(tiff_streaming, "_create_staging_file", fail_staging)
    with pytest.raises(OSError, match="simulated staging creation failure"):
        writer.open()
    assert writer.staging_path is None
    assert not writer.is_open
    assert not (tmp_path / "nested").exists()
    assert list(tmp_path.iterdir()) == []


def test_tiff_writer_budget_refusal_before_filesystem_changes(tmp_path, low_budget):
    destination = tmp_path / "out.ome.tiff"
    tile_bytes = 16 * 16 * np.dtype("uint16").itemsize
    low_budget(2 * tile_bytes - 1)
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        TiffStreamingWriter(
            task_name="export_image_task",
            **_writer_kwargs(destination, shape=(20, 20), axis_order="YX"),
        )
    assert "budget" in exc_info.value.reason
    assert "tile" in exc_info.value.reason
    assert list(tmp_path.iterdir()) == []


def test_tiff_writer_retries_staging_name_collision(tmp_path, monkeypatch):
    destination = tmp_path / "collision.ome.tiff"
    occupied = tmp_path / ".collision.ome.tiff.collision.staging"
    occupied.write_bytes(b"keep")
    tokens = iter(["collision", "fresh"])
    monkeypatch.setattr(tiff_streaming.secrets, "token_hex", lambda _n: next(tokens))
    writer = TiffStreamingWriter(
        **_writer_kwargs(destination, shape=(20, 20), axis_order="YX")
    )
    writer.open()
    assert writer.staging_path == tmp_path / ".collision.ome.tiff.fresh.staging"
    assert occupied.read_bytes() == b"keep"
    writer.abort()
    assert occupied.read_bytes() == b"keep"
    assert sorted(tmp_path.iterdir()) == [occupied]
