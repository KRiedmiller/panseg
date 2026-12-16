"""Ticket 27: streaming export scale-to-origin with bounded two-pass normalization.

Covers eager/streaming parity for 2D/3D/TZYX/CZYX images and labels, the 4D
per-plane regression, original-voxel-size metadata updates, identity/all-ones
metadata-only planning, bounded two-pass structural checks, resampled-output
extrema normalization, writer-unit alignment across HDF5/OME-Zarr/TIFF, budget
refusals before reads/writes, and cleanup after a scaled export failure.
"""

import math
import warnings
import zlib
from pathlib import Path
from typing import ClassVar

import h5py
import numpy as np
import pytest
import tifffile
import zarr
from scipy.ndimage import zoom

import panseg.core.image as image_module
import panseg.io.adapters as adapters_module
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
from panseg.functionals.dataprocessing import plan_spatial_resample
from panseg.io.adapters import (
    FormatWriter,
    iter_chunk_regions,
    register_streaming_writer,
)
from panseg.io.h5 import H5StreamingWriter
from panseg.io.ome_zarr import (
    load_ome_zarr,
    read_ome_zarr_time_spacing,
    read_ome_zarr_voxel_size,
)
from panseg.io.ome_zarr_writer import OmeZarrStreamingWriter
from panseg.io.tiff import read_ome_time_spacing, read_tiff_voxel_size
from panseg.io.tiff_streaming import TiffStreamingWriter
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.io_tasks import export_image_task
from tests.streaming.lazy_source import SliceLoggedSource

LAYOUT_SHAPES = {
    "YX": (6, 8),
    "ZYX": (4, 6, 8),
    "TZYX": (2, 4, 6, 8),
    "CZYX": (2, 4, 6, 8),
}

# current / original = (z, y, x) factors (0.5, 1.5, 4/3): both down- and
# up-sampling axes on one tiny image.
AWKWARD_VOXEL_SIZE = VoxelSize(voxels_size=(0.5, 0.75, 1.0))
AWKWARD_ORIGINAL_VOXEL_SIZE = VoxelSize(voxels_size=(1.0, 0.5, 0.75))
AWKWARD_SPATIAL_FACTORS = (0.5, 1.5, 4.0 / 3.0)


def _axis_chunks(shape):
    partitions = []
    for extent in shape:
        split = max(1, extent // 2)
        remainder = extent - split
        partitions.append(tuple(part for part in (split, remainder) if part > 0))
    return tuple(partitions)


def _make_pair(
    data,
    layout,
    *,
    semantic_type=SemanticType.RAW,
    voxel_size=None,
    original_voxel_size=None,
    chunks=None,
    t_spacing=None,
):
    data = np.asarray(data)
    voxel_size = voxel_size or VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    original_voxel_size = original_voxel_size or voxel_size
    properties = ImageProperties(
        name="input",
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        original_voxel_size=original_voxel_size,
        image_layout=ImageLayout(layout),
        t_spacing=t_spacing,
    )
    eager = PanSegImage(data.copy(), properties.model_copy(deep=True))
    source = SliceLoggedSource(data)
    if chunks is None:
        chunks = _axis_chunks(data.shape)
    lazy = PanSegImage(source.to_dask(chunks=chunks), properties.model_copy(deep=True))
    return eager, lazy, source


def _deterministic_data(shape, dtype, semantic_type, seed=0):
    rng = np.random.default_rng(seed)
    if semantic_type == SemanticType.SEGMENTATION:
        return rng.integers(0, 17, size=shape).astype(dtype)
    if np.dtype(dtype).kind in "ui":
        return rng.integers(0, 201, size=shape).astype(dtype)
    return (rng.normal(loc=0.5, scale=3.0, size=shape)).astype(dtype)


def _spatial_factors_for_layout(layout, factors_zyx):
    axis_index = {"Z": 0, "Y": 1, "X": 2}
    spatial_axes = ImageLayout(layout).spatial_axes
    return tuple(factors_zyx[axis_index[axis]] for axis in spatial_axes)


def _expected_output_shape(shape, layout, factors_zyx):
    spatial_axes = ImageLayout(layout).spatial_axis_indices
    factors = _spatial_factors_for_layout(layout, factors_zyx)
    output_shape = list(shape)
    for axis, factor in zip(spatial_axes, factors):
        output_shape[axis] = round(shape[axis] * factor)
    return tuple(output_shape)


def _eager_scaled_planes(data, spatial_factors, order):
    spatial_ndim = len(spatial_factors)
    leading_shape = tuple(data.shape[: data.ndim - spatial_ndim])
    planes = data.reshape((-1, *data.shape[-spatial_ndim:]))
    scaled_planes = [zoom(plane, zoom=spatial_factors, order=order) for plane in planes]
    scaled = scaled_planes[0] if len(scaled_planes) == 1 else np.stack(scaled_planes)
    return scaled.reshape(*leading_shape, *scaled.shape[-spatial_ndim:])


def _is_full_region(region, shape):
    return all(
        entry.start in (None, 0) and entry.stop == extent and entry.step in (None, 1)
        for entry, extent in zip(region, shape)
    )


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


def _walk_metadata(value):
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _walk_metadata(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_metadata(item)


def _assert_no_origin_metadata(value):
    for mapping in _walk_metadata(value):
        assert "origin" not in mapping
        assert "translation" not in mapping
        transformations = mapping.get("coordinateTransformations")
        if transformations is not None:
            for transform in transformations:
                assert transform["type"] == "scale"
                assert set(transform) == {"type", "scale"}


def _zarr_group_attrs(path):
    root = zarr.open_group(store=str(path), mode="r")

    def collect(node):
        attrs = [dict(node.attrs)]
        if hasattr(node, "members"):
            for _name, child in node.members():
                attrs.extend(collect(child))
        return attrs

    return collect(root)


@pytest.fixture
def restore_writer_registry():
    adapters_module._ensure_builtin_adapters()
    saved = dict(adapters_module._WRITER_SPECS)
    try:
        yield
    finally:
        adapters_module._WRITER_SPECS.clear()
        adapters_module._WRITER_SPECS.update(saved)


# --- Eager/streaming parity with normalization and dtype conversion ---


@pytest.mark.parametrize("layout", ["YX", "ZYX", "TZYX", "CZYX"])
@pytest.mark.parametrize("input_dtype", ["uint8", "uint16", "float32"])
@pytest.mark.parametrize("semantic_type", [SemanticType.RAW, SemanticType.PREDICTION])
def test_streaming_scale_to_origin_parity_with_normalization_and_dtypes(
    tmp_path, layout, input_dtype, semantic_type
):
    shape = LAYOUT_SHAPES[layout]
    factors_zyx = (0.5, 1.5, 4.0 / 3.0)
    data = _deterministic_data(
        shape,
        input_dtype,
        semantic_type,
        seed=zlib.crc32(f"{layout}:{input_dtype}".encode("ascii")) % 1000,
    )
    t_spacing = 2.5 if "T" in layout else None
    eager, lazy, source = _make_pair(
        data,
        layout,
        semantic_type=semantic_type,
        voxel_size=AWKWARD_VOXEL_SIZE,
        original_voxel_size=AWKWARD_ORIGINAL_VOXEL_SIZE,
        chunks=_axis_chunks(shape),
        t_spacing=t_spacing,
    )
    expected_shape = _expected_output_shape(shape, layout, factors_zyx)
    for export_dtype in ("uint16", "float32", "float64"):
        eager_dir = tmp_path / f"eager_{export_dtype}"
        streamed_dir = tmp_path / f"streamed_{export_dtype}"
        with streaming_mode(False):
            save_image(
                eager,
                eager_dir,
                "out",
                key="raw",
                scale_to_origin=True,
                export_format="h5",
                data_type=export_dtype,
            )
        source.reset()
        with streaming_mode(True):
            save_image(
                lazy,
                streamed_dir,
                "out",
                key="raw",
                scale_to_origin=True,
                export_format="h5",
                data_type=export_dtype,
            )
        assert source.request_count > 0
        assert all(not _is_full_region(region, shape) for region in source.requests)
        with (
            h5py.File(eager_dir / "out.h5", "r") as eager_file,
            h5py.File(streamed_dir / "out.h5", "r") as streamed_file,
        ):
            expected = eager_file["raw"]
            actual = streamed_file["raw"]
            assert actual.shape == expected.shape == expected_shape
            assert actual.dtype == expected.dtype == np.dtype(export_dtype)
            np.testing.assert_array_equal(actual[...], expected[...])
            assert _attrs_dict_equal(actual.attrs, expected.attrs)
            assert tuple(actual.attrs["element_size_um"]) == tuple(
                AWKWARD_ORIGINAL_VOXEL_SIZE.as_tuple()
            )
            assert actual.attrs["axis_order"] == layout
            if "T" in layout:
                assert float(actual.attrs["t_spacing"]) == t_spacing
        assert list(streamed_dir.iterdir()) == [streamed_dir / "out.h5"]


@pytest.mark.parametrize("nan_block", ["first", "later"])
def test_streaming_scale_to_origin_nan_in_any_block_matches_eager(tmp_path, nan_block):
    shape = (8, 8)
    data = _deterministic_data(shape, "float32", SemanticType.RAW, seed=121)
    # The four writer blocks are 2x2 output quadrants; these source positions
    # put the NaN in the first or last output block after resampling.
    data[(0, 0) if nan_block == "first" else (7, 7)] = np.nan
    voxel_size = VoxelSize(voxels_size=(0.5, 0.5, 0.5))
    original_voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    eager, lazy, source = _make_pair(
        data,
        "YX",
        voxel_size=voxel_size,
        original_voxel_size=original_voxel_size,
        chunks=((4, 4), (4, 4)),
    )
    eager_dir = tmp_path / "eager"
    streamed_dir = tmp_path / "streamed"
    with streaming_mode(False):
        save_image(
            eager,
            eager_dir,
            "out",
            key="raw",
            scale_to_origin=True,
            export_format="h5",
            data_type="float32",
        )
    with streaming_mode(True):
        save_image(
            lazy,
            streamed_dir,
            "out",
            key="raw",
            scale_to_origin=True,
            export_format="h5",
            data_type="float32",
        )
    assert source.request_count > 0
    with (
        h5py.File(eager_dir / "out.h5", "r") as eager_file,
        h5py.File(streamed_dir / "out.h5", "r") as streamed_file,
    ):
        expected = eager_file["raw"][...]
        actual = streamed_file["raw"][...]
        assert actual.shape == expected.shape == (4, 4)
        # A NaN in the first resampled block made every output NaN even before
        # the fix; a NaN in a later block was previously dropped by the scalar
        # accumulation and must also poison every output block like eager.
        assert np.all(np.isnan(expected))
        assert np.all(np.isnan(actual))
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("export_dtype", ["uint16", "float32"])
def test_streaming_scale_to_origin_constant_image_parity(tmp_path, export_dtype):
    shape = (6, 8)
    data = np.full(shape, 7.25, dtype=np.float32)
    voxel_size = VoxelSize(voxels_size=(0.5, 0.5, 0.5))
    original_voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    eager, lazy, _source = _make_pair(
        data,
        "YX",
        voxel_size=voxel_size,
        original_voxel_size=original_voxel_size,
        chunks=_axis_chunks(shape),
    )
    eager_dir = tmp_path / "eager"
    streamed_dir = tmp_path / "streamed"
    with streaming_mode(False):
        save_image(
            eager,
            eager_dir,
            "out",
            key="raw",
            scale_to_origin=True,
            export_format="h5",
            data_type=export_dtype,
        )
    with streaming_mode(True):
        save_image(
            lazy,
            streamed_dir,
            "out",
            key="raw",
            scale_to_origin=True,
            export_format="h5",
            data_type=export_dtype,
        )
    with (
        h5py.File(eager_dir / "out.h5", "r") as eager_file,
        h5py.File(streamed_dir / "out.h5", "r") as streamed_file,
    ):
        expected = eager_file["raw"][...]
        actual = streamed_file["raw"][...]
        assert actual.shape == expected.shape == (3, 4)
        assert np.all(expected == 0)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("layout", ["YX", "ZYX", "TZYX"])
@pytest.mark.parametrize("export_dtype", ["uint16", "uint8"])
def test_streaming_label_scale_to_origin_skips_normalization_and_uses_order_zero(
    tmp_path, monkeypatch, layout, export_dtype
):
    shape = LAYOUT_SHAPES[layout]
    data = _deterministic_data(shape, "uint16", SemanticType.SEGMENTATION, seed=41)
    voxel_size = VoxelSize(voxels_size=(0.5, 0.5, 0.5))
    original_voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    eager, lazy, source = _make_pair(
        data,
        layout,
        semantic_type=SemanticType.SEGMENTATION,
        voxel_size=voxel_size,
        original_voxel_size=original_voxel_size,
        chunks=_axis_chunks(shape),
    )

    def fail_bounds_reduction(*args, **kwargs):
        raise AssertionError("label export must skip the normalization reduction pass")

    convert_bounds = []
    original_convert = image_module._convert_export_block

    def spy_convert(block, image_type, export_dtype, *, normalization_bounds=None):
        convert_bounds.append(normalization_bounds)
        return original_convert(
            block,
            image_type,
            export_dtype,
            normalization_bounds=normalization_bounds,
        )

    monkeypatch.setattr(
        image_module, "_resampled_normalization_bounds", fail_bounds_reduction
    )
    monkeypatch.setattr(image_module, "_convert_export_block", spy_convert)
    eager_dir = tmp_path / "eager"
    streamed_dir = tmp_path / "streamed"
    with streaming_mode(False):
        save_image(
            eager,
            eager_dir,
            "out",
            key="raw",
            scale_to_origin=True,
            export_format="h5",
            data_type=export_dtype,
        )
    with streaming_mode(True):
        save_image(
            lazy,
            streamed_dir,
            "out",
            key="raw",
            scale_to_origin=True,
            export_format="h5",
            data_type=export_dtype,
        )
    spatial_factors = _spatial_factors_for_layout(layout, (0.5, 0.5, 0.5))
    expected = _eager_scaled_planes(data, spatial_factors, order=0).astype(export_dtype)
    with (
        h5py.File(eager_dir / "out.h5", "r") as eager_file,
        h5py.File(streamed_dir / "out.h5", "r") as streamed_file,
    ):
        eager_dataset = eager_file["raw"]
        streamed_dataset = streamed_file["raw"]
        assert streamed_dataset.shape == eager_dataset.shape == expected.shape
        assert streamed_dataset.dtype == np.dtype(export_dtype)
        eager_values = eager_dataset[...]
        streamed_values = streamed_dataset[...]
        np.testing.assert_array_equal(eager_values, expected)
        np.testing.assert_array_equal(streamed_values, expected)
    # Nearest-neighbour labels contain only original IDs (cast), never values
    # rescaled to 0..255 by image normalization.
    assert np.any(streamed_values > 1)
    assert source.request_count > 0
    assert convert_bounds
    assert all(bounds is None for bounds in convert_bounds)


# --- 4D regression and metadata ---


@pytest.mark.parametrize("layout", ["TZYX", "CZYX"])
def test_eager_scale_to_origin_fixes_4d_per_plane_failure(tmp_path, layout):
    shape = LAYOUT_SHAPES[layout]
    data = _deterministic_data(shape, "float32", SemanticType.RAW, seed=51)
    eager, _lazy, _source = _make_pair(
        data,
        layout,
        voxel_size=AWKWARD_VOXEL_SIZE,
        original_voxel_size=AWKWARD_ORIGINAL_VOXEL_SIZE,
        chunks=_axis_chunks(shape),
    )
    out_dir = tmp_path / "eager"
    with streaming_mode(False):
        save_image(
            eager,
            out_dir,
            "out",
            key="raw",
            scale_to_origin=True,
            export_format="h5",
            data_type="float32",
        )
    spatial_factors = _spatial_factors_for_layout(layout, AWKWARD_SPATIAL_FACTORS)
    scaled = _eager_scaled_planes(data, spatial_factors, order=1)
    denominator = np.asarray(scaled.max() - scaled.min() + 1e-12, dtype="float32")
    expected = (scaled - scaled.min()) / denominator
    with h5py.File(out_dir / "out.h5", "r") as h5_file:
        dataset = h5_file["raw"]
        assert dataset.shape == scaled.shape == (2, 2, 9, 11)
        assert dataset.attrs["axis_order"] == layout
        assert tuple(dataset.attrs["element_size_um"]) == tuple(
            AWKWARD_ORIGINAL_VOXEL_SIZE.as_tuple()
        )
        np.testing.assert_array_equal(dataset[...], expected.astype("float32"))


def test_streaming_scale_to_origin_writers_roundtrip_and_metadata(
    tmp_path, monkeypatch, restore_writer_registry
):
    # format name -> (streaming writer class, output filename)
    formats = {
        "h5": (H5StreamingWriter, "out.h5"),
        "ome.zarr": (OmeZarrStreamingWriter, "out.ome.zarr"),
        "tiff": (TiffStreamingWriter, "out.ome.tiff"),
    }
    shape = (4, 8, 12)
    data = _deterministic_data(shape, "float32", SemanticType.RAW, seed=61)
    voxel_size = VoxelSize(voxels_size=(0.5, 0.5, 0.25))
    original_voxel_size = VoxelSize(voxels_size=(1.0, 0.75, 0.5))
    factors_zyx = (0.5, 2.0 / 3.0, 0.5)
    expected_shape = _expected_output_shape(shape, "ZYX", factors_zyx)
    eager, lazy, source = _make_pair(
        data,
        "ZYX",
        voxel_size=voxel_size,
        original_voxel_size=original_voxel_size,
        chunks=_axis_chunks(shape),
    )

    for export_format, (writer_cls, filename) in formats.items():
        eager_dir = tmp_path / f"eager_{export_format}"
        streamed_dir = tmp_path / f"streamed_{export_format}"
        target = streamed_dir / filename
        opens = []
        writes = []
        target_existed_during_write = []
        original_open = writer_cls.open
        original_write = writer_cls.write_region

        def spy_open(self, _original_open=original_open, _opens=opens):
            _opens.append(self)
            return _original_open(self)

        def spy_write(
            self,
            selection,
            block,
            _original_write=original_write,
            _writes=writes,
            _target_existed=target_existed_during_write,
            _target=target,
        ):
            _writes.append((selection, np.asarray(block).copy()))
            _target_existed.append(_target.exists())
            return _original_write(self, selection, block)

        with monkeypatch.context() as patch:
            patch.setattr(writer_cls, "open", spy_open)
            patch.setattr(writer_cls, "write_region", spy_write)
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")
                with streaming_mode(False):
                    save_image(
                        eager,
                        eager_dir,
                        "out",
                        key="raw",
                        scale_to_origin=True,
                        export_format=export_format,
                        data_type="uint16",
                    )
                with streaming_mode(True):
                    save_image(
                        lazy,
                        streamed_dir,
                        "out",
                        key="raw",
                        scale_to_origin=True,
                        export_format=export_format,
                        data_type="uint16",
                    )

        assert not any(
            "origin" in str(entry.message).lower()
            or "translation" in str(entry.message).lower()
            for entry in caught_warnings
        )
        assert len(opens) == 1
        writer = opens[0]
        assert writer.shape == expected_shape
        assert len(writes) > 1
        assert target_existed_during_write == [False] * len(writes)
        covered = np.zeros(expected_shape, dtype=int)
        for selection, block in writes:
            assert block.dtype == np.dtype("uint16")
            expected_block_shape = tuple(
                len(range(*entry.indices(extent)))
                for entry, extent in zip(selection, expected_shape)
            )
            assert block.shape == expected_block_shape
            for entry, chunk in zip(selection, writer.chunk_shape):
                assert entry.start % chunk == 0
                assert entry.stop - entry.start <= chunk
            covered[selection] += 1
        assert np.all(covered == 1)
        assert source.request_count > 0
        assert list(streamed_dir.iterdir()) == [target]

        if export_format == "h5":
            with (
                h5py.File(eager_dir / "out.h5", "r") as eager_file,
                h5py.File(target, "r") as streamed_file,
            ):
                expected = eager_file["raw"]
                actual = streamed_file["raw"]
                assert actual.shape == expected.shape == expected_shape
                assert actual.dtype == expected.dtype == np.dtype("uint16")
                np.testing.assert_array_equal(actual[...], expected[...])
                assert _attrs_dict_equal(actual.attrs, expected.attrs)
                assert tuple(actual.attrs["element_size_um"]) == tuple(
                    original_voxel_size.as_tuple()
                )
        elif export_format == "ome.zarr":
            expected = load_ome_zarr(eager_dir / filename, "raw")
            actual = load_ome_zarr(target, "raw")
            assert actual.shape == expected.shape == expected_shape
            np.testing.assert_array_equal(actual, expected)
            assert read_ome_zarr_voxel_size(target, "raw") == original_voxel_size
            assert read_ome_zarr_voxel_size(target, "raw") == read_ome_zarr_voxel_size(
                eager_dir / filename, "raw"
            )
            assert read_ome_zarr_time_spacing(target, "raw") == (
                read_ome_zarr_time_spacing(eager_dir / filename, "raw")
            )
            for attrs in _zarr_group_attrs(target):
                _assert_no_origin_metadata(attrs)
        else:
            eager_tiff_path = eager_dir / "out.tiff"
            with (
                tifffile.TiffFile(eager_tiff_path) as eager_tiff,
                tifffile.TiffFile(target) as streamed_tiff,
            ):
                expected = eager_tiff.asarray()
                actual = streamed_tiff.asarray()
                assert actual.shape == expected.shape == expected_shape
                assert streamed_tiff.series[0].dtype == np.dtype("uint16")
                assert streamed_tiff.series[0].keyframe.is_tiled is True
                np.testing.assert_array_equal(actual, expected)
            assert read_tiff_voxel_size(target) == original_voxel_size
            assert read_tiff_voxel_size(target) == read_tiff_voxel_size(eager_tiff_path)
            assert read_ome_time_spacing(target) == read_ome_time_spacing(
                eager_tiff_path
            )


# --- Identity / all-ones metadata-only path ---


@pytest.mark.parametrize("requires_scaling", [False, True])
def test_all_ones_scale_to_origin_plan_is_metadata_only_and_skips_resampling(
    tmp_path, monkeypatch, requires_scaling
):
    shape = (6, 8)
    data = _deterministic_data(shape, "uint16", SemanticType.SEGMENTATION, seed=71)
    if requires_scaling:
        # Only the absent Z calibration differs; spatial Y/X factors are 1.0.
        voxel_size = VoxelSize(voxels_size=(0.5, 1.0, 1.0))
        original_voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    else:
        voxel_size = VoxelSize(voxels_size=(0.5, 0.5, 0.5))
        original_voxel_size = voxel_size
    eager, lazy, source = _make_pair(
        data,
        "YX",
        semantic_type=SemanticType.SEGMENTATION,
        voxel_size=voxel_size,
        original_voxel_size=original_voxel_size,
        chunks=_axis_chunks(shape),
    )
    assert lazy.requires_scaling is requires_scaling

    def fail_plan(*args, **kwargs):
        raise AssertionError("all-ones scale-to-origin must not build a plan")

    with monkeypatch.context() as patch:
        patch.setattr(image_module.dp, "plan_spatial_resample", fail_plan)
        with streaming_mode(True):
            working_sets = plan_streaming_export(
                lazy,
                tmp_path / "plan_only",
                "out",
                key="raw",
                scale_to_origin=True,
                export_format="h5",
                data_type="uint16",
            )
    assert source.request_count == 0
    assert len(working_sets) == 1
    assert working_sets[0].unit_name != "resampled export block"
    assert not (tmp_path / "plan_only").exists()

    # The actual export still needs its normal bounded write reads, but skips
    # the extra resampling pass and updates metadata to the original voxel size.
    input_blocks = math.prod(len(chunks) for chunks in _axis_chunks(shape))
    eager_dir = tmp_path / "eager"
    streamed_dir = tmp_path / "streamed"
    with streaming_mode(False):
        save_image(
            eager,
            eager_dir,
            "out",
            key="raw",
            scale_to_origin=True,
            export_format="h5",
            data_type="uint16",
        )
    with streaming_mode(True):
        save_image(
            lazy,
            streamed_dir,
            "out",
            key="raw",
            scale_to_origin=True,
            export_format="h5",
            data_type="uint16",
        )
    assert source.request_count <= 2 * input_blocks
    with (
        h5py.File(eager_dir / "out.h5", "r") as eager_file,
        h5py.File(streamed_dir / "out.h5", "r") as streamed_file,
    ):
        expected = eager_file["raw"]
        actual = streamed_file["raw"]
        assert actual.shape == expected.shape == shape
        np.testing.assert_array_equal(actual[...], expected[...])
        np.testing.assert_array_equal(actual[...], data)
        assert _attrs_dict_equal(actual.attrs, expected.attrs)
        expected_voxel_size = original_voxel_size if requires_scaling else voxel_size
        assert tuple(actual.attrs["element_size_um"]) == tuple(
            expected_voxel_size.as_tuple()
        )


# --- Structural bounded two-pass and resampled-output extrema checks ---


def _axis_partition(extent, chunk):
    return tuple(min(chunk, extent - start) for start in range(0, extent, chunk))


def _overlap_count(start, stop, chunks):
    span_start = 0
    count = 0
    for chunk in chunks:
        span_stop = span_start + chunk
        if max(start, span_start) < min(stop, span_stop):
            count += 1
        span_start = span_stop
    return count


def test_streaming_scaled_image_two_pass_structure_and_plan_bounded_reads(
    tmp_path, monkeypatch
):
    shape = (8, 12)
    data = _deterministic_data(shape, "float32", SemanticType.RAW, seed=81)
    voxel_size = VoxelSize(voxels_size=(0.5, 0.5, 0.5))
    original_voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    chunks = ((3, 3, 2), (5, 4, 3))
    _eager, image, source = _make_pair(
        data,
        "YX",
        voxel_size=voxel_size,
        original_voxel_size=original_voxel_size,
        chunks=chunks,
    )
    events = []
    resample_shapes = []
    convert_calls = []
    writer_refs = []
    reads_at_open = []
    writes = []

    original_apply = image_module.dp.apply_resample_block

    def spy_apply(source_block, block, plan, *, output_dtype=None):
        result = original_apply(source_block, block, plan, output_dtype=output_dtype)
        events.append(("resample", tuple(result.shape)))
        resample_shapes.append(tuple(result.shape))
        return result

    original_convert = image_module._convert_export_block

    def spy_convert(block, image_type, export_dtype, *, normalization_bounds=None):
        convert_calls.append((tuple(np.asarray(block).shape), normalization_bounds))
        events.append(("convert", normalization_bounds is not None))
        return original_convert(
            block,
            image_type,
            export_dtype,
            normalization_bounds=normalization_bounds,
        )

    original_open = H5StreamingWriter.open
    original_write = H5StreamingWriter.write_region

    def spy_open(self):
        writer_refs.append(self)
        reads_at_open.append(source.request_count)
        events.append(("open",))
        return original_open(self)

    def spy_write(self, selection, block):
        events.append(("write", selection))
        writes.append((selection, np.asarray(block).copy()))
        return original_write(self, selection, block)

    monkeypatch.setattr(image_module.dp, "apply_resample_block", spy_apply)
    monkeypatch.setattr(image_module, "_convert_export_block", spy_convert)
    monkeypatch.setattr(H5StreamingWriter, "open", spy_open)
    monkeypatch.setattr(H5StreamingWriter, "write_region", spy_write)

    with streaming_mode(True):
        save_image(
            image,
            tmp_path / "out",
            "out",
            key="raw",
            scale_to_origin=True,
            export_format="h5",
            data_type="uint16",
        )

    assert len(writer_refs) == 1
    writer = writer_refs[0]
    regions = list(iter_chunk_regions(writer.shape, writer.chunk_shape))
    block_count = len(regions)
    assert writer.shape == (4, 6)
    assert block_count > 1
    assert len(writes) == block_count

    # Pass 1: one resample per writer block, no conversion/writes and no open.
    open_index = events.index(("open",))
    assert open_index == block_count
    assert all(entry[0] == "resample" for entry in events[:open_index])
    assert all(entry[0] != "convert" for entry in events[:open_index])
    # Pass 2: resample -> convert -> write per writer block.
    second_pass = events[open_index + 1 :]
    assert len(second_pass) == 3 * block_count
    for index, selection in enumerate(region for region in regions):
        resample_event, convert_event, write_event = second_pass[
            3 * index : 3 * index + 3
        ]
        assert resample_event[0] == "resample"
        assert convert_event == ("convert", True)
        assert write_event == ("write", selection)
    assert len(resample_shapes) == 2 * block_count
    assert len(convert_calls) == block_count
    assert len(writes) == block_count
    expected_shapes = [
        tuple(
            len(range(*entry.indices(extent)))
            for entry, extent in zip(selection, writer.shape)
        )
        for selection, _block in writes
    ]
    assert resample_shapes == expected_shapes * 2
    assert all(shape != writer.shape for shape in resample_shapes)

    # Reduction retains only scalar bounds passed to the block conversion.
    expected_scaled = zoom(data, zoom=(0.5, 0.5), order=1)
    expected_bounds = (expected_scaled.min(), expected_scaled.max())
    for _block_shape, bounds in convert_calls:
        assert bounds is not None
        assert np.ndim(bounds[0]) == 0
        assert np.ndim(bounds[1]) == 0
        assert float(bounds[0]) == pytest.approx(float(expected_bounds[0]))
        assert float(bounds[1]) == pytest.approx(float(expected_bounds[1]))

    covered = np.zeros(writer.shape, dtype=int)
    for selection, block in writes:
        assert block.dtype == np.dtype("uint16")
        for entry, chunk in zip(selection, writer.chunk_shape):
            assert entry.start % chunk == 0
            assert entry.stop - entry.start <= chunk
        covered[selection] += 1
    assert np.all(covered == 1)

    source_chunks = tuple(
        tuple(int(chunk) for chunk in axis_chunks) for axis_chunks in chunks
    )
    output_chunks = tuple(
        _axis_partition(extent, chunk)
        for extent, chunk in zip(writer.shape, writer.chunk_shape)
    )
    plan = plan_spatial_resample(
        shape,
        (0.5, 0.5),
        1,
        spatial_chunks=source_chunks,
        output_block_chunks=output_chunks,
    )
    expected_reads_per_pass = sum(
        math.prod(
            _overlap_count(
                block.input_crop_ranges[axis][0],
                block.input_crop_ranges[axis][1],
                source_chunks[axis],
            )
            for axis in range(2)
        )
        for block in plan.blocks
    )
    assert len(reads_at_open) == 1
    assert reads_at_open[0] == expected_reads_per_pass
    assert source.request_count - reads_at_open[0] == expected_reads_per_pass
    assert all(not _is_full_region(region, shape) for region in source.requests)
    assert list((tmp_path / "out").iterdir()) == [tmp_path / "out" / "out.h5"]


def test_streaming_scale_to_origin_normalizes_from_resampled_extrema(
    tmp_path, monkeypatch
):
    data = np.zeros((5, 5), dtype=np.float32)
    data[0, 0] = -2.0
    data[0, 4] = 1.0
    data[4, 0] = 2.0
    data[4, 4] = 5.0
    data[1, 1] = 1000.0
    data[2, 2] = -900.0
    voxel_size = VoxelSize(voxels_size=(0.4, 0.4, 0.4))
    original_voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    eager, lazy, _source = _make_pair(
        data,
        "YX",
        voxel_size=voxel_size,
        original_voxel_size=original_voxel_size,
        chunks=((2, 3), (2, 3)),
    )
    eager_dir = tmp_path / "eager"
    streamed_dir = tmp_path / "streamed"
    with streaming_mode(False):
        save_image(
            eager,
            eager_dir,
            "out",
            key="raw",
            scale_to_origin=True,
            export_format="h5",
            data_type="uint16",
        )
    captured_bounds = []
    original_convert = image_module._convert_export_block

    def spy_convert(block, image_type, export_dtype, *, normalization_bounds=None):
        captured_bounds.append(normalization_bounds)
        return original_convert(
            block,
            image_type,
            export_dtype,
            normalization_bounds=normalization_bounds,
        )

    monkeypatch.setattr(image_module, "_convert_export_block", spy_convert)
    with streaming_mode(True):
        save_image(
            lazy,
            streamed_dir,
            "out",
            key="raw",
            scale_to_origin=True,
            export_format="h5",
            data_type="uint16",
        )
    expected_scaled = zoom(data, zoom=(0.4, 0.4), order=1)
    expected_bounds = (float(expected_scaled.min()), float(expected_scaled.max()))
    assert expected_bounds == pytest.approx((-2.0, 5.0))
    assert expected_bounds != (float(data.min()), float(data.max()))
    assert captured_bounds
    for bounds in captured_bounds:
        assert bounds is not None
        assert float(bounds[0]) == pytest.approx(expected_bounds[0])
        assert float(bounds[1]) == pytest.approx(expected_bounds[1])
    with (
        h5py.File(eager_dir / "out.h5", "r") as eager_file,
        h5py.File(streamed_dir / "out.h5", "r") as streamed_file,
    ):
        expected = eager_file["raw"]
        actual = streamed_file["raw"]
        assert actual.shape == expected.shape == (2, 2)
        np.testing.assert_array_equal(actual[...], expected[...])
        # A source-extrema normalization would crush the corner values far
        # below the expected range.
        wrong_denominator = np.asarray(data.max() - data.min() + 1e-12, dtype="float32")
        wrong = (expected_scaled - data.min()) / wrong_denominator
        assert not np.array_equal(
            actual[...], (wrong * np.iinfo("uint16").max).astype("uint16")
        )


# --- Budget and invalid-factor refusals before reads/writes ---


@pytest.mark.parametrize(
    "voxel_size, reason_fragment",
    [
        (VoxelSize(voxels_size=(1.0, np.nan, 1.0)), "finite"),
        (VoxelSize(voxels_size=(1.0, np.inf, 1.0)), "finite"),
        (VoxelSize(voxels_size=(1.0, 0.01, 1.0)), "zero-length"),
    ],
    ids=["nan-factor", "infinite-factor", "zero-length-output"],
)
def test_streaming_export_refuses_invalid_scale_factors_before_reads_or_writes(
    tmp_path, voxel_size, reason_fragment
):
    shape = (6, 8)
    data = _deterministic_data(shape, "float32", SemanticType.RAW, seed=131)
    original_voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    _eager, lazy, source = _make_pair(
        data,
        "YX",
        voxel_size=voxel_size,
        original_voxel_size=original_voxel_size,
        chunks=_axis_chunks(shape),
    )
    export_dir = tmp_path / "export"
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            plan_streaming_export(
                lazy,
                export_dir,
                "out",
                key="raw",
                scale_to_origin=True,
                export_format="h5",
                data_type="uint16",
            )
        assert exc_info.value.task_name == "export_image_task"
        assert "invalid scale-to-origin spatial resampling" in exc_info.value.reason
        assert reason_fragment in exc_info.value.reason.lower()

        with pytest.raises(StreamingUnsupportedError):
            save_image(
                lazy,
                export_dir,
                "out",
                key="raw",
                scale_to_origin=True,
                export_format="h5",
                data_type="uint16",
            )
    assert source.request_count == 0
    assert not export_dir.exists()


class _ProbeResampleBudgetWriter(FormatWriter):
    instances: ClassVar[list["_ProbeResampleBudgetWriter"]] = []

    def __init__(
        self,
        *,
        path,
        key=None,
        shape=(),
        dtype="uint16",
        working_set=None,
        **_kwargs,
    ):
        self.path = Path(path)
        self.key = key
        self.shape = tuple(int(size) for size in shape)
        self.dtype = np.dtype(dtype)
        self.chunk_shape = (2, 2)
        self._working_set = WorkingSet("probe writer block", output_buffers=1)
        self.events = []
        self.__class__.instances.append(self)

    def working_set(self):
        return self._working_set

    def open(self):
        self.events.append("open")

    def write_region(self, selection, block):
        self.events.append("write")

    def commit(self):
        self.events.append("commit")

    def abort(self):
        self.events.append("abort")


def test_resampling_budget_refusal_before_reads_writes_and_open(
    tmp_path, low_budget, restore_writer_registry
):
    _ProbeResampleBudgetWriter.instances = []
    register_streaming_writer(
        "probe_resample_budget",
        _ProbeResampleBudgetWriter,
        formats=("probe_resample_budget",),
    )
    data = _deterministic_data((5, 5), "float32", SemanticType.RAW, seed=91)
    voxel_size = VoxelSize(voxels_size=(0.4, 0.4, 0.4))
    original_voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    _eager, lazy, source = _make_pair(
        data,
        "YX",
        voxel_size=voxel_size,
        original_voxel_size=original_voxel_size,
        chunks=((2, 3), (2, 3)),
    )
    export_dir = tmp_path / "export"
    _ProbeResampleBudgetWriter.instances = []
    low_budget(1)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            plan_streaming_export(
                lazy,
                export_dir,
                "out",
                key="raw",
                scale_to_origin=True,
                export_format="probe_resample_budget",
                data_type="uint16",
            )
        assert exc_info.value.task_name == "export_image_task"
        assert "resampled export block" in exc_info.value.reason
        assert "budget" in exc_info.value.reason.lower()

        with pytest.raises(StreamingUnsupportedError):
            save_image(
                lazy,
                export_dir,
                "out",
                key="raw",
                scale_to_origin=True,
                export_format="probe_resample_budget",
                data_type="uint16",
            )
    assert source.request_count == 0
    assert not export_dir.exists()
    assert _ProbeResampleBudgetWriter.instances
    for writer in _ProbeResampleBudgetWriter.instances:
        assert "open" not in writer.events
        assert "write" not in writer.events


# --- Failure cleanup and task path ---


@pytest.mark.parametrize("error_kind", ["failure", "cancellation"])
def test_streaming_scaled_export_failure_and_cancellation_cleanup(
    tmp_path, monkeypatch, error_kind
):
    shape = (6, 8)
    data = _deterministic_data(shape, "float32", SemanticType.RAW, seed=101)
    _eager, lazy, _source = _make_pair(
        data,
        "YX",
        voxel_size=VoxelSize(voxels_size=(0.5, 0.5, 0.5)),
        original_voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
        chunks=_axis_chunks(shape),
    )
    export_dir = tmp_path / "export"

    def failing_write(self, selection, block):
        if error_kind == "failure":
            raise RuntimeError("simulated scaled write failure")
        raise KeyboardInterrupt("simulated scaled cancellation")

    monkeypatch.setattr(H5StreamingWriter, "write_region", failing_write)
    with streaming_mode(True):
        if error_kind == "failure":
            with pytest.raises(RuntimeError, match="simulated scaled write failure"):
                save_image(
                    lazy,
                    export_dir,
                    "out",
                    key="raw",
                    scale_to_origin=True,
                    export_format="h5",
                    data_type="uint16",
                )
        else:
            with pytest.raises(KeyboardInterrupt):
                save_image(
                    lazy,
                    export_dir,
                    "out",
                    key="raw",
                    scale_to_origin=True,
                    export_format="h5",
                    data_type="uint16",
                )
    assert not (export_dir / "out.h5").exists()
    if export_dir.exists():
        assert list(export_dir.iterdir()) == []


def test_export_image_task_accepts_scale_to_origin_streaming(tmp_path):
    shape = (6, 8)
    data = _deterministic_data(shape, "float32", SemanticType.RAW, seed=111)
    eager, lazy, source = _make_pair(
        data,
        "YX",
        voxel_size=VoxelSize(voxels_size=(0.5, 0.5, 0.5)),
        original_voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
        chunks=_axis_chunks(shape),
    )
    eager_dir = tmp_path / "eager"
    streamed_dir = tmp_path / "streamed"
    with streaming_mode(False):
        save_image(
            eager,
            eager_dir,
            "out",
            key="raw",
            scale_to_origin=True,
            export_format="h5",
            data_type="uint16",
        )
    with streaming_mode(True):
        # The decorated task return annotation is a union of runtime message
        # objects; this call is the normal task dispatch path returning None.
        export_image_task(  # pyright: ignore
            image=lazy,
            export_directory=streamed_dir,
            name_pattern="out",
            key="raw",
            scale_to_origin=True,
            export_format="h5",
            data_type="uint16",
        )
    assert source.request_count > 0
    with (
        h5py.File(eager_dir / "out.h5", "r") as eager_file,
        h5py.File(streamed_dir / "out.h5", "r") as streamed_file,
    ):
        expected = eager_file["raw"]
        actual = streamed_file["raw"]
        assert actual.shape == expected.shape == (3, 4)
        np.testing.assert_array_equal(actual[...], expected[...])
        assert _attrs_dict_equal(actual.attrs, expected.attrs)
