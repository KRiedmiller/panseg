import dask.array as da
import numpy as np
import pytest
from dask.array import Array as DaskArray

from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
    _import_array_to_images,
    _source_dropped_chunk_spans,
    crop_to_stack_layout,
)
from panseg.functionals.dataprocessing.dataprocessing import (
    normalize_01,
    normalize_01_channel_wise,
)
from panseg.io.voxelsize import VoxelSize
from tests.streaming.lazy_source import SliceLoggedSource


def make_properties(
    layout: ImageLayout,
    *,
    name: str = "image",
    semantic_type: SemanticType = SemanticType.RAW,
    voxel_size: VoxelSize | None = None,
    t_spacing: float | None = None,
) -> ImageProperties:
    voxel_size = voxel_size or VoxelSize(voxels_size=(0.5, 0.25, 0.25), unit="um")
    return ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        image_layout=layout,
        original_voxel_size=voxel_size,
        t_spacing=t_spacing,
    )


def make_lazy_image(
    data: np.ndarray,
    layout: ImageLayout,
    *,
    chunks=None,
    name: str = "image",
    semantic_type: SemanticType = SemanticType.RAW,
    voxel_size: VoxelSize | None = None,
    t_spacing: float | None = None,
):
    source = SliceLoggedSource(data)
    array = source.to_dask(chunks=chunks)
    properties = make_properties(
        layout,
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        t_spacing=t_spacing,
    )
    return PanSegImage(array, properties), source, array


def test_lazy_construction_and_metadata_are_metadata_only():
    data = np.arange(2 * 3 * 6 * 8, dtype=np.float32).reshape(2, 3, 6, 8)
    voxel_size = VoxelSize(voxels_size=(0.5, 0.25, 0.125), unit="um")
    image, source, array = make_lazy_image(
        data,
        ImageLayout.TZYX,
        chunks=(1, 2, 3, 2),
        name="lazy",
        voxel_size=voxel_size,
        t_spacing=2.5,
    )

    assert source.request_count == 0
    assert image.is_lazy is True
    assert image.lazy_data is array
    assert image.shape == (2, 3, 6, 8)
    assert image.dtype == np.dtype("float32")
    assert image.image_layout == ImageLayout.TZYX
    assert image.voxel_size == voxel_size
    assert image.original_voxel_size == voxel_size
    assert image.properties.t_spacing == 2.5
    assert image.properties.t_unit == "s"
    assert image.name == "lazy"
    assert image.semantic_type == SemanticType.RAW
    assert image.scale == (1.0, 0.5, 0.25, 0.125)
    assert image.id is not None
    assert image.unique_name == f"lazy_{image.id}"
    assert source.request_count == 0

    # Metadata serialization keeps only properties, never data or handles.
    metadata = image.properties.model_dump_json()
    assert "lazy" in metadata
    assert "SliceLogged" not in metadata


def _marked_lazy_array(shape, chunks, marker):
    array = da.zeros(shape, chunks=chunks)
    array._panseg_source_block_shape = marker
    return array


def test_source_block_marker_transforms_through_axis_selection_shapes():
    # Dropping a unit-extent physical storage axis preserves the remaining
    # storage block shape and records the dropped span for ticket-25 metadata.
    squeezed = PanSegImage(
        _marked_lazy_array((1, 2, 4, 4), (1, 1, 4, 4), (1, 2, 8, 8)),
        make_properties(ImageLayout.TZYX),
    )
    assert squeezed.image_layout == ImageLayout.ZYX
    assert squeezed.lazy_data._panseg_source_block_shape == (2, 8, 8)
    assert squeezed.lazy_data._panseg_source_dropped_chunk_spans == (1,)

    unit_channel = PanSegImage(
        _marked_lazy_array((2, 3, 4, 4), (1, 1, 4, 4), (1, 2, 8, 8)),
        make_properties(ImageLayout.CZYX),
    )
    channels = unit_channel.split_channels()
    assert all(
        channel.lazy_data._panseg_source_block_shape == (2, 8, 8)
        for channel in channels
    )
    assert all(
        channel.lazy_data._panseg_source_dropped_chunk_spans == (1,)
        for channel in channels
    )

    # Dropping an axis whose physical storage extent is >1 still decodes that
    # whole block, so the reduced-rank marker is refused conservatively and the
    # dropped span records the padded storage extent rather than the Dask chunk.
    padded_channel = PanSegImage(
        _marked_lazy_array((2, 3, 4, 4), (1, 1, 4, 4), (2, 2, 8, 8)),
        make_properties(ImageLayout.CZYX),
    )
    padded_channels = padded_channel.split_channels()
    assert all(
        hasattr(channel.lazy_data, "_panseg_source_block_shape")
        for channel in padded_channels
    )
    assert all(
        channel.lazy_data._panseg_source_block_shape is None
        for channel in padded_channels
    )
    assert all(
        channel.lazy_data._panseg_source_dropped_chunk_spans == (2,)
        for channel in padded_channels
    )

    time_series = PanSegImage(
        _marked_lazy_array((2, 3, 4, 4), (1, 1, 4, 4), (1, 2, 8, 8)),
        make_properties(ImageLayout.TZYX, t_spacing=2.0),
    )
    timepoint = time_series.timepoint_view(0)
    assert timepoint.lazy_data._panseg_source_block_shape == (2, 8, 8)
    assert timepoint.lazy_data._panseg_source_dropped_chunk_spans == (1,)

    padded_series = PanSegImage(
        _marked_lazy_array((2, 3, 4, 4), (1, 1, 4, 4), (2, 2, 8, 8)),
        make_properties(ImageLayout.TZYX, t_spacing=2.0),
    )
    padded_timepoint = padded_series.timepoint_view(0)
    assert padded_timepoint.lazy_data._panseg_source_block_shape is None
    assert padded_timepoint.lazy_data._panseg_source_dropped_chunk_spans == (2,)


def test_crop_to_stack_layout_preserves_runtime_markers_and_dropped_spans():
    array = _marked_lazy_array((2, 3, 4, 4), (1, 1, 4, 4), (1, 2, 8, 8))
    array._panseg_seekable_source = "test-sliced-source"
    array._panseg_source_dropped_chunk_spans = (4,)
    array._panseg_custom_runtime_marker = "keep-me"

    # Slice-only entries keep rank and all runtime metadata unchanged.
    layout, sliced = crop_to_stack_layout(array, "CZYX", "0:2,:,:,1:")
    assert layout == "CZYX"
    assert sliced.shape == (2, 3, 4, 3)
    assert sliced._panseg_source_block_shape == (1, 2, 8, 8)
    assert sliced._panseg_seekable_source == "test-sliced-source"
    assert sliced._panseg_source_dropped_chunk_spans == (4,)
    assert sliced._panseg_custom_runtime_marker == "keep-me"

    # An integer entry replays _take_axis marker transform and dropped-span
    # bookkeeping on top of the slice-only path.
    layout, dropped = crop_to_stack_layout(array, "CZYX", "1,:,1:,:")
    assert layout == "ZYX"
    assert dropped.shape == (3, 3, 4)
    assert dropped._panseg_source_block_shape == (2, 8, 8)
    assert dropped._panseg_seekable_source == "test-sliced-source"
    assert dropped._panseg_source_dropped_chunk_spans == (4, 1)
    assert dropped._panseg_custom_runtime_marker == "keep-me"

    # Dropping a padded storage axis still refuses the reduced-rank marker and
    # records the physical storage extent rather than the visible chunk extent.
    padded = _marked_lazy_array((2, 3, 4, 4), (1, 1, 4, 4), (2, 2, 8, 8))
    padded._panseg_seekable_source = "test-padded-sliced-source"
    layout, dropped_padded = crop_to_stack_layout(padded, "CZYX", "0,:,:,:")
    assert layout == "ZYX"
    assert dropped_padded.shape == (3, 4, 4)
    assert dropped_padded._panseg_source_block_shape is None
    assert dropped_padded._panseg_seekable_source == "test-padded-sliced-source"
    assert dropped_padded._panseg_source_dropped_chunk_spans == (2,)


def test_import_array_inline_slice_preserves_runtime_markers():
    array = _marked_lazy_array((2, 3, 4, 4), (1, 1, 4, 4), (1, 2, 8, 8))
    array._panseg_seekable_source = "test-inline-sliced-source"

    images = _import_array_to_images(
        array,
        voxel_size=VoxelSize(),
        t_spacing=None,
        t_unit="s",
        stack_layout="CZYX",
        slicing="0:2,:,:,1:",
        image_name="sliced",
        semantic_type="segmentation",
        source_file_name="source",
    )
    assert isinstance(images, list)
    assert len(images) == 2
    for image in images:
        assert image.image_layout == ImageLayout.ZYX
        assert image.shape == (3, 4, 3)
        assert image.lazy_data._panseg_source_block_shape == (2, 8, 8)
        assert image.lazy_data._panseg_seekable_source == "test-inline-sliced-source"
        assert image.lazy_data._panseg_source_dropped_chunk_spans == (1,)


@pytest.mark.parametrize(
    (
        "layout",
        "shape",
        "chunks",
        "marker",
        "expected_layout",
        "expected_shape",
        "expected_marker",
        "expected_spans",
    ),
    [
        ("CYX", (2, 4, 4), (1, 4, 4), (1, 8, 8), "YX", (4, 4), (8, 8), (1,)),
        (
            "CZYX",
            (2, 3, 4, 4),
            (1, 1, 4, 4),
            (1, 2, 8, 8),
            "ZYX",
            (3, 4, 4),
            (2, 8, 8),
            (1,),
        ),
        (
            "TCYX",
            (2, 2, 4, 4),
            (1, 1, 4, 4),
            (1, 1, 8, 8),
            "TYX",
            (2, 4, 4),
            (1, 8, 8),
            (1,),
        ),
        (
            "TCZYX",
            (2, 2, 3, 4, 4),
            (1, 1, 1, 4, 4),
            (1, 1, 2, 8, 8),
            "TZYX",
            (2, 3, 4, 4),
            (1, 2, 8, 8),
            (1,),
        ),
        ("CYX", (2, 4, 4), (1, 4, 4), (2, 8, 8), "YX", (4, 4), None, (2,)),
    ],
)
def test_channel_split_import_preserves_runtime_markers(
    layout,
    shape,
    chunks,
    marker,
    expected_layout,
    expected_shape,
    expected_marker,
    expected_spans,
):
    array = _marked_lazy_array(shape, chunks, marker)
    array._panseg_seekable_source = "test-channel-source"

    images = _import_array_to_images(
        array,
        voxel_size=VoxelSize(),
        t_spacing=None,
        t_unit="s",
        stack_layout=layout,
        slicing=None,
        image_name="channels",
        semantic_type="segmentation",
        source_file_name="source",
    )
    assert isinstance(images, list)
    assert [image.name for image in images] == ["channels_0", "channels_1"]
    for image in images:
        assert image.image_layout == ImageLayout(expected_layout)
        assert image.shape == expected_shape
        assert hasattr(image.lazy_data, "_panseg_source_block_shape")
        assert image.lazy_data._panseg_source_block_shape == expected_marker
        assert image.lazy_data._panseg_seekable_source == "test-channel-source"
        assert image.lazy_data._panseg_source_dropped_chunk_spans == expected_spans


def test_lazy_constructor_squeezes_and_converts_layout_without_reading():
    data = np.arange(1 * 2 * 3 * 4, dtype=np.uint16).reshape(1, 2, 3, 4)
    image, source, _ = make_lazy_image(
        data,
        ImageLayout.CZYX,
        chunks=(1, 1, 2, 2),
    )
    assert source.request_count == 0
    assert image.image_layout == ImageLayout.ZYX
    assert image.shape == (2, 3, 4)
    assert image.is_lazy is True
    assert source.request_count == 0

    # Deprecated ZCYX is converted to CZYX and then squeezed lazily.
    zcyx_data = np.arange(3 * 1 * 4 * 5, dtype=np.uint16).reshape(3, 1, 4, 5)
    zcyx_image, zcyx_source, _ = make_lazy_image(
        zcyx_data,
        ImageLayout.ZCYX,
        chunks=(2, 1, 2, 2),
    )
    assert zcyx_source.request_count == 0
    assert zcyx_image.image_layout == ImageLayout.ZYX
    assert zcyx_image.shape == (3, 4, 5)
    assert zcyx_image.is_lazy is True


def test_lazy_accessor_is_identity_without_normalization_or_copying():
    data = np.linspace(10, 100, 12, dtype=np.float32).reshape(3, 4)
    eager = PanSegImage(data, make_properties(ImageLayout.YX))
    assert eager.is_lazy is False
    assert eager.lazy_data is data
    np.testing.assert_array_equal(eager.lazy_data, data)

    lazy_data = np.arange(12, dtype=np.float32).reshape(3, 4) + 50.0
    lazy, source, array = make_lazy_image(lazy_data, ImageLayout.YX, chunks=(2, 2))
    assert lazy.is_lazy is True
    assert lazy.lazy_data is array
    assert source.request_count == 0


def test_layer_reconstruction_does_not_compute_lazy_pixels():
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    image, source, array = make_lazy_image(
        data, ImageLayout.YX, chunks=(2, 2), name="lazy_layer"
    )

    data_out, metadata, layer_type = image.to_napari_layer_tuple()

    assert data_out is array
    assert layer_type == "image"
    assert metadata["name"] == "lazy_layer"
    assert metadata["metadata"]["id"] == image.id
    assert metadata["axis_labels"] == ["y", "x"]
    assert source.request_count == 0

    # from_napari_layer reads metadata and the underlying array reference only.
    from napari.layers import Image

    # napari refreshes the displayed slice on creation unless the layer starts
    # hidden; explicit contrast limits avoid computing the data range.
    source.reset()
    layer = Image(
        array,
        metadata=metadata["metadata"],
        name=metadata["name"],
        contrast_limits=(0, 1),
        visible=False,
    )
    assert source.request_count == 0
    restored = PanSegImage.from_napari_layer(layer)
    assert source.request_count == 0
    assert restored.id == image.id
    assert restored.shape == image.shape
    assert restored.dtype == image.dtype
    assert restored.is_lazy is True
    assert restored.lazy_data is array


def test_lazy_get_data_fails_clearly_without_reading():
    data = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    image, source, _ = make_lazy_image(data, ImageLayout.CYX, chunks=(1, 2, 2))

    with pytest.raises(ValueError, match="lazy"):
        image.get_data()
    with pytest.raises(ValueError, match="lazy"):
        image.get_data(channel=1)
    with pytest.raises(ValueError, match="lazy"):
        image.get_data(normalize_01=True)
    assert source.request_count == 0


def test_eager_get_data_behavior_and_explicit_normalization_match():
    data = np.linspace(-2, 3, 12, dtype=np.float32).reshape(3, 4)
    image = PanSegImage(data, make_properties(ImageLayout.YX))

    assert image.get_data() is data
    expected = normalize_01(data)
    np.testing.assert_array_equal(image.get_data(normalize_01=True), expected)
    np.testing.assert_array_equal(image.normalize_01_data(), expected)
    assert isinstance(image.normalize_01_data(), np.ndarray)
    np.testing.assert_array_equal(image.lazy_data, data)

    cyx_data = np.stack(
        [
            np.arange(6, dtype=np.float32).reshape(2, 3),
            np.arange(6, dtype=np.float32).reshape(2, 3) + 50,
        ],
        axis=0,
    )
    cyx = PanSegImage(cyx_data, make_properties(ImageLayout.CYX))
    channel = 1
    np.testing.assert_array_equal(
        cyx.get_data(channel=channel, normalize_01=True),
        normalize_01(cyx_data[channel]),
    )
    np.testing.assert_array_equal(
        cyx.normalize_01_data(channel=channel),
        normalize_01(cyx_data[channel]),
    )
    np.testing.assert_array_equal(
        cyx.get_data(normalize_01=True),
        normalize_01_channel_wise(cyx_data, channel_axis=0),
    )
    np.testing.assert_array_equal(
        cyx.normalize_01_data(),
        normalize_01_channel_wise(cyx_data, channel_axis=0),
    )

    labels = np.array([[0, 1], [2, 3]], dtype=np.uint16)
    label_image = PanSegImage(
        labels,
        make_properties(ImageLayout.YX, semantic_type=SemanticType.SEGMENTATION),
    )
    assert label_image.get_data(normalize_01=True) is labels
    assert label_image.normalize_01_data() is labels


def test_lazy_explicit_normalization_is_lazy_and_has_existing_scope():
    data = np.arange(1, 25, dtype=np.uint16).reshape(4, 6)
    image, source, _ = make_lazy_image(data, ImageLayout.YX, chunks=(2, 3))

    normalized = image.normalize_01_data()

    assert isinstance(normalized, DaskArray)
    assert source.request_count == 0
    computed = normalized.compute()
    expected = normalize_01(data)
    assert computed.dtype == expected.dtype
    np.testing.assert_array_equal(computed, expected)
    assert source.request_count > 0

    # Multichannel scope: each channel independently.
    channel_data = np.stack(
        [
            np.arange(12, dtype=np.float32).reshape(3, 4),
            np.arange(12, dtype=np.float32).reshape(3, 4) * 5 + 10,
        ],
        axis=0,
    )
    channel_image, channel_source, _ = make_lazy_image(
        channel_data, ImageLayout.CYX, chunks=(1, 2, 2)
    )
    channel_normalized = channel_image.normalize_01_data()
    assert isinstance(channel_normalized, DaskArray)
    assert channel_source.request_count == 0
    expected_channels = normalize_01_channel_wise(channel_data, channel_axis=0)
    computed_channels = channel_normalized.compute()
    assert computed_channels.dtype == expected_channels.dtype
    np.testing.assert_array_equal(computed_channels, expected_channels)

    selected = channel_image.normalize_01_data(channel=1)
    channel_source.reset()
    assert isinstance(selected, DaskArray)
    assert channel_source.request_count == 0
    np.testing.assert_array_equal(selected.compute(), normalize_01(channel_data[1]))

    with pytest.raises(ValueError, match="positive"):
        channel_image.normalize_01_data(channel=-1)
    with pytest.raises(ValueError, match="out of bounds"):
        channel_image.normalize_01_data(channel=2)

    # Label images are not normalized, matching get_data(normalize_01=True).
    label_data = np.array([[0, 1], [2, 3]], dtype=np.uint16)
    label_image, label_source, label_array = make_lazy_image(
        label_data,
        ImageLayout.YX,
        chunks=(1, 2),
        semantic_type=SemanticType.SEGMENTATION,
    )
    label_normalized = label_image.normalize_01_data()
    assert label_normalized is label_array
    assert label_source.request_count == 0


def test_lazy_materialize_selection_reads_only_intersecting_chunks():
    data = np.arange(6 * 8, dtype=np.float32).reshape(6, 8)
    image, source, _ = make_lazy_image(data, ImageLayout.YX, chunks=(2, 4))
    selection = (slice(2, 4), slice(4, 6))

    result = image.materialize_data(selection)

    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, data[selection])
    assert source.request_count > 0
    for request in source.requests:
        assert request[0].start >= 2 and request[0].stop <= 4
        assert request[1].start >= 4 and request[1].stop <= 8

    source.reset()
    selected_channel_data = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    channel_image, channel_source, _ = make_lazy_image(
        selected_channel_data, ImageLayout.CYX, chunks=(1, 2, 2)
    )
    np.testing.assert_array_equal(
        channel_image.materialize_data((slice(1, 2), slice(0, 3)), channel=1),
        selected_channel_data[1, 1:2, :3],
    )
    assert all(
        request[0].start == 1 and request[0].stop == 2
        for request in channel_source.requests
    )

    eager = PanSegImage(data, make_properties(ImageLayout.YX))
    np.testing.assert_array_equal(eager.materialize_data(selection), data[selection])
    np.testing.assert_array_equal(
        eager.materialize_data(selection, normalize_01=True),
        normalize_01(data)[selection],
    )


def test_lazy_normalized_bounded_selection_matches_eager_slice():
    data = np.arange(1, 6 * 8 + 1, dtype=np.float32).reshape(6, 8)
    image, source, _ = make_lazy_image(data, ImageLayout.YX, chunks=(2, 4))
    selection = (slice(1, 3), slice(2, 5))

    result = image.materialize_data(selection, normalize_01=True)

    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, normalize_01(data)[selection])
    # The source only serves bounded blocks; full-array conversion is rejected.
    assert source.request_count > 0
    assert all(
        request[0].stop - request[0].start <= 2
        and request[1].stop - request[1].start <= 4
        for request in source.requests
    )


def test_lazy_split_timepoints_restack_and_channel_merge_are_lazy():
    timeseries_data = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    timeseries, source, _ = make_lazy_image(
        timeseries_data,
        ImageLayout.TYX,
        chunks=(1, 2, 2),
        t_spacing=3.0,
    )

    timepoints = timeseries.split_timepoints()
    assert source.request_count == 0
    assert len(timepoints) == 2
    assert all(tp.is_lazy for tp in timepoints)
    assert all(tp.image_layout == ImageLayout.YX for tp in timepoints)
    assert all(tp.shape == (3, 4) for tp in timepoints)
    np.testing.assert_array_equal(timepoints[0].materialize_data(), timeseries_data[0])
    np.testing.assert_array_equal(timepoints[1].materialize_data(), timeseries_data[1])

    from panseg.core.image import restack_timepoints

    restacked = restack_timepoints(timepoints, t_spacing=3.0, name="restacked")
    assert restacked.is_lazy
    assert restacked.image_layout == ImageLayout.TYX
    np.testing.assert_array_equal(restacked.materialize_data(), timeseries_data)

    left_data = timeseries_data[0]
    right_data = timeseries_data[0] + 10
    left, left_source, _ = make_lazy_image(left_data, ImageLayout.YX, chunks=(2, 2))
    right, right_source, _ = make_lazy_image(right_data, ImageLayout.YX, chunks=(1, 4))

    merged = left.merge_with(right)
    assert merged.is_lazy
    assert merged.image_layout == ImageLayout.CYX
    assert merged.shape == (2, 3, 4)
    assert left_source.request_count == 0
    assert right_source.request_count == 0
    np.testing.assert_array_equal(
        merged.materialize_data(), np.stack([left_data, right_data], axis=0)
    )

    channels = merged.split_channels()
    assert all(channel.is_lazy for channel in channels)
    np.testing.assert_array_equal(channels[0].materialize_data(), left_data)
    np.testing.assert_array_equal(channels[1].materialize_data(), right_data)


def test_lazy_timepoint_view_preserves_dropped_source_chunk_spans():
    data = np.arange(4 * 2 * 3 * 4, dtype=np.float32).reshape(4, 2, 3, 4)
    timeseries, source, _ = make_lazy_image(
        data,
        ImageLayout.TZYX,
        chunks=(2, 1, 2, 2),
        t_spacing=2.5,
    )
    assert _source_dropped_chunk_spans(timeseries.lazy_data) == ()
    assert source.request_count == 0

    timepoint = timeseries.timepoint_view(1)

    assert _source_dropped_chunk_spans(timepoint.lazy_data) == (2,)
    assert source.request_count == 0
    metadata = timepoint.properties.model_dump_json()
    assert "dropped_chunk" not in metadata
    assert "chunk_span" not in metadata
    np.testing.assert_array_equal(timepoint.materialize_data(), data[1])
