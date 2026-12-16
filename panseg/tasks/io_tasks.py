from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

import numpy as np

from panseg.core.image import (
    _DEFAULT_IMAGE_NAME,
    PanSegImage,
    SemanticType,
    import_image,
    merge_compatibility_error,
    plan_streaming_export,
    plan_streaming_import,
    save_image,
)
from panseg.core.streaming import (
    StreamingCapability,
    StreamingUnsupportedError,
    WorkingSet,
    max_chunk_bytes,
)
from panseg.io.io import natural_sort_key
from panseg.tasks import task_tracker
from panseg.tasks.workflow_handler import RunTimeInputSchema, Task_message


def _check_import_streaming(kwargs: Mapping[str, Any]):
    return plan_streaming_import(
        kwargs["input_path"],
        key=kwargs.get("key"),
        stack_layout=kwargs["stack_layout"],
        task_name="import_image_task",
    )


def _check_export_streaming(kwargs: Mapping[str, Any]):
    return plan_streaming_export(
        kwargs["image"],
        kwargs["export_directory"],
        kwargs["name_pattern"],
        key=kwargs.get("key"),
        scale_to_origin=kwargs["scale_to_origin"],
        export_format=kwargs["export_format"],
        data_type=kwargs["data_type"],
        export_mesh=kwargs.get("export_mesh"),
        close_mesh=kwargs.get("close_mesh", False),
        overwrite=kwargs.get("overwrite", False),
        task_name="export_image_task",
    )


@task_tracker(
    is_root=True,
    stack_level=True,
    streaming=StreamingCapability(check=_check_import_streaming),
    list_inputs={
        "input_path": RunTimeInputSchema(
            description=(
                "Path to a file (a .zarr store counts as a file), a directory "
                "of files (one job per file), a directory of subdirectories "
                "(one job per subdirectory, the "
                "files stacked as one time series), or a list of paths "
                "(stacked as one time series)."
            ),
            required=True,
            is_input_file=True,
        ),
    },
)
def import_image_task(
    input_path: Path | list[Path],
    semantic_type: str,
    stack_layout: str,
    image_name: str | None = None,
    key: str | None = None,
) -> PanSegImage | list[PanSegImage] | Task_message:
    """
    Task wrapper creating a PanSegImage object from an image file.

    A list of paths (multi-file import) is stacked as one time series, in
    alphanumeric filename order: each file is one timepoint and the stack
    layout applies spatially to every file.

    Args:
        input_path (Path | list[Path]): path to the image file, or a
            selection of paths to stack as one time series
        semantic_type (str): semantic type of the image (raw, segmentation, prediction)
        stack_layout (str): stack layout of the image
            (any of the letters tczyx), optionally followed by a slice to
            truncate before importing, e.g. "TYXC[:3,:,:,:]".
            For multi-file imports a time-axis slice selects members from the
            natural filename order before any file is opened, and spatial
            slices apply to every selected member.
        image_name (str): name of the image, if None the name will be the
            same as the file name.
        key (str | None): key for the image (used only for h5 and zarr formats)
    """

    if image_name is None:
        if isinstance(input_path, Path):
            image_name = input_path.stem
        elif input_path:
            if len(input_path) == 1:
                image_name = min(input_path, key=natural_sort_key).stem
            else:
                # Let the sequence import resolve the default name from the
                # first selected member after any T-axis selection, matching
                # direct import_image behavior.
                image_name = _DEFAULT_IMAGE_NAME
        else:
            # a placeholder name: import_image rejects the empty selection
            image_name = "image"

    return import_image(
        path=input_path,
        key=key,
        image_name=image_name,
        semantic_type=semantic_type,
        stack_layout=stack_layout,
    )


@task_tracker(
    is_leaf=True,
    stack_level=True,
    streaming=StreamingCapability(check=_check_export_streaming),
    list_inputs={
        "export_directory": RunTimeInputSchema(
            description="Output directory path where the image will be saved",
            required=True,
        ),
        "name_pattern": RunTimeInputSchema(
            description=(
                "Output file name pattern. Use placeholder {image_name} for "
                "the napari layer name or {file_name} for the input file name"
            ),
            required=False,
        ),
    },
)
def export_image_task(
    image: PanSegImage,
    export_directory: Path,
    name_pattern: str = "{file_name}_export",
    key: str | None = None,
    scale_to_origin: bool = True,
    export_format: str = "tiff",
    data_type: str = "uint16",
    export_mesh: Optional[str] = None,
    close_mesh: bool = False,
    overwrite: bool = False,
) -> None:
    """
    Task wrapper for saving an PanSegImage object to disk.

    Args:
        image (PanSegImage): input image to be saved to disk
        export_directory (Path): output directory path where the image will be saved
        name_pattern (str): output file name pattern, can contain the {image_name} or {file_name} tokens
            to be replaced in the final file name.
        key (str | None): key for the image (used only for h5 and ome.zarr formats).
        scale_to_origin (bool): scale the voxel size to the original one
        export_format (str): file format (tiff, h5, ome.zarr)
        data_type (str): data type to save the image.
        overwrite (bool): replace an OME-Zarr image or label already present
            at the target key (ome.zarr only).
    """
    save_image(
        image=image,
        export_directory=export_directory,
        name_pattern=name_pattern,
        key=key,
        scale_to_origin=scale_to_origin,
        export_format=export_format,
        data_type=data_type,
        export_mesh=export_mesh,
        close_mesh=close_mesh,
        overwrite=overwrite,
    )
    return None


def _merge_channel_free_shape(image: PanSegImage) -> tuple[int, ...]:
    channel_axis = image.channel_axis
    if channel_axis is None:
        return tuple(image.shape)
    return tuple(
        extent for index, extent in enumerate(image.shape) if index != channel_axis
    )


def _check_merge_streaming(kwargs: Mapping[str, Any]):
    images = [kwargs[key] for key in sorted(kwargs.keys())]
    if not images:
        raise StreamingUnsupportedError(
            "merge_channels_task", "merge_channels_task needs at least one image"
        )
    for key in sorted(kwargs.keys()):
        if not isinstance(kwargs[key], PanSegImage):
            raise StreamingUnsupportedError(
                "merge_channels_task",
                f"input {key!r} is not a PanSegImage",
            )
    if len(images) == 1:
        # A one-input merge is just a metadata-only derive_new of the same
        # lazy data: no pixels are decoded or copied.
        return WorkingSet(unit_name="metadata-only single-image merge")
    first = images[0]
    first_shape = _merge_channel_free_shape(first)
    for image in images[1:]:
        compatibility_error = merge_compatibility_error(first, image)
        if compatibility_error is not None:
            raise StreamingUnsupportedError("merge_channels_task", compatibility_error)
        if _merge_channel_free_shape(image) != first_shape:
            raise StreamingUnsupportedError(
                "merge_channels_task",
                "Images can't be merged, input shapes differ outside the "
                f"channel axis: {first_shape} and {_merge_channel_free_shape(image)}",
            )
    if first.semantic_type == SemanticType.SEGMENTATION:
        raise StreamingUnsupportedError(
            "merge_channels_task",
            "Label images should not have channel axis",
        )
    decoded_input = 0
    max_voxels = 0
    input_dtypes = []
    for image in images:
        data = image.lazy_data
        try:
            chunk_bytes = max_chunk_bytes(data)
        except (TypeError, ValueError) as error:
            raise StreamingUnsupportedError(
                "merge_channels_task",
                f"cannot estimate lazy chunk working set: {error}",
            ) from error
        dtype = np.dtype(data.dtype)
        input_dtypes.append(dtype)
        decoded_input = max(decoded_input, chunk_bytes)
        if dtype.itemsize > 0:
            max_voxels = max(max_voxels, chunk_bytes // dtype.itemsize)
    output_dtype = np.result_type(*input_dtypes)
    output_bytes = max(decoded_input, max_voxels * output_dtype.itemsize)
    return WorkingSet(
        unit_name="one merged channel chunk",
        decoded_input=decoded_input,
        output_buffers=output_bytes,
    )


@task_tracker(
    stack_level=True,
    streaming=StreamingCapability(check=_check_merge_streaming),
)
def merge_channels_task(**kwargs) -> PanSegImage:
    """Merge an arbitrary number of PanSegImages

    Pass each image as a named argument.
    The images get sorted according to the key
    """
    images: list[PanSegImage] = [kwargs[k] for k in sorted(kwargs.keys())]
    image = images[0].derive_new(images[0].lazy_data, images[0].name + "_merged")
    for im in images[1:]:
        image = image.merge_with(im)
    return image
