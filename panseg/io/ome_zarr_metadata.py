"""Shared OME-NGFF metadata rules for eager and streaming export.

Both ``create_ome_zarr`` (eager) and the streaming OME-Zarr writer build their
metadata through these helpers.  Keeping one implementation guarantees that
logical layout, label container registration, source links, calibration,
timing, and required NGFF 0.5 axis names agree regardless of the export path.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from clearscale import ChildRef, GroupKind, Multiscale, OmeZarrGroup, Scale
from clearscale.ome_zarr import ImageLabel, MultiscaleProperties

from panseg.io.voxelsize import VoxelSize

OME_ZARR_DEFAULT_VERSION = "0.5"
OME_ZARR_STREAMING_VERSION = "0.5"

# NGFF axis names in canonical order (t, c, z, y, x).
_NGFF_AXIS_ORDER = "tczyx"
_NGFF_AXES = frozenset(_NGFF_AXIS_ORDER)

# PanSeg time units (see panseg.core.image TIME_UNIT_CHOICES) to NGFF axis
# unit names, used on export.
_PANSEG_TIME_UNITS_TO_NGFF = {
    "us": "microsecond",
    "\u00b5s": "microsecond",
    "\u03bcs": "microsecond",
    "ms": "millisecond",
    "s": "second",
    "sec": "second",
    "second": "second",
    "seconds": "second",
    "min": "minute",
    "minute": "minute",
    "minutes": "minute",
    "h": "hour",
    "hr": "hour",
    "hour": "hour",
    "hours": "hour",
    "d": "day",
    "day": "day",
    "days": "day",
}


def validate_ome_zarr_export_key(key: str | None) -> str:
    """Validate and normalize the image-group key of an OME-Zarr export."""
    if key is None or not str(key).strip("/"):
        raise ValueError("Key is required for zarr format")
    return str(key).strip("/")


def validate_ome_zarr_label_dtype(
    dtype: np.dtype | str, label_name: str | None
) -> None:
    """Refuse non-integer dtypes for label images."""
    if label_name is not None and not np.issubdtype(np.dtype(dtype), np.integer):
        raise ValueError(
            f"Label image '{label_name}' must have an integer dtype, got {np.dtype(dtype)}."
        )


def normalize_ome_zarr_axis_order(axis_order: str | None, shape: Sequence[int]) -> str:
    """Validate an export layout and return canonical lowercase NGFF axes."""
    if axis_order is None:
        raise ValueError("Axis order is required to write OME-Zarr metadata.")
    axes = str(axis_order).lower()
    if (
        len(axes) != len(shape)
        or not set(axes) <= _NGFF_AXES
        or len(set(axes)) != len(axes)
        or axes != "".join(axis for axis in _NGFF_AXIS_ORDER if axis in set(axes))
    ):
        raise ValueError(
            f"Axis order '{axis_order}' with {len(shape)} axes is not a "
            f"valid OME-Zarr layout (a subset of tczyx in canonical order, "
            f"without repeats)."
        )
    return axes


def ome_zarr_dimension_names(
    axes: str, *, version: str = OME_ZARR_DEFAULT_VERSION
) -> tuple[str, ...] | None:
    """Required NGFF 0.5 array dimension names for validated lowercase axes.

    Zarr format 2 (used for NGFF 0.4) has no array dimension-name metadata.
    """
    if version == "0.4":
        return None
    return tuple(axes)


def _build_scale(
    axes: str,
    shape: Sequence[int],
    voxel_size: VoxelSize | None,
    t_spacing: float | None,
    t_spacing_unit: str,
) -> Scale:
    pixel_size = []
    units = []
    for axis in axes:
        if axis == "t":
            # An unknown spacing is written as a unitless scale of 1, which
            # reads back as (None, "s").
            known = t_spacing is not None
            pixel_size.append(float(t_spacing) if known else 1.0)
            units.append(
                _PANSEG_TIME_UNITS_TO_NGFF.get(
                    str(t_spacing_unit).lower(), str(t_spacing_unit)
                )
                if known
                else ""
            )
        elif axis == "c":
            pixel_size.append(1.0)
            units.append("")
        elif voxel_size is not None and voxel_size.voxels_size is not None:
            pixel_size.append(
                {"z": voxel_size.z, "y": voxel_size.y, "x": voxel_size.x}[axis]
            )
            units.append("micrometer")
        else:
            pixel_size.append(1.0)
            units.append("")
    return Scale.from_lists(
        keys=axes, shape=tuple(shape), pixel_size=pixel_size, unit=units
    )


def build_ome_zarr_image_metadata(
    axis_order: str,
    shape: Sequence[int],
    voxel_size: VoxelSize | None,
    t_spacing: float | None,
    t_spacing_unit: str,
    *,
    label_name: str | None = None,
    version: str = OME_ZARR_DEFAULT_VERSION,
) -> dict[str, Any]:
    """Build the NGFF group attributes for an image or label image group.

    ``axis_order`` is the already validated canonical lowercase layout.  Label
    images carry the NGFF ``image-label`` source link to the parent image
    group; images carry only multiscale metadata.
    """
    scale = _build_scale(axis_order, shape, voxel_size, t_spacing, t_spacing_unit)
    if label_name is not None:
        multiscale = Multiscale(
            {"s0": scale},
            ome=MultiscaleProperties(image_label=ImageLabel(source="../..")),
        )
    else:
        multiscale = Multiscale.from_single(scale, scale_key="s0")
    return OmeZarrGroup.from_single(multiscale).to_attrs(version=version)


def build_ome_zarr_labels_metadata(
    label_names: Iterable[str],
    *,
    version: str = OME_ZARR_DEFAULT_VERSION,
) -> dict[str, Any]:
    """Build the NGFF labels-container attributes registering ``label_names``."""
    unique_names = list(dict.fromkeys(str(name) for name in label_names))
    children = tuple(ChildRef.from_string(name, "label") for name in unique_names)
    return OmeZarrGroup(
        kind=GroupKind.LABELS,
        children=children,
    ).to_attrs(version=version)


__all__ = [
    "OME_ZARR_DEFAULT_VERSION",
    "OME_ZARR_STREAMING_VERSION",
    "build_ome_zarr_image_metadata",
    "build_ome_zarr_labels_metadata",
    "normalize_ome_zarr_axis_order",
    "ome_zarr_dimension_names",
    "validate_ome_zarr_export_key",
    "validate_ome_zarr_label_dtype",
]
