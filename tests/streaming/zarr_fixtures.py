"""Deterministic tiny OME-Zarr and native Zarr store builders for streaming tests.

All stores are generated inside tests with fixed small arrays and explicit
chunk/shard grids; no binary fixtures are committed.
"""

from pathlib import Path

import numpy as np
import zarr
from clearscale import ChildRef, Multiscale, OmeZarrGroup, Scale
from clearscale.ome_zarr import ImageLabel, LabelEntry, MultiscaleProperties


def zarr_format_for(version: str) -> int:
    return 2 if version == "0.4" else 3


def _open_root(path: Path, version: str, mode: str):
    if mode == "w":
        return zarr.open_group(
            store=str(path), mode="w", zarr_format=zarr_format_for(version)
        )
    return zarr.open_group(store=str(path), mode="a")


def _require_group(root: zarr.Group, key: str | None) -> zarr.Group:
    group = root
    for part in str(key).strip("/").split("/") if key else []:
        if not part:
            continue
        if part in group:
            node = group[part]
            if not isinstance(node, zarr.Group):
                raise ValueError(f"'{part}' is not a Zarr group")
            group = node
        else:
            group = group.require_group(part)
    return group


def _scale(
    layout: str,
    data: np.ndarray,
    pixel_size,
    unit,
) -> Scale:
    return Scale.from_lists(
        keys=layout.lower(),
        shape=tuple(data.shape),
        pixel_size=pixel_size,
        unit=unit,
    )


def _create_array(
    group: zarr.Group,
    name: str,
    data: np.ndarray,
    *,
    chunks=None,
    shards=None,
    dimension_names=None,
):
    kwargs = {"data": np.asarray(data)}
    if chunks is not None:
        kwargs["chunks"] = tuple(int(size) for size in chunks)
    if shards is not None:
        kwargs["shards"] = tuple(int(size) for size in shards)
    if dimension_names is not None:
        kwargs["dimension_names"] = tuple(dimension_names)
    return group.create_array(name=name, **kwargs)


def write_ome_zarr_image(
    path: Path,
    data: np.ndarray,
    *,
    layout: str = "zyx",
    version: str = "0.5",
    pixel_size=None,
    unit=None,
    chunks=None,
    shards=None,
    key: str | None = None,
    metadata: dict | None = None,
    name: str | None = None,
    mode: str = "w",
    dimension_names=None,
):
    """Write a single-scale OME-Zarr image group."""
    data = np.asarray(data)
    root = _open_root(path, version, mode)
    image_group = _require_group(root, key)
    _create_array(
        image_group,
        "s0",
        data,
        chunks=chunks,
        shards=shards,
        dimension_names=dimension_names,
    )
    scale = _scale(layout, data, pixel_size, unit)
    properties = MultiscaleProperties(
        name=name or "",
        metadata=dict(metadata or {}),
    )
    multiscale = Multiscale({"s0": scale}, ome=properties)
    image_group.attrs.update(
        OmeZarrGroup.from_single(multiscale).to_attrs(version=version)
    )
    return path


def write_ome_zarr_pyramid(
    path: Path,
    levels: list[np.ndarray],
    *,
    layout: str = "zyx",
    version: str = "0.5",
    pixel_size=None,
    unit=None,
    chunks=None,
    shards=None,
    key: str | None = None,
    metadata: dict | None = None,
):
    """Write an OME-Zarr image group with multiple multiscale levels.

    ``levels`` are ordered base first (s0, s1, ...).  Explicit chunks/shard
    grids may be a single tuple or one tuple per level.
    """
    root = _open_root(path, version, "w")
    image_group = _require_group(root, key)
    level_keys = []
    scales = {}
    for index, level_data in enumerate(levels):
        level_data = np.asarray(level_data)
        level_key = f"s{index}"
        level_keys.append(level_key)
        level_chunks = (
            chunks[index]
            if isinstance(chunks, list)
            and chunks
            and isinstance(chunks[0], (tuple, list))
            else chunks
        )
        level_shards = (
            shards[index]
            if isinstance(shards, list)
            and shards
            and isinstance(shards[0], (tuple, list))
            else shards
        )
        _create_array(
            image_group,
            level_key,
            level_data,
            chunks=level_chunks,
            shards=level_shards,
        )
        # Pyramid levels share axis names and scale geometry metadata; only the
        # base level's pixel size is used by PanSeg.
        scales[level_key] = _scale(layout, level_data, pixel_size, unit)
    multiscale = Multiscale(
        scales,
        ome=MultiscaleProperties(metadata=dict(metadata or {})),
    )
    image_group.attrs.update(
        OmeZarrGroup.from_single(multiscale).to_attrs(version=version)
    )
    return path


def write_ome_zarr_label(
    path: Path,
    data: np.ndarray,
    *,
    label_name: str = "segmentation",
    parent_key: str | None = "raw",
    layout: str = "zyx",
    version: str = "0.5",
    pixel_size=None,
    unit=None,
    chunks=None,
    shards=None,
    label_source: str = "../..",
    label_entries: dict[int, LabelEntry] | None = None,
    metadata: dict | None = None,
):
    """Write an OME-Zarr label image below ``<parent_key>/labels/``."""
    data = np.asarray(data)
    if path.exists():
        root = zarr.open_group(store=str(path), mode="a")
    else:
        root = _open_root(path, version, "w")
    parent = _require_group(root, parent_key)
    labels_group = parent.require_group("labels")

    attrs = dict(labels_group.attrs)
    meta = attrs.get("ome") if isinstance(attrs.get("ome"), dict) else attrs
    names = [str(value) for value in meta.get("labels", [])]
    if label_name not in names:
        names.append(label_name)
    labels_group.attrs.update(
        OmeZarrGroup(
            children=tuple(ChildRef.from_string(name, "label") for name in names)
        ).to_attrs(version=version)
    )

    label_group = labels_group.require_group(label_name)
    _create_array(label_group, "s0", data, chunks=chunks, shards=shards)
    multiscale = Multiscale(
        {"s0": _scale(layout, data, pixel_size, unit)},
        ome=MultiscaleProperties(
            image_label=ImageLabel(
                source=label_source,
                labels=dict(label_entries or {}),
            ),
            metadata=dict(metadata or {}),
        ),
    )
    label_group.attrs.update(
        OmeZarrGroup.from_single(multiscale).to_attrs(version=version)
    )
    return path


def write_native_zarr(
    path: Path,
    data: np.ndarray,
    *,
    key: str = "raw",
    chunks=None,
    axis_order: str | None = "ZYX",
    voxel_size=(0.5, 0.25, 0.25),
    t_spacing: float | None = None,
    t_spacing_unit: str = "s",
    zarr_format: int = 3,
):
    """Write a legacy PanSeg-native Zarr dataset with dataset attributes."""
    data = np.asarray(data)
    root = zarr.open_group(store=str(path), mode="w", zarr_format=zarr_format)
    group = _require_group(root, key.rsplit("/", 1)[0] if "/" in key else "")
    name = key.rsplit("/", 1)[-1]
    array = _create_array(group, name, data, chunks=chunks)
    if axis_order is not None:
        array.attrs["axis_order"] = axis_order
    if voxel_size is not None:
        array.attrs["element_size_um"] = voxel_size
    if t_spacing is not None:
        array.attrs["t_spacing"] = t_spacing
        array.attrs["t_spacing_unit"] = t_spacing_unit
    return path
