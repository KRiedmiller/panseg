"""Streaming GASP for ``YX`` and ``ZYX`` images.

The eager :func:`panseg.functionals.segmentation.segmentation.gasp` path is
kept unchanged.  This module implements the bounded streaming path selected by
the shared task dispatch contract:

* pass 0 scans the materialized superpixel layer to determine the node range
  ``max_label + 1`` and checks it against the shared host-memory budget before
  dense node arrays or graph structures are allocated;
* pass 1 sweeps planes in increasing Z, adding within-plane ``+X``/``+Y``
  edges and cross-plane ``+Z`` edges (using the lower-plane boundary value)
  per plane/interface, skipping self-edges and edges touching ``-1``,
  deduplicating packed endpoint pairs, accumulating sums and counts in
  float64, sorting lexicographically by ``(u, v)`` and casting edge means to
  float32;
* the existing ELF ``run_GASP`` entry point solves the accumulated graph with
  the same linkage/run parameters as eager GASP;
* pass 2 maps superpixel planes through the per-timepoint projection lookup
  table into a private seekable staging file, which is only published as a
  lazy output after the whole timepoint succeeded.  Each timepoint owns its
  lookup and staging; staging lifetime is tied explicitly to the lazy result
  through a runtime-only ``ResourceOwner``/``ResourceLease`` (never serialized)
  with explicit release/cancel, automatic cleanup after all planes were
  consumed or on failure/cancellation, and a lease finalizer fallback for a
  dropped lazy output.

Source contract and sequencing
------------------------------

Streaming GASP accepts NumPy arrays and Dask arrays whose graph is purely
materialized: either an explicit seekable-source marker (HDF5/Zarr region
readers and staged outputs set ``_panseg_seekable_source``; reader functions
can carry ``__panseg_seekable_reader__``), known reader functions (the HDF5
and Zarr region readers and ticket-25's staged plane reader), or plain
NumPy-backed blocks combined only by structural slicing/stacking/concatenation
tasks.  Any other dependency-free delayed closure, such as
``da.from_delayed(delayed(lambda: recompute()))``, is refused metadata-only
before reads because it would recompute upstream work per plane.  Arbitrary
custom Dask readers must opt in through the explicit marker protocol; derived
blockwise/reduction expressions and rechunk/rechunk_merge layers (which can
change source block granularity behind a plane-aligned final chunk grid) are
always refused.  Every accepted leaf reader task's selection arguments are
also checked for the bounding region so a coarse reader block cannot hide
behind a smaller declared Dask block.  For the explicit reference workflow,
marked lazy streaming U-Net prediction outputs are additionally accepted as
boundary probability maps and staged once into a private seekable boundary
file during the solve (then deleted), so upstream prediction work is not
recomputed for every plane read.

Sources must additionally provide one bounded XY chunk per plane: for 3D,
chunk extent 1 along every Z chunk (and along T at task dispatch for a
timeseries) and a single chunk spanning Y and X; for 2D a single YX chunk.
Coarse multi-plane chunks are refused structurally before any read because
Dask would materialize the whole intersecting chunk per plane.  Format
readers attach their physical storage chunk/shard shape so coarse HDF5 or
Zarr storage chunks are refused just like coarse Dask chunks even when the
lazy read chunks were overridden to plane-aligned slices.

Timepoints are sequenced explicitly: for each timepoint the planes are read
through a serialized plane-read/barrier chain, and the next timepoint's solve
task depends on the previous timepoint's last plane barrier.  Before a
timepoint solve creates staging, any still-active retained staging from
another timepoint state in the same run group is unlinked and marked
exhausted.  Thus at solve start all previous-timepoint planes have been read,
the previous staging file is removed before the next file is created, and at
most one staging file is live per run even when repeated reads retained an
earlier timepoint's file; computing all timepoints or reading them lazily in
order stays bounded.  An exhausted prior timepoint still refuses direct reads
as already consumed/exhausted and, for sequential results, can be re-solved by
a later separate compute (which in turn supersedes other live staging in the
same run); a composite result refuses re-solve after its task-private
superpixel store was released.  A failed timepoint aborts only staging states
registered in the same timepoint-run group; concurrent independent runs keep
their handles and never read zeros from an aborted stage.

Post-minsize filtering and component fill:

* :func:`accumulate_streaming_gasp_rag` always returns per-superpixel pixel
  counts and, with ``collect_bboxes=True``, per-superpixel half-open bounding
  boxes (:attr:`GaspRagFeatures.bbox_lower` / ``bbox_upper``) plus the
  background pixel bounding box;
* :func:`build_gasp_projection_lut` and :func:`project_superpixel_plane` are
  the shared node-label projection helpers; clusters below the threshold are
  zeroed during projection and post-minsize output uses ``uint32`` markers;
* zeroed components are built as a union-find over removed final cluster IDs
  using RAG edges with both endpoints removed; each component's pixels are the
  union of its superpixels and its bounding box is the union of their boxes;
* :func:`gasp_component_working_set` and
  :func:`check_gasp_component_bounding_box` check a component bounding box
  against the shared budget before reading or allocating it.  A fitting box is
  filled by seeded watershed on the box plus one-voxel halo; an oversized box
  falls back to bounded checkerboard Z-slabs (or 2D blocks) with one-plane /
  one-voxel halo and bounded retries before refusing.

No full-volume affinity copies, eager fallback, graph spill or automatic disk
caching of the image are used.  Task-private staging of the projected output
is explicitly required by the streaming GASP contract.
"""

from __future__ import annotations

import logging
import math
import os
import tempfile
import threading
import warnings
import weakref
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bioimage_cpp as bic  # type: ignore[import-not-found]
import dask  # type: ignore[import-not-found]
import dask.array as da  # type: ignore[import-not-found]
import numpy as np
from elf.segmentation import run_GASP  # type: ignore[import-not-found]

from panseg.core.lifetime import ResourceLease, ResourceOwner
from panseg.core.runtime_resources import collect_attached_runtime_resources
from panseg.core.streaming import (
    StreamingUnsupportedError,
    WorkingSet,
    check_working_set,
    execution_mode,
    host_memory_budget,
    is_streaming,
    is_streaming_unet_output,
    max_chunk_bytes,
    remaining_host_memory,
)

logger = logging.getLogger(__name__)

# Conservative host-memory working-unit cost model for streaming GASP.
#
# Calibration evidence is recorded in
# ``tests/streaming/test_gasp_calibration.py`` and the streaming docs:
# deterministic tracemalloc peaks measured ~58 B/voxel for one 512x512 plane's
# edge segmentation scratch (16 periodic labels), ~83 B/voxel for cross-plane
# bounding-box union updates, and ~193 B/edge including the Python
# accumulation dictionaries on all-unique 512x512 labels.  Subprocess
# ``ru_maxrss`` measurements of the ELF/bioimage-cpp graph plus GASP solver on
# 512x512 synthetic graphs (262144 nodes, node-only and 523264 grid edges)
# measured ~150 B/node and ~197 B/edge incremental.  The constants below
# deliberately round those measured peaks up so the shared admission check is
# conservative for graph nodes, edges and the per-plane accumulation scratch
# allocated before the incremental edge cap can trigger.  The per-node bbox
# number covers six int64 values per superpixel when ticket 33 requests
# bounding boxes; the per-plane bbox number covers the extra sort/coordinate
# arrays used to update them.
_GASP_BYTES_PER_NODE = 192
_GASP_BYTES_PER_EDGE = 320
_GASP_BBOX_BYTES_PER_NODE = 48
_GASP_PLANE_BYTES_PER_VOXEL = 128
_GASP_BBOX_PLANE_BYTES_PER_VOXEL = 96

# Ticket 33 component fill runs the seeded watershed on the bounding box plus
# a one-voxel halo.  Reuse the watershed per-voxel working-set estimate
# (threshold/marker/watershed temporaries) conservatively.
_GASP_COMPONENT_FILL_BYTES_PER_VOXEL = 64

# All GASP solves are serialized in this process so independent timepoints (or
# concurrent runs) never hold two graph solves at once; source reads, graph
# construction and pass 2 happen inside one working unit at a time.
_GASP_SOLVE_LOCK = threading.RLock()

_STRUCTURAL_TASK_FUNCTIONS = frozenset(
    {
        "getitem",
        "getter",
        "stack",
        "concatenate",
        "concatenate_shaped",
        "partition",
        "transpose",
        "flip",
        "swapaxes",
    }
)
# Safe metadata-only Dask layer prefixes allowed alongside MaterializedLayer:
# axis views, slicing, and stacking/concatenation preserve source block
# granularity and never recompute upstream work.  Rechunk/rechunk_merge layers
# are deliberately not structural: rechunking a coarse materialized source to
# plane-aligned chunks would still materialize the original coarse source block
# per plane read, so they are refused metadata-only.  Any other layer
# (blockwise arithmetic, reductions, custom delayed map_blocks, ...) is refused.
_STRUCTURAL_LAYER_PREFIXES = frozenset(
    {
        "getitem",
        "getter",
        "stack",
        "concatenate",
        "concatenate_shaped",
        "partition",
        "transpose",
        "flip",
        "swapaxes",
    }
)

# Known dependency-free materialized reader functions.  Ticket-25's staged
# plane reader and the format adapters' region readers are provenance markers;
# arbitrary user delayed closures are never accepted just because they have no
# graph dependencies.
_HDF5_ZARR_READERS = frozenset(
    {
        ("panseg.io.h5", "read_h5_region"),
        ("panseg.io.zarr_streaming", "read_zarr_region"),
    }
)
_KNOWN_MATERIALIZED_READERS = _HDF5_ZARR_READERS | frozenset(
    {
        ("panseg.functionals.segmentation.streaming", "_read_staged_plane_task"),
    }
)


@dataclass(frozen=True)
class GaspRagFeatures:
    """Accumulated streaming GASP graph features for one spatial timepoint.

    ``uv``, ``edge_means``, ``edge_sizes`` and ``mergeable`` match the eager
    ``AccumulatorLongRangeAffs`` graph features (lexicographic ``(u, v)``
    order, float32 means/sizes, all edges mergeable).  ``node_range`` is the
    superpixel node range ``max_label + 1``.  ``pixel_counts`` is indexed by
    superpixel label ID (``-1`` background pixels are not counted).
    ``bbox_lower``/``bbox_upper`` are half-open ``(node_range, spatial_ndim)``
    bounding boxes in spatial axis order (``Z, Y, X`` for 3D, ``Y, X`` for
    2D); absent nodes have zero count and are ignored by consumers.
    """

    uv: np.ndarray
    edge_means: np.ndarray
    edge_sizes: np.ndarray
    mergeable: np.ndarray
    node_range: int
    pixel_counts: np.ndarray
    has_background_label: bool
    background_label: int | None
    shape: tuple[int, ...]
    bbox_lower: np.ndarray | None = None
    bbox_upper: np.ndarray | None = None
    background_bbox_lower: np.ndarray | None = None
    background_bbox_upper: np.ndarray | None = None
    background_adjacent_nodes: np.ndarray | None = None


def gasp_graph_working_set(
    node_range: int,
    edge_count: int,
    *,
    collect_bboxes: bool = False,
    plane_shape: tuple[int, int] | None = None,
) -> WorkingSet:
    """Shared host-memory working unit of a streaming GASP graph.

    ``plane_shape`` adds the per-plane accumulation/update scratch
    (masked labels, packed keys, unique/inverse arrays, edge sums/counts and
    bbox coordinate sorts) allocated before the incremental edge cap can see
    the graph size.  It is accounted in ``task_scratch`` alongside the node
    and edge cost model.
    """
    if isinstance(node_range, bool) or not isinstance(node_range, int):
        raise TypeError("node_range must be an integer")
    if isinstance(edge_count, bool) or not isinstance(edge_count, int):
        raise TypeError("edge_count must be an integer")
    if node_range < 0 or edge_count < 0:
        raise ValueError("node_range and edge_count must be non-negative")
    node_bytes_per_node = _GASP_BYTES_PER_NODE
    if collect_bboxes:
        node_bytes_per_node += _GASP_BBOX_BYTES_PER_NODE
    plane_bytes_per_voxel = _GASP_PLANE_BYTES_PER_VOXEL
    if collect_bboxes:
        plane_bytes_per_voxel += _GASP_BBOX_PLANE_BYTES_PER_VOXEL
    plane_scratch = 0
    if plane_shape is not None:
        if len(plane_shape) != 2:
            raise ValueError(f"plane_shape must be a (Y, X) shape, got {plane_shape!r}")
        y_extent, x_extent = (int(plane_shape[0]), int(plane_shape[1]))
        if y_extent <= 0 or x_extent <= 0:
            raise ValueError(
                f"plane_shape must contain positive extents, got {plane_shape!r}"
            )
        plane_scratch = y_extent * x_extent * plane_bytes_per_voxel
    task_scratch = (
        node_range * node_bytes_per_node
        + edge_count * _GASP_BYTES_PER_EDGE
        + plane_scratch
    )
    return WorkingSet(
        unit_name=(
            "streaming GASP superpixel graph "
            f"(node range {node_range}, edge count {edge_count})"
        ),
        task_scratch=int(task_scratch),
    )


def gasp_component_working_set(
    bounding_box_shape: tuple[int, ...],
    *,
    halo: int = 1,
) -> WorkingSet:
    """Working unit for one ticket-33 component fill bounding box plus halo."""
    if halo < 0:
        raise ValueError("halo must be non-negative")
    shape = tuple(int(size) for size in bounding_box_shape)
    if not shape or any(size <= 0 for size in shape):
        raise ValueError("bounding_box_shape must contain positive extents")
    expanded = tuple(size + 2 * int(halo) for size in shape)
    return WorkingSet(
        unit_name=(
            f"streaming GASP component bounding box {shape} with halo {int(halo)}"
        ),
        task_scratch=int(math.prod(expanded) * _GASP_COMPONENT_FILL_BYTES_PER_VOXEL),
    )


def check_gasp_component_bounding_box(
    bounding_box_shape: tuple[int, ...],
    *,
    halo: int = 1,
    task_name: str = "clustering_segmentation_task",
    streaming_enabled: bool | None = None,
) -> WorkingSet:
    """Check a component bounding box before reading or allocating it.

    This is the ticket-33 seam for the oversized-component refusal: it reports
    the box extents and working-set size against the shared host-memory
    budget and performs no pixel read.
    """
    if streaming_enabled is None:
        streaming_enabled = is_streaming()
    working_set = gasp_component_working_set(bounding_box_shape, halo=halo)
    if streaming_enabled:
        with execution_mode(True):
            check_working_set(
                task_name,
                working_set,
                context="before reading or allocating GASP component bounding box",
            )
    return working_set


_GASP_CHECKERBOARD_RETRY_SLACK = 1


@dataclass(frozen=True)
class _GaspZeroComponent:
    """One zeroed GASP component and its spatial bounding box."""

    component_id: int
    bbox_lower: tuple[int, ...]
    bbox_upper: tuple[int, ...]
    cluster_indices: tuple[int, ...]
    include_background: bool = False


def _cluster_sizes_and_removed(
    lut: np.ndarray,
    features: GaspRagFeatures,
    post_minsize: int,
    *,
    task_name: str,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Derive cluster pixel sizes from superpixel counts and mark removals.

    Returns ``(unique_clusters, cluster_sizes, present_indices,
    present_cluster_indices, node_cluster_index, removed_mask)``.  Label ``0``
    is always treated as an unseeded marker after size filtering, matching the
    seeded watershed's marker semantics in the eager path.
    """
    present_mask = features.pixel_counts > 0
    present_indices = np.flatnonzero(present_mask)
    if present_indices.size == 0:
        raise StreamingUnsupportedError(
            task_name,
            "streaming GASP has no superpixel pixels to size-filter",
        )
    present_labels = np.asarray(lut[present_indices], dtype=np.int64)
    unique_clusters, present_cluster_indices = np.unique(
        present_labels, return_inverse=True
    )
    cluster_sizes = np.zeros(unique_clusters.size, dtype=np.int64)
    np.add.at(
        cluster_sizes,
        present_cluster_indices,
        features.pixel_counts[present_indices].astype(np.int64, copy=False),
    )
    removed_mask = (cluster_sizes < int(post_minsize)) | (unique_clusters == 0)
    node_cluster_index = np.full(features.node_range, -1, dtype=np.int64)
    node_cluster_index[present_indices] = present_cluster_indices
    return (
        unique_clusters,
        cluster_sizes,
        present_indices,
        present_cluster_indices,
        node_cluster_index,
        removed_mask,
    )


def _build_gasp_projection_lut(
    node_labels: np.ndarray,
    features: GaspRagFeatures,
    post_minsize: int = 0,
    *,
    task_name: str = "clustering_segmentation_task",
) -> tuple[np.ndarray, int | None]:
    labels = np.asarray(node_labels)
    node_range = features.node_range
    if labels.shape[0] != node_range:
        raise ValueError(
            f"node labels length {labels.shape[0]} does not match node range "
            f"{node_range}"
        )
    lut = labels.astype(np.int64, copy=True)
    background_value: int | None = None
    if features.has_background_label:
        present = features.pixel_counts > 0
        if np.any(present):
            present_labels = lut[present]
            zero_present = bool(np.any(present_labels == 0))
            max_present_label = int(np.max(present_labels))
        else:  # pragma: no cover - pass 0 refuses background-only labels
            zero_present = False
            max_present_label = int(np.max(lut)) if lut.size else 0
        if zero_present:
            remapped = max_present_label + 1
            warnings.warn(f"Zero segment remapped to {remapped} in final segmentation")
            lut = np.where(lut == 0, remapped, lut).astype(np.int64, copy=False)
        background_value = 0
    if post_minsize > 0:
        (
            unique_clusters,
            _cluster_sizes,
            _present_indices,
            _present_cluster_indices,
            _node_cluster_index,
            removed_mask,
        ) = _cluster_sizes_and_removed(lut, features, post_minsize, task_name=task_name)
        if not np.any(~removed_mask):
            raise StreamingUnsupportedError(
                task_name,
                f"no GASP cluster survives post_minsize={int(post_minsize)}; "
                "streaming GASP does not reproduce eager's unseeded minima "
                "fallback",
            )
        removed_labels = unique_clusters[removed_mask]
        if removed_labels.size:
            removed_nodes = np.isin(lut, removed_labels)
            lut = lut.copy()
            lut[removed_nodes] = 0
    return lut, background_value


def _reader_identity(func: Any) -> tuple[Any, Any]:
    raw = getattr(func, "__func__", func)
    module = getattr(raw, "__module__", None)
    qualname = getattr(raw, "__qualname__", None) or getattr(raw, "__name__", None)
    return module, qualname


def _is_hdf5_or_zarr_reader(func: Any) -> bool:
    """True for known HDF5/Zarr region-reader tasks with physical storage."""
    return _reader_identity(func) in _HDF5_ZARR_READERS


def _is_known_materialized_reader(func: Any) -> bool:
    raw = getattr(func, "__func__", func)
    if getattr(raw, "__panseg_seekable_reader__", None):
        return True
    return _reader_identity(raw) in _KNOWN_MATERIALIZED_READERS


def _looks_like_region_selection(value: Any) -> bool:
    if not isinstance(value, (tuple, list)) or len(value) < 1:
        return False
    if not any(isinstance(entry, slice) for entry in value):
        return False
    return all(
        isinstance(entry, (slice, int, np.integer)) and not isinstance(entry, bool)
        for entry in value
    )


def _find_region_selection(value: Any) -> tuple[Any, ...] | None:
    """Find a region selection tuple in task args/kwargs, including mappings."""
    if isinstance(value, Mapping):
        for nested_value in value.values():
            nested = _find_region_selection(nested_value)
            if nested is not None:
                return nested
        return None
    if not isinstance(value, (tuple, list)):
        return None
    if _looks_like_region_selection(value):
        return tuple(value)
    for item in value:
        nested = _find_region_selection(item)
        if nested is not None:
            return nested
    return None


def _find_task_region_selection(task: Any) -> tuple[Any, ...] | None:
    """Find a leaf reader's region selection in both task args and kwargs."""
    for attr in ("args", "kwargs"):
        selection = _find_region_selection(getattr(task, attr, None))
        if selection is not None:
            return selection
    return None


def _selection_extent(entry: Any, extent_hint: int | None) -> int | None:
    """Return the number of elements a selection entry reads, if known."""
    if isinstance(entry, (int, np.integer)) and not isinstance(entry, bool):
        return 1
    if not isinstance(entry, slice):
        return None
    if entry.start is None and entry.stop is None and entry.step is None:
        return None if extent_hint is None else int(extent_hint)
    step = 1 if entry.step is None else int(entry.step)
    if step <= 0:
        return None
    if entry.start is None:
        start = 0
    else:
        start = int(entry.start)
    if entry.stop is None:
        if extent_hint is None:
            return None
        stop = int(extent_hint)
    else:
        stop = int(entry.stop)
    if start < 0 or stop < 0:
        return None
    if stop <= start:
        return 0
    return (stop - start + step - 1) // step


def _validate_reader_selection_alignment(
    selection: tuple[Any, ...],
    array_shape: tuple[int, ...],
    plane_shape: tuple[int, int],
    *,
    func_name: str,
    key: Any,
    role: str,
    task_name: str,
) -> None:
    """Reject materialized reader tasks whose own read spans multiple planes.

    Final ``array.chunks`` alone is not enough: slicing a coarse multi-plane
    materialized block (or stacking/concat of such blocks) can produce a
    plane-aligned final chunk grid while each leaf reader task still reads a
    coarse region and materializes several planes per plane read.  Validate
    the actual selection arguments carried by every accepted leaf reader task.
    Short selections are padded with full trailing slices up to the array rank
    before checking the leading and plane axes.
    """
    ndim = len(array_shape)
    entries = list(selection)
    if len(entries) < ndim:
        entries.extend([slice(None)] * (ndim - len(entries)))
    selection = tuple(entries)
    n_entries = len(selection)
    plane_start = max(0, n_entries - 2)
    # Every axis before the trailing YX plane must read at most one plane.
    # Leading slices without an explicit stop bound are unbounded: the outer
    # array shape may have been cropped from a larger leaf read region, and
    # dropped leading axes (for example a timepoint view) keep their original
    # selection entries in the leaf task.
    for axis_index in range(plane_start):
        extent = _selection_extent(selection[axis_index], None)
        if extent is None or extent > 1:
            detail = "unbounded" if extent is None else str(extent)
            raise StreamingUnsupportedError(
                task_name,
                f"{role} is not plane-aligned: materialized reader task "
                f"{func_name!r} for block {key!r} reads a region with extent "
                f"{detail} on leading axis {axis_index} (selection "
                f"{selection!r}); a plane read would materialize multiple "
                "planes/chunks, so rechunked or resliced coarse sources are "
                "refused before any read",
            )
    # Leaf reads must also stay within the plane extent used by admission
    # (cropping a larger source plane cannot hide its full read behind a
    # smaller final chunk grid).
    for offset, axis_index in enumerate(range(plane_start, n_entries)):
        extent = _selection_extent(selection[axis_index], plane_shape[offset])
        if extent is not None and extent > int(plane_shape[offset]):
            raise StreamingUnsupportedError(
                task_name,
                f"{role} is not plane-aligned: materialized reader task "
                f"{func_name!r} for block {key!r} reads a {extent}-voxel plane "
                f"extent on axis {axis_index}, larger than the {role} plane "
                f"extent {plane_shape[offset]} (selection {selection!r}); a "
                "plane read would materialize more than the admitted plane "
                "chunk",
            )


def _resolve_layout_axes(
    array: Any,
    role: str,
    task_name: str,
    layout: str | None,
) -> str:
    if layout is not None:
        axes = str(layout).upper()
        if len(axes) == array.ndim:
            return axes
    if array.ndim == 2:
        return "YX"
    if array.ndim == 3:
        return "ZYX"
    raise StreamingUnsupportedError(
        task_name,
        f"streaming GASP supports only YX and ZYX sources for {role}, "
        f"got shape {tuple(array.shape)}",
    )


def _validate_materialized_source(
    array: Any,
    role: str,
    task_name: str,
) -> None:
    """Metadata-only refusal of lazy sources that recompute upstream work.

    A seekable materialized layer is either an eager NumPy array or a Dask
    array made only of materialized read/structural layers (``from_delayed``
    read blocks, aliases, slicing and concatenation/stacking).  Rechunk and
    rechunk_merge layers are refused: changing the block granularity of a
    materialized source (for example coarse Z=2 blocks rechunked to plane
    aligned Z=1 chunks) would still materialize the original coarse block on
    every plane read.  Dask reduction/blockwise/elementwise layers or tasks
    depending on other lazy computations are also refused before any pixel
    read: slicing a plane out of such a source would recompute the upstream
    work on every plane read.

    Provenance is explicit: a dependency-free delayed reader task is accepted
    only when the array carries the ``_panseg_seekable_source`` contract marker
    or its reader function carries ``__panseg_seekable_reader__`` / is a known
    reader function (HDF5/Zarr region readers, ticket-25 staged plane reader).
    Arbitrary dependency-free delayed closures are refused.  Custom streaming
    readers must opt in through the marker protocol; derived Dask expressions
    are never accepted.  Accepted reader tasks are additionally checked for
    the bounding region recorded in their selection arguments so known HDF5
    and Zarr readers with coarse blocks cannot bypass chunk validation.
    """
    if isinstance(array, np.ndarray):
        return
    if not isinstance(array, da.Array):
        raise StreamingUnsupportedError(
            task_name,
            f"{role} must be a NumPy or Dask array, got {type(array).__name__}",
        )

    from dask.highlevelgraph import MaterializedLayer  # type: ignore[import-not-found]

    layers = getattr(array.dask, "layers", None)
    if layers is None:
        layer_items = [(array.name, array.dask)]
    else:
        layer_items = list(layers.items())
    non_materialized = [
        str(name)
        for name, layer in layer_items
        if not isinstance(layer, MaterializedLayer)
        and str(name).split("-", 1)[0].lower() not in _STRUCTURAL_LAYER_PREFIXES
    ]
    if non_materialized:
        preview = ", ".join(non_materialized[:3])
        raise StreamingUnsupportedError(
            task_name,
            f"{role} is not a seekable materialized plane-aligned source: "
            f"lazy graph layer(s) [{preview}] would recompute upstream work or "
            "change source block/chunk granularity on each plane read "
            "(rechunk/rechunk_merge layers are refused); materialize or stage "
            "the source before streaming GASP",
        )

    try:
        graph = array.__dask_graph__()
        tasks = graph.to_dict() if hasattr(graph, "to_dict") else dict(graph)
    except Exception as error:  # pragma: no cover - defensive graph inspection
        raise StreamingUnsupportedError(
            task_name,
            f"{role} lazy source graph could not be inspected metadata-only: {error}",
        ) from error

    marked_seekable = bool(getattr(array, "_panseg_seekable_source", False))
    plane_shape = tuple(int(size) for size in array.shape[-2:])
    for key, task in tasks.items():
        func = getattr(task, "func", None)
        if func is None:
            continue
        dependencies = getattr(task, "dependencies", None)
        if dependencies:
            func_name = getattr(func, "__name__", type(func).__name__)
            if func_name in _STRUCTURAL_TASK_FUNCTIONS:
                continue
            raise StreamingUnsupportedError(
                task_name,
                f"{role} is not a seekable materialized source: lazy task "
                f"{func_name!r} for block {key!r} depends on upstream work and "
                "would recompute it on each plane read; materialize or stage the "
                "source before streaming GASP",
            )
        func_name = getattr(func, "__name__", type(func).__name__)
        if marked_seekable or _is_known_materialized_reader(func):
            hdf5_zarr_reader = _is_hdf5_or_zarr_reader(func)
            selection = _find_task_region_selection(task)
            if selection is not None:
                _validate_reader_selection_alignment(
                    selection,
                    tuple(int(size) for size in array.shape),
                    plane_shape,
                    func_name=func_name,
                    key=key,
                    role=role,
                    task_name=task_name,
                )
            elif hdf5_zarr_reader:
                raise StreamingUnsupportedError(
                    task_name,
                    f"{role} is not plane-aligned: materialized reader task "
                    f"{func_name!r} for block {key!r} has no extractable region "
                    "selection argument, so its physical read extent cannot be "
                    "verified; refused before any read",
                )
            if hdf5_zarr_reader and not hasattr(array, "_panseg_source_block_shape"):
                raise StreamingUnsupportedError(
                    task_name,
                    f"{role} is not plane-aligned: materialized reader task "
                    f"{func_name!r} for block {key!r} has known HDF5/Zarr "
                    "reader provenance but no source storage block metadata "
                    "marker; the physical storage chunk/shard geometry cannot "
                    "be verified (a direct Dask transpose/flip/stack outside "
                    "core helpers drops runtime metadata markers), so the "
                    "source is refused before any read",
                )
            continue
        raise StreamingUnsupportedError(
            task_name,
            f"{role} is not a seekable materialized plane-aligned source: "
            f"dependency-free delayed reader task {func_name!r} for block "
            f"{key!r} has no seekable-source marker or known reader provenance; "
            "derived delayed closures would recompute upstream work on each "
            "plane read and are refused",
        )


def _validate_source_block_shape(
    array: da.Array,
    axes: str,
    role: str,
    task_name: str,
) -> None:
    """Reject physical storage chunks that are not plane-aligned.

    Format adapters attach the physical read boundary (HDF5 storage chunk or
    Zarr chunk/shard shape) after building the lazy graph.  A reader whose
    Dask blocks were overridden to plane-aligned slices but whose physical
    storage chunk spans multiple planes still decodes the whole storage chunk
    per plane read, so it is refused exactly like a coarse Dask chunk grid.
    """
    if not hasattr(array, "_panseg_source_block_shape"):
        return
    raw_block_shape = getattr(array, "_panseg_source_block_shape")
    if raw_block_shape is None:
        raise StreamingUnsupportedError(
            task_name,
            f"{role} is not plane-aligned: source storage block metadata is "
            "unavailable (mixed or malformed stacked physical chunk metadata), "
            "so the storage chunk/shard geometry cannot be verified",
        )
    try:
        block_shape = tuple(int(size) for size in raw_block_shape)
    except (TypeError, ValueError) as error:
        raise StreamingUnsupportedError(
            task_name,
            f"{role} is not plane-aligned: malformed source storage block "
            f"metadata {raw_block_shape!r}",
        ) from error
    if len(block_shape) != array.ndim:
        raise StreamingUnsupportedError(
            task_name,
            f"{role} is not plane-aligned: source storage block metadata "
            f"{block_shape!r} does not match array rank {array.ndim}",
        )
    for axis_index, axis in enumerate(axes):
        length = block_shape[axis_index]
        if axis in ("Y", "X"):
            # A storage chunk may be padded beyond the dataset extent on Y/X:
            # the array still fits in a single chunk spanning the full plane.
            if length < int(array.shape[axis_index]):
                raise StreamingUnsupportedError(
                    task_name,
                    f"{role} is not plane-aligned: streaming GASP requires one "
                    "source storage chunk spanning the full YX plane, got "
                    f"source storage block shape {block_shape} (required chunk "
                    f"extent at least {array.shape[axis_index]} on axis {axis})",
                )
        elif axis in ("T", "Z"):
            if length != 1:
                raise StreamingUnsupportedError(
                    task_name,
                    f"{role} is not plane-aligned: streaming GASP requires "
                    f"source storage chunk extent 1 along axis {axis} so a "
                    "plane read never decodes multiple planes, got source "
                    f"storage block shape {block_shape} (chunk extent {length} "
                    f"on axis {axis})",
                )
        else:
            raise StreamingUnsupportedError(
                task_name,
                f"streaming GASP does not support axis {axis!r} in {role} "
                f"layout {axes!r}",
            )


def _validate_plane_chunk_alignment(
    array: Any,
    role: str,
    task_name: str,
    *,
    layout: str | None = None,
) -> None:
    """Metadata-only refusal of chunks that materialize more than one plane."""
    if not isinstance(array, da.Array):
        return
    axes = _resolve_layout_axes(array, role, task_name, layout)
    chunks = tuple(tuple(int(length) for length in axis) for axis in array.chunks)
    for axis_index, axis in enumerate(axes):
        axis_chunks = chunks[axis_index]
        if not axis_chunks:
            continue
        if axis in ("Y", "X"):
            if len(axis_chunks) != 1:
                raise StreamingUnsupportedError(
                    task_name,
                    f"{role} is not plane-aligned: streaming GASP requires one "
                    f"chunk spanning the full YX plane, got chunk extents "
                    f"{axis_chunks} on axis {axis} (chunk shape {tuple(array.chunks)})",
                )
        elif axis in ("T", "Z"):
            if any(length != 1 for length in axis_chunks):
                raise StreamingUnsupportedError(
                    task_name,
                    f"{role} is not plane-aligned: streaming GASP requires "
                    f"chunk extent 1 along axis {axis} so a plane read never "
                    f"materializes multiple planes, got chunk extents "
                    f"{axis_chunks} on axis {axis} (chunk shape "
                    f"{tuple(array.chunks)})",
                )
        else:
            raise StreamingUnsupportedError(
                task_name,
                f"streaming GASP does not support axis {axis!r} in {role} "
                f"layout {axes!r}",
            )
    _validate_source_block_shape(array, axes, role, task_name)


def _source_block_decode_bytes(array: Any) -> int:
    """Decoded byte footprint of a source's physical storage chunk/shard.

    Padded storage chunks (for example Zarr chunks larger than the dataset
    plane on Y/X) decode their full chunk extent even though the array fits in
    one chunk, so admission accounts the declared physical block shape rather
    than the visible plane size.
    """
    if not isinstance(array, da.Array):
        return 0
    if not hasattr(array, "_panseg_source_block_shape"):
        return 0
    raw_block_shape = getattr(array, "_panseg_source_block_shape")
    if raw_block_shape is None:
        return 0
    try:
        block_shape = tuple(int(size) for size in raw_block_shape)
    except (TypeError, ValueError):
        return 0
    if len(block_shape) != array.ndim or any(size <= 0 for size in block_shape):
        return 0
    try:
        item_size = int(np.dtype(array.dtype).itemsize)
    except TypeError:
        return 0
    return int(math.prod(block_shape)) * item_size


def _is_stageable_unet_boundary(array: Any) -> bool:
    """True for a lazy streaming U-Net output accepted for one-time staging."""
    return isinstance(array, da.Array) and is_streaming_unet_output(array)


def _validate_stageable_unet_boundary(array: Any, role: str, task_name: str) -> None:
    """Metadata-only shape/dtype/chunk validation of a bounded lazy boundary."""
    if not isinstance(array, da.Array):
        raise StreamingUnsupportedError(
            task_name,
            f"{role} must be a Dask array for streaming U-Net staging, got "
            f"{type(array).__name__}",
        )
    if array.ndim not in (2, 3):
        raise StreamingUnsupportedError(
            task_name,
            f"streaming GASP supports only YX and ZYX planes for {role}, "
            f"got shape {tuple(array.shape)}",
        )
    if any(int(size) <= 0 for size in array.shape):
        raise StreamingUnsupportedError(
            task_name,
            f"{role} shape {tuple(array.shape)} must have positive extents",
        )
    if np.dtype(array.dtype).kind not in "biufc":
        raise StreamingUnsupportedError(
            task_name,
            f"{role} has unsupported dtype {array.dtype}; numeric image "
            "dtypes are required",
        )
    try:
        max_chunk_bytes(array)
    except (TypeError, ValueError) as error:
        raise StreamingUnsupportedError(
            task_name,
            f"cannot estimate the bounded block working set of the lazy "
            f"{role}: {error}",
        ) from error


def _stageable_boundary_bytes(array: Any, task_name: str) -> int:
    if not _is_stageable_unet_boundary(array):
        return 0
    _validate_stageable_unet_boundary(array, "boundary probability map", task_name)
    try:
        return int(max_chunk_bytes(array))
    except (TypeError, ValueError) as error:  # pragma: no cover - validated above
        raise StreamingUnsupportedError(task_name, str(error)) from error


def _copy_lazy_blocks_to_memmap(
    array: da.Array, memmap: np.memmap, task_name: str
) -> None:
    """Materialize one bounded lazy block at a time into a private memmap."""
    delayed_blocks = array.to_delayed()
    axis_bounds = []
    for axis_chunks in array.chunks:
        bounds = []
        start = 0
        for length in axis_chunks:
            stop = start + int(length)
            bounds.append((start, stop))
            start = stop
        axis_bounds.append(bounds)
    for block_index in np.ndindex(delayed_blocks.shape):
        block = np.asarray(
            delayed_blocks[block_index].compute(scheduler="single-threaded")
        )
        bounds = [axis_bounds[axis][index] for axis, index in enumerate(block_index)]
        slices = tuple(slice(start, stop) for start, stop in bounds)
        expected_shape = tuple(stop - start for start, stop in bounds)
        if block.shape != expected_shape:
            raise StreamingUnsupportedError(
                task_name,
                f"lazy boundary block shape {block.shape} does not match its "
                f"planned region {expected_shape}",
            )
        memmap[slices] = block
    memmap.flush()


@contextmanager
def _active_boundary_source(boundary_source: "_PlaneSource", task_name: str):
    """Stage a marked lazy boundary once, then expose a seekable plane source."""
    if not getattr(boundary_source, "stageable_lazy", False):
        yield boundary_source
        return
    fd, path_string = tempfile.mkstemp(
        prefix="panseg-gasp-boundary-", suffix=".staging"
    )
    os.close(fd)
    path = Path(path_string)
    memmap = None
    try:
        memmap = np.memmap(
            path,
            mode="w+",
            dtype=boundary_source.array.dtype,
            shape=boundary_source.shape,
        )
        _copy_lazy_blocks_to_memmap(boundary_source.array, memmap, task_name)
        staged = _PlaneSource(
            memmap,
            "boundary probability map",
            task_name,
            validate=True,
        )
        yield staged
    finally:
        if memmap is not None:
            mmap_handle = getattr(memmap, "_mmap", None)
            if mmap_handle is not None:
                try:
                    mmap_handle.close()
                except Exception:  # pragma: no cover - best-effort cleanup
                    pass
            del memmap
        _unlink_staging_path(path)


class _PlaneSource:
    """Plain wrapper around a materialized plane source for delayed tasks.

    Dask must not traverse this wrapper when building a delayed task, or the
    scheduler would materialize the whole array as a dependency before the
    task's own bounded plane read runs.  A plain class (not a dataclass)
    prevents collection traversal; pixel access stays explicit in
    :meth:`read_plane`.
    """

    def __init__(
        self,
        array: Any,
        role: str,
        task_name: str,
        *,
        validate: bool = True,
    ):
        self.stageable_lazy = bool(
            role == "boundary probability map" and _is_stageable_unet_boundary(array)
        )
        if validate:
            if self.stageable_lazy:
                _validate_stageable_unet_boundary(array, role, task_name)
            else:
                _validate_materialized_source(array, role, task_name)
        if not isinstance(array, (np.ndarray, da.Array)):
            raise StreamingUnsupportedError(
                task_name,
                f"{role} must be a NumPy or Dask array, got {type(array).__name__}",
            )
        if array.ndim not in (2, 3):
            raise StreamingUnsupportedError(
                task_name,
                f"streaming GASP supports only YX and ZYX planes for {role}, "
                f"got shape {tuple(array.shape)}",
            )
        if not self.stageable_lazy:
            _validate_plane_chunk_alignment(
                array,
                role,
                task_name,
                layout="YX" if array.ndim == 2 else "ZYX",
            )
        self.array = array
        self.role = role
        self.task_name = task_name
        self.ndim = int(array.ndim)
        self.shape = tuple(int(size) for size in array.shape)
        self.decoded_source_bytes = _source_block_decode_bytes(array)
        if self.stageable_lazy:
            self.decoded_source_bytes = int(max_chunk_bytes(array))

    def __dask_tokenize__(self):
        return ("panseg-gasp-plane-source", self.role, self.task_name, id(self))

    def read_plane(self, z_index: int) -> np.ndarray:
        """Read one XY plane (or the single YX plane) without a full read."""
        if self.ndim == 2:
            if z_index != 0:
                raise IndexError(f"2D plane source has no plane {z_index}")
            selection = self.array
        else:
            selection = self.array[z_index]
        if isinstance(selection, da.Array):
            plane = np.asarray(selection.compute(scheduler="single-threaded"))
        else:
            plane = np.asarray(selection)
        return plane


def _pack_endpoint_pairs(u: np.ndarray, v: np.ndarray, base: int) -> np.ndarray:
    """Pack unordered endpoint pairs into sorted-compatible uint64 keys."""
    if base <= 0:
        raise ValueError("packing base must be positive")
    if base > 2**32:
        raise ValueError("superpixel node range exceeds packed-key capacity")
    u64 = np.asarray(u, dtype=np.uint64)
    v64 = np.asarray(v, dtype=np.uint64)
    low = np.minimum(u64, v64)
    high = np.maximum(u64, v64)
    return low * np.uint64(base) + high


def _accumulate_edge_segment(
    ua: np.ndarray,
    va: np.ndarray,
    values: np.ndarray,
    *,
    base: int,
    edge_sums: dict[int, float],
    edge_counts: dict[int, int],
    edge_cap: int | None,
    task_name: str,
    node_range: int,
    node_working_set_bytes: int = 0,
    decoded_source_bytes: int = 0,
    background_adjacent: np.ndarray | None = None,
) -> None:
    """Deduplicate one plane/interface's edges and merge into the graph."""
    ua = np.asarray(ua)
    va = np.asarray(va)
    if ua.size == 0:
        return
    values = np.asarray(values)
    if values.shape != ua.shape:
        raise ValueError("affinity values and edge labels must have the same shape")
    if background_adjacent is not None:
        u_background = ua < 0
        v_background = va < 0
        touches_background = np.concatenate(
            [
                va[u_background & (va >= 0)],
                ua[v_background & (ua >= 0)],
            ]
        )
        if touches_background.size:
            touches_background = touches_background[
                (touches_background >= 0) & (touches_background < node_range)
            ]
            if touches_background.size:
                background_adjacent[touches_background.astype(np.intp)] = True
    mask = (ua >= 0) & (va >= 0) & (ua != va)
    if not np.any(mask):
        return
    keys = _pack_endpoint_pairs(ua[mask], va[mask], base)
    vals = values[mask].astype(np.float64, copy=False)
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    segment_sums = np.bincount(inverse, weights=vals).astype(np.float64, copy=False)
    segment_counts = np.bincount(inverse).astype(np.int64, copy=False)

    for key_value, seg_sum, seg_count in zip(
        unique_keys.tolist(),
        segment_sums.tolist(),
        segment_counts.tolist(),
    ):
        key = int(key_value)
        if key in edge_sums:
            edge_sums[key] += seg_sum
            edge_counts[key] += int(seg_count)
            continue
        if edge_cap is not None and len(edge_sums) >= edge_cap:
            budget = host_memory_budget()
            # node_working_set_bytes already includes the node scratch, plane
            # scratch, bounding boxes and decoded source storage blocks; use
            # it as-is so the reported need matches the admitted node budget
            # instead of under-reporting by omitting plane/bbox scratch or
            # double-counting the decoded source bytes.
            used_bytes = int(node_working_set_bytes)
            decode_detail = (
                f" including {int(decoded_source_bytes)} decoded source bytes"
                if decoded_source_bytes
                else ""
            )
            raise StreamingUnsupportedError(
                task_name,
                "streaming GASP edge count exceeds the incremental edge cap "
                f"of {edge_cap} edges for the remaining host memory budget "
                f"(attempted edge {len(edge_sums) + 1}, node range "
                f"{node_range} needs {used_bytes} bytes{decode_detail} of "
                f"{budget} bytes, per-edge cost {_GASP_BYTES_PER_EDGE} bytes)",
            )
        edge_sums[key] = float(seg_sum)
        edge_counts[key] = int(seg_count)


def _update_bboxes(
    plane: np.ndarray,
    z_index: int,
    *,
    bbox_lower: np.ndarray,
    bbox_upper: np.ndarray,
    spatial_ndim: int,
) -> None:
    """Update half-open per-superpixel bounding boxes from one plane."""
    signed = np.issubdtype(plane.dtype, np.signedinteger)
    valid_mask = plane >= 0 if signed else np.ones(plane.shape, dtype=bool)
    if not np.any(valid_mask):
        return
    labels = plane[valid_mask]
    ys, xs = np.nonzero(valid_mask)
    order = np.argsort(labels, kind="stable")
    labels_sorted = labels[order]
    ys_sorted = ys[order].astype(np.int64, copy=False)
    xs_sorted = xs[order].astype(np.int64, copy=False)
    unique_labels, starts = np.unique(labels_sorted, return_index=True)
    # 'reduceat' requires at least one element per segment; starts is sorted.
    y_min = np.minimum.reduceat(ys_sorted, starts)
    y_max = np.maximum.reduceat(ys_sorted, starts) + 1
    x_min = np.minimum.reduceat(xs_sorted, starts)
    x_max = np.maximum.reduceat(xs_sorted, starts) + 1
    labels_index = unique_labels.astype(np.intp, copy=False)
    if spatial_ndim == 3:
        z_min = np.full(unique_labels.shape, int(z_index), dtype=np.int64)
        z_max = z_min + 1
        lower = np.stack([z_min, y_min, x_min], axis=1)
        upper = np.stack([z_max, y_max, x_max], axis=1)
    else:
        lower = np.stack([y_min, x_min], axis=1)
        upper = np.stack([y_max, x_max], axis=1)
    bbox_lower[labels_index] = np.minimum(bbox_lower[labels_index], lower)
    bbox_upper[labels_index] = np.maximum(bbox_upper[labels_index], upper)


def _check_node_range_budget(
    node_range: int,
    *,
    collect_bboxes: bool,
    plane_shape: tuple[int, int],
    task_name: str,
    streaming_enabled: bool,
    decoded_source_bytes: int = 0,
) -> tuple[int | None, int]:
    """Check node range and plane scratch.

    Returns the incremental edge cap and the admitted node working-set size in
    bytes (node, plane/bbox scratch and decoded source storage blocks).
    """
    graph_working_set = gasp_graph_working_set(
        node_range,
        0,
        collect_bboxes=collect_bboxes,
        plane_shape=plane_shape,
    )
    node_working_set = WorkingSet(
        unit_name=(f"{graph_working_set.unit_name} plus decoded source storage blocks"),
        decoded_input=int(decoded_source_bytes),
        task_scratch=graph_working_set.task_scratch,
    )
    node_bytes = node_working_set.total_bytes
    if not streaming_enabled:
        return None, node_bytes
    with execution_mode(True):
        check_working_set(
            task_name,
            node_working_set,
            context=(
                "after superpixel generation before graph, label or per-plane "
                f"scratch arrays are allocated (node range {node_range}, "
                f"plane shape {plane_shape})"
            ),
        )
        remaining = remaining_host_memory(node_bytes)
    return remaining // _GASP_BYTES_PER_EDGE, node_bytes


def _accumulate_from_sources(
    superpixels_source: _PlaneSource,
    boundary_source: _PlaneSource,
    *,
    collect_bboxes: bool,
    task_name: str,
    streaming_enabled: bool,
) -> GaspRagFeatures:
    """Pass 0 (node scan) and pass 1 (RAG accumulation) over plane sources."""
    if superpixels_source.shape != boundary_source.shape:
        raise ValueError(
            "The boundary probability map and the over-segmentation map "
            "should have the same shape."
        )
    if superpixels_source.ndim not in (2, 3):
        raise StreamingUnsupportedError(
            task_name,
            "streaming GASP supports only YX and ZYX inputs, got shape "
            f"{superpixels_source.shape}",
        )
    plane_shape = superpixels_source.shape[-2:]
    if superpixels_source.ndim == 2:
        z_count = 1
        spatial_shape = tuple(superpixels_source.shape)
    else:
        z_count = superpixels_source.shape[0]
        spatial_shape = tuple(superpixels_source.shape)

    # Pass 0: metadata scan of superpixels only.  No node/label arrays or
    # boundary planes are read yet, so an over-budget node range refuses
    # before those allocations and before any boundary read.
    max_label = -1
    has_background_label = False
    any_valid = False
    for z_index in range(z_count):
        plane = superpixels_source.read_plane(z_index)
        if tuple(plane.shape) != tuple(plane_shape):
            raise ValueError(
                f"superpixel plane {z_index} has shape {plane.shape}, expected "
                f"{plane_shape}"
            )
        if plane.size == 0:
            continue
        if not np.issubdtype(plane.dtype, np.integer):
            raise StreamingUnsupportedError(
                task_name,
                f"superpixel labels must have an integer dtype, got {plane.dtype}",
            )
        if np.issubdtype(plane.dtype, np.signedinteger):
            low = plane.min()
            if low < -1:
                raise ValueError(
                    "The only accepted background label is -1, got "
                    f"{int(low)} in superpixel labels"
                )
            if low == -1:
                has_background_label = True
            valid = plane[plane >= 0]
        else:
            valid = plane
        if valid.size:
            any_valid = True
            plane_max = int(valid.max())
            if plane_max > max_label:
                max_label = plane_max

    if has_background_label and not any_valid:
        raise ValueError("A label image with only background label was passed!")
    node_range = max_label + 1 if max_label >= 0 else 0
    if node_range <= 0:
        raise StreamingUnsupportedError(
            task_name,
            "superpixel layer contains no foreground labels to agglomerate",
        )

    decoded_source_bytes = (
        superpixels_source.decoded_source_bytes + boundary_source.decoded_source_bytes
    )
    edge_cap, node_working_set_bytes = _check_node_range_budget(
        node_range,
        collect_bboxes=collect_bboxes,
        plane_shape=tuple(int(size) for size in plane_shape),
        task_name=task_name,
        streaming_enabled=streaming_enabled,
        decoded_source_bytes=decoded_source_bytes,
    )
    if node_range > 2**32:
        raise StreamingUnsupportedError(
            task_name,
            f"streaming GASP node range {node_range} exceeds packed endpoint "
            "pair capacity",
        )

    pixel_counts = np.zeros(node_range, dtype=np.int64)
    bbox_lower = None
    bbox_upper = None
    background_bbox_lower = None
    background_bbox_upper = None
    background_adjacent_nodes = None
    if collect_bboxes:
        background_adjacent_nodes = np.zeros(node_range, dtype=bool)
        spatial_ndim = 3 if superpixels_source.ndim == 3 else 2
        initial_lower = (
            np.array([z_count, plane_shape[0], plane_shape[1]], dtype=np.int64)
            if spatial_ndim == 3
            else np.array([plane_shape[0], plane_shape[1]], dtype=np.int64)
        )
        bbox_lower = np.broadcast_to(initial_lower, (node_range, spatial_ndim)).copy()
        bbox_upper = np.zeros((node_range, spatial_ndim), dtype=np.int64)
        background_bbox_lower = initial_lower.copy()
        background_bbox_upper = np.zeros(spatial_ndim, dtype=np.int64)

    edge_sums: dict[int, float] = {}
    edge_counts: dict[int, int] = {}
    base = node_range
    spatial_ndim = 3 if superpixels_source.ndim == 3 else 2

    previous_superpixels: np.ndarray | None = None
    previous_affinity: np.ndarray | None = None

    # Pass 1: increasing Z sweep.  Read superpixel and boundary planes once
    # per plane; +Z interfaces use the lower plane's boundary value.
    for z_index in range(z_count):
        superpixels_plane = superpixels_source.read_plane(z_index)
        boundary_plane = boundary_source.read_plane(z_index)
        if tuple(boundary_plane.shape) != tuple(plane_shape):
            raise ValueError(
                f"boundary plane {z_index} has shape {boundary_plane.shape}, "
                f"expected {plane_shape}"
            )
        if not np.issubdtype(superpixels_plane.dtype, np.integer):
            raise StreamingUnsupportedError(
                task_name,
                "superpixel labels must have an integer dtype, got "
                f"{superpixels_plane.dtype}",
            )
        signed = np.issubdtype(superpixels_plane.dtype, np.signedinteger)
        if signed and superpixels_plane.size:
            low = superpixels_plane.min()
            if low < -1:
                raise ValueError(
                    "The only accepted background label is -1, got "
                    f"{int(low)} in superpixel labels"
                )
            if low == -1:
                has_background_label = True
            valid_mask = superpixels_plane >= 0
        else:
            valid_mask = np.ones(superpixels_plane.shape, dtype=bool)
        if np.any(valid_mask):
            labels = superpixels_plane[valid_mask]
            counts = np.bincount(
                labels.astype(np.intp, copy=False), minlength=node_range
            )
            pixel_counts[: min(counts.size, node_range)] += counts[:node_range]
            if collect_bboxes and bbox_lower is not None and bbox_upper is not None:
                _update_bboxes(
                    superpixels_plane,
                    z_index,
                    bbox_lower=bbox_lower,
                    bbox_upper=bbox_upper,
                    spatial_ndim=spatial_ndim,
                )
                if (
                    signed
                    and background_bbox_lower is not None
                    and background_bbox_upper is not None
                ):
                    negative = superpixels_plane < 0
                    if np.any(negative):
                        ys, xs = np.nonzero(negative)
                        y_min = int(ys.min())
                        y_max = int(ys.max()) + 1
                        x_min = int(xs.min())
                        x_max = int(xs.max()) + 1
                        if spatial_ndim == 3:
                            plane_lower = np.array(
                                [z_index, y_min, x_min], dtype=np.int64
                            )
                            plane_upper = np.array(
                                [z_index + 1, y_max, x_max], dtype=np.int64
                            )
                        else:
                            plane_lower = np.array([y_min, x_min], dtype=np.int64)
                            plane_upper = np.array([y_max, x_max], dtype=np.int64)
                        background_bbox_lower = np.minimum(
                            background_bbox_lower, plane_lower
                        )
                        background_bbox_upper = np.maximum(
                            background_bbox_upper, plane_upper
                        )

        boundary_f32 = np.asarray(boundary_plane, dtype=np.float32)
        affinity = np.float32(1.0) - boundary_f32

        # Within-plane +X and +Y edges use the lower pixel's boundary value.
        if plane_shape[1] > 1:
            _accumulate_edge_segment(
                superpixels_plane[:, :-1],
                superpixels_plane[:, 1:],
                affinity[:, :-1],
                base=base,
                edge_sums=edge_sums,
                edge_counts=edge_counts,
                edge_cap=edge_cap,
                task_name=task_name,
                node_range=node_range,
                node_working_set_bytes=node_working_set_bytes,
                decoded_source_bytes=decoded_source_bytes,
                background_adjacent=background_adjacent_nodes,
            )
        if plane_shape[0] > 1:
            _accumulate_edge_segment(
                superpixels_plane[:-1, :],
                superpixels_plane[1:, :],
                affinity[:-1, :],
                base=base,
                edge_sums=edge_sums,
                edge_counts=edge_counts,
                edge_cap=edge_cap,
                task_name=task_name,
                node_range=node_range,
                node_working_set_bytes=node_working_set_bytes,
                decoded_source_bytes=decoded_source_bytes,
                background_adjacent=background_adjacent_nodes,
            )
        # Cross-plane +Z edge between z-1 (lower) and z uses labels from both
        # planes and the lower plane's boundary value.
        if previous_superpixels is not None and previous_affinity is not None:
            _accumulate_edge_segment(
                previous_superpixels,
                superpixels_plane,
                previous_affinity,
                base=base,
                edge_sums=edge_sums,
                edge_counts=edge_counts,
                edge_cap=edge_cap,
                task_name=task_name,
                node_range=node_range,
                node_working_set_bytes=node_working_set_bytes,
                decoded_source_bytes=decoded_source_bytes,
                background_adjacent=background_adjacent_nodes,
            )
        previous_superpixels = superpixels_plane
        previous_affinity = affinity

    # Concatenate, sort lexicographically by (u, v) and cast means to float32.
    if edge_sums:
        sorted_keys = np.sort(
            np.fromiter(edge_sums.keys(), dtype=np.uint64, count=len(edge_sums))
        )
        sorted_key_values = sorted_keys.tolist()
        sums = np.fromiter(
            (edge_sums[int(key)] for key in sorted_key_values),
            dtype=np.float64,
            count=len(sorted_key_values),
        )
        counts_arr = np.fromiter(
            (edge_counts[int(key)] for key in sorted_key_values),
            dtype=np.float64,
            count=len(sorted_key_values),
        )
        u = (sorted_keys // np.uint64(base)).astype(np.uint64, copy=False)
        v = (sorted_keys % np.uint64(base)).astype(np.uint64, copy=False)
        uv = np.stack([u, v], axis=1)
        edge_means = (sums / counts_arr).astype(np.float32)
        edge_sizes = counts_arr.astype(np.float32)
        mergeable = np.ones(edge_means.shape, dtype=bool)
    else:
        uv = np.zeros((0, 2), dtype=np.uint64)
        edge_means = np.zeros((0,), dtype=np.float32)
        edge_sizes = np.zeros((0,), dtype=np.float32)
        mergeable = np.ones((0,), dtype=bool)

    if (
        background_bbox_lower is not None
        and background_bbox_upper is not None
        and np.any(background_bbox_lower >= background_bbox_upper)
    ):
        background_bbox_lower = None
        background_bbox_upper = None
    return GaspRagFeatures(
        uv=uv,
        edge_means=edge_means,
        edge_sizes=edge_sizes,
        mergeable=mergeable,
        node_range=int(node_range),
        pixel_counts=pixel_counts,
        has_background_label=bool(has_background_label),
        background_label=int(node_range) if has_background_label else None,
        shape=tuple(spatial_shape),
        bbox_lower=bbox_lower,
        bbox_upper=bbox_upper,
        background_bbox_lower=background_bbox_lower,
        background_bbox_upper=background_bbox_upper,
        background_adjacent_nodes=background_adjacent_nodes,
    )


def accumulate_streaming_gasp_rag(
    boundary_pmaps: Any,
    superpixels: Any,
    *,
    collect_bboxes: bool = False,
    task_name: str = "clustering_segmentation_task",
    streaming_enabled: bool | None = None,
) -> GaspRagFeatures:
    """Accumulate the streaming superpixel RAG without running the solver.

    Shared golden-parity helper and ticket-33 seam: returns exact
    ``AccumulatorLongRangeAffs`` edge ``uv``, mean, size and mergeability
    features plus pixel counts and optional bounding boxes.
    """
    if streaming_enabled is None:
        streaming_enabled = is_streaming()
    boundary_source = _PlaneSource(
        boundary_pmaps, "boundary probability map", task_name
    )
    superpixel_source = _PlaneSource(superpixels, "superpixel layer", task_name)
    if boundary_source.shape != superpixel_source.shape:
        raise ValueError(
            "The boundary probability map and the over-segmentation map "
            "should have the same shape."
        )
    with _active_boundary_source(boundary_source, task_name) as active_boundary:
        return _accumulate_from_sources(
            superpixel_source,
            active_boundary,
            collect_bboxes=collect_bboxes,
            task_name=task_name,
            streaming_enabled=streaming_enabled,
        )


def _solve_gasp_node_labels(
    features: GaspRagFeatures,
    beta: float,
    gasp_linkage_criteria: str,
    *,
    task_name: str,
) -> np.ndarray:
    """Run the existing ELF GASP entry point on accumulated features."""
    if not (0.0 <= float(beta) <= 1.0):
        raise StreamingUnsupportedError(
            task_name,
            f"beta must be in [0, 1], got {beta!r}",
        )
    node_range = features.node_range
    graph = bic.graph.UndirectedGraph.from_edges(node_range, features.uv)
    signed_weights = features.edge_means - beta
    run_kwargs = {
        "linkage_criteria": gasp_linkage_criteria,
        "add_cannot_link_constraints": False,
        "use_efficient_implementations": False,
    }
    node_labels, _runtime = run_GASP(
        graph,
        signed_weights,
        edge_sizes=features.edge_sizes,
        is_mergeable_edge=features.mergeable,
        **run_kwargs,
    )
    labels = np.asarray(node_labels)
    if labels.shape != (node_range,):
        raise StreamingUnsupportedError(
            task_name,
            f"GASP solver returned {labels.shape} node labels for node range "
            f"{node_range}",
        )
    return labels


def build_gasp_projection_lut(
    node_labels: np.ndarray,
    features: GaspRagFeatures,
    post_minsize: int = 0,
    *,
    task_name: str = "clustering_segmentation_task",
) -> tuple[np.ndarray, int | None]:
    """Build the superpixel-to-output lookup table and eager background rule.

    Reproduces eager GASP's output rule when ``-1`` background is present:
    background pixels restore to ``0``, and if a zero-valued solver cluster is
    present it is remapped to ``max_label + 1`` (with the existing warning).
    With ``post_minsize > 0`` clusters derived from superpixel pixel counts as
    below the threshold (including label ``0``, whose marker is unseeded) are
    zeroed in the lookup table during projection.
    """
    return _build_gasp_projection_lut(
        node_labels,
        features,
        post_minsize,
        task_name=task_name,
    )


def project_superpixel_plane(
    plane: np.ndarray,
    lut: np.ndarray,
    background_value: int | None,
) -> np.ndarray:
    """Map one superpixel plane through the lookup table to int64 labels."""
    plane = np.asarray(plane)
    if not np.issubdtype(plane.dtype, np.integer):
        raise ValueError(f"superpixel labels must be integer, got {plane.dtype}")
    if np.issubdtype(plane.dtype, np.signedinteger) and plane.size:
        low = plane.min()
        if low < -1:
            raise ValueError(
                f"The only accepted background label is -1, got {int(low)}"
            )
    if np.issubdtype(plane.dtype, np.signedinteger):
        background_mask = plane == -1
    else:
        background_mask = np.zeros(plane.shape, dtype=bool)
    if background_value is None and np.any(background_mask):
        raise ValueError("background label -1 present without background rule")
    if background_value is not None and np.any(background_mask):
        safe = np.where(background_mask, 0, plane).astype(np.int64, copy=False)
        result = lut[safe]
        result[background_mask] = background_value
        return result.astype(np.int64, copy=False)
    safe = plane.astype(np.int64, copy=False)
    return lut[safe].astype(np.int64, copy=False)


def _slices_for_bounds(
    lower: tuple[int, ...], upper: tuple[int, ...]
) -> tuple[slice, ...]:
    return tuple(slice(int(lo), int(hi)) for lo, hi in zip(lower, upper))


def _clipped_expanded_bounds(
    lower: tuple[int, ...],
    upper: tuple[int, ...],
    spatial_shape: tuple[int, ...],
    halo: int = 1,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    expanded_lower = tuple(max(0, int(lo) - int(halo)) for lo in lower)
    expanded_upper = tuple(
        min(int(extent), int(hi) + int(halo))
        for hi, extent in zip(upper, spatial_shape)
    )
    return expanded_lower, expanded_upper


def _check_gasp_fill_budget(
    task_name: str,
    working_set: WorkingSet,
    *,
    streaming_enabled: bool,
    context: str,
) -> None:
    if streaming_enabled:
        with execution_mode(True):
            check_working_set(task_name, working_set, context=context)


def _build_zero_components(
    lut_clusters: np.ndarray,
    features: GaspRagFeatures,
    post_minsize: int,
    *,
    task_name: str,
) -> tuple[np.ndarray, np.ndarray, list[_GaspZeroComponent]]:
    """Build zeroed-component union-find, bounding boxes and node map.

    Removed clusters are united through RAG edges and, when ``-1`` background
    is present, background is included as a zero component united with every
    removed cluster whose superpixels are face-adjacent to background.  This
    keeps each maximal zero flood region in one seeded watershed, matching
    eager ``apply_size_filter``.  Returns ``(filtered_lut, node_component,
    components)``.
    """
    if features.bbox_lower is None or features.bbox_upper is None:
        raise ValueError("post_minsize filtering requires superpixel bounding boxes")
    (
        unique_clusters,
        _cluster_sizes,
        present_indices,
        present_cluster_indices,
        node_cluster_index,
        removed_mask,
    ) = _cluster_sizes_and_removed(
        lut_clusters, features, post_minsize, task_name=task_name
    )
    if not np.any(~removed_mask):
        raise StreamingUnsupportedError(
            task_name,
            f"no GASP cluster survives post_minsize={int(post_minsize)}; "
            "streaming GASP does not reproduce eager's unseeded minima fallback",
        )
    background_present = bool(
        features.has_background_label
        and features.background_bbox_lower is not None
        and features.background_bbox_upper is not None
        and np.all(features.background_bbox_lower < features.background_bbox_upper)
    )
    cluster_count = int(unique_clusters.size)
    background_index = cluster_count if background_present else -1
    union_count = cluster_count + (1 if background_present else 0)
    parent = np.arange(union_count, dtype=np.int64)
    rank = np.zeros(union_count, dtype=np.int8)

    def find(index: int) -> int:
        root = index
        while parent[root] != root:
            parent[root] = parent[parent[root]]
            root = int(parent[root])
        while parent[index] != root:
            nxt = int(parent[index])
            parent[index] = root
            index = nxt
        return root

    def union(left_index: int, right_index: int) -> None:
        left_root = find(left_index)
        right_root = find(right_index)
        if left_root == right_root:
            return
        if rank[left_root] < rank[right_root]:
            left_root, right_root = right_root, left_root
        parent[right_root] = left_root
        if rank[left_root] == rank[right_root]:
            rank[left_root] += 1

    if features.uv.size:
        uv = np.asarray(features.uv, dtype=np.uint64)
        left_nodes = uv[:, 0].astype(np.int64, copy=False)
        right_nodes = uv[:, 1].astype(np.int64, copy=False)
        left_clusters = node_cluster_index[left_nodes]
        right_clusters = node_cluster_index[right_nodes]
        valid = (left_clusters >= 0) & (right_clusters >= 0)
        both_removed = (
            valid
            & removed_mask[np.maximum(left_clusters, 0)]
            & removed_mask[np.maximum(right_clusters, 0)]
            & (left_clusters != right_clusters)
        )
        for left_index, right_index in zip(
            left_clusters[both_removed].tolist(),
            right_clusters[both_removed].tolist(),
        ):
            union(int(left_index), int(right_index))

    if (
        background_present
        and features.background_adjacent_nodes is not None
        and features.background_adjacent_nodes.size
    ):
        adjacent_nodes = np.flatnonzero(features.background_adjacent_nodes)
        if adjacent_nodes.size:
            adjacent_clusters = node_cluster_index[adjacent_nodes]
            adjacent_clusters = adjacent_clusters[adjacent_clusters >= 0]
            if adjacent_clusters.size:
                adjacent_clusters = adjacent_clusters[removed_mask[adjacent_clusters]]
            for cluster_index in np.unique(adjacent_clusters).tolist():
                union(background_index, int(cluster_index))

    removed_indices = np.flatnonzero(removed_mask)
    root_groups: dict[int, list[int]] = {}
    for cluster_index in removed_indices.tolist():
        root_groups.setdefault(find(int(cluster_index)), []).append(int(cluster_index))
    background_root = find(background_index) if background_present else -1
    if background_present and background_root not in root_groups:
        root_groups[background_root] = []

    spatial_ndim = features.bbox_lower.shape[1]
    find_inf = np.iinfo(np.int64).max
    cluster_lower = np.full((cluster_count, spatial_ndim), find_inf, dtype=np.int64)
    cluster_upper = np.zeros((cluster_count, spatial_ndim), dtype=np.int64)
    np.minimum.at(
        cluster_lower,
        present_cluster_indices,
        features.bbox_lower[present_indices],
    )
    np.maximum.at(
        cluster_upper,
        present_cluster_indices,
        features.bbox_upper[present_indices],
    )

    cluster_component = np.full(cluster_count, -1, dtype=np.int64)
    components: list[_GaspZeroComponent] = []
    for root in sorted(root_groups):
        group = tuple(sorted(root_groups[root]))
        include_background = background_present and root == background_root
        if group:
            lower = np.min(cluster_lower[list(group)], axis=0)
            upper = np.max(cluster_upper[list(group)], axis=0)
        else:
            assert include_background
            lower = np.asarray(features.background_bbox_lower, dtype=np.int64).copy()
            upper = np.asarray(features.background_bbox_upper, dtype=np.int64).copy()
        if include_background:
            assert features.background_bbox_lower is not None
            assert features.background_bbox_upper is not None
            lower = np.minimum(
                lower,
                np.asarray(features.background_bbox_lower, dtype=np.int64),
            )
            upper = np.maximum(
                upper,
                np.asarray(features.background_bbox_upper, dtype=np.int64),
            )
        if np.any(lower >= upper):
            continue
        component_id = len(components)
        for cluster_index in group:
            cluster_component[cluster_index] = component_id
        components.append(
            _GaspZeroComponent(
                component_id=component_id,
                bbox_lower=tuple(int(value) for value in lower),
                bbox_upper=tuple(int(value) for value in upper),
                cluster_indices=group,
                include_background=include_background,
            )
        )

    node_component = np.full(features.node_range, -1, dtype=np.int64)
    node_component[present_indices] = cluster_component[present_cluster_indices]

    filtered_lut = lut_clusters.copy()
    removed_nodes = np.zeros(features.node_range, dtype=bool)
    removed_nodes[present_indices] = removed_mask[present_cluster_indices]
    filtered_lut[removed_nodes] = 0
    return filtered_lut, node_component, components


def _component_pixel_mask(
    superpixel_source: _PlaneSource,
    node_component: np.ndarray | None,
    component_id: int,
    region_lower: tuple[int, ...],
    region_upper: tuple[int, ...],
    spatial_ndim: int,
    *,
    include_background: bool = False,
) -> np.ndarray:
    """Boolean mask of one component's pixels in a spatial region."""
    region_shape = tuple(
        int(hi) - int(lo) for lo, hi in zip(region_lower, region_upper)
    )
    mask = np.zeros(region_shape, dtype=bool)
    if spatial_ndim == 2:
        y_lower, x_lower = int(region_lower[0]), int(region_lower[1])
        y_upper, x_upper = int(region_upper[0]), int(region_upper[1])
        plane = superpixel_source.read_plane(0)
        region = plane[y_lower:y_upper, x_lower:x_upper]
        signed = np.issubdtype(region.dtype, np.signedinteger)
        if include_background and signed:
            mask |= region == -1
        if node_component is not None:
            if signed:
                valid = region >= 0
                safe = np.where(valid, region, 0).astype(np.intp, copy=False)
                mapped = node_component[safe]
                mask |= valid & (mapped == component_id)
            else:
                safe = region.astype(np.intp, copy=False)
                mask |= node_component[safe] == component_id
        return mask
    z_lower, y_lower, x_lower = (
        int(region_lower[0]),
        int(region_lower[1]),
        int(region_lower[2]),
    )
    z_upper, y_upper, x_upper = (
        int(region_upper[0]),
        int(region_upper[1]),
        int(region_upper[2]),
    )
    for z_index in range(z_lower, z_upper):
        plane = superpixel_source.read_plane(z_index)
        region = plane[y_lower:y_upper, x_lower:x_upper]
        row = mask[z_index - z_lower]
        signed = np.issubdtype(region.dtype, np.signedinteger)
        if include_background and signed:
            row |= region == -1
        if node_component is not None:
            if signed:
                valid = region >= 0
                safe = np.where(valid, region, 0).astype(np.intp, copy=False)
                mapped = node_component[safe]
                row |= valid & (mapped == component_id)
            else:
                safe = region.astype(np.intp, copy=False)
                row |= node_component[safe] == component_id
    return mask


def _read_height_roi(
    boundary_source: _PlaneSource,
    region_lower: tuple[int, ...],
    region_upper: tuple[int, ...],
    spatial_ndim: int,
) -> np.ndarray:
    region_shape = tuple(
        int(hi) - int(lo) for lo, hi in zip(region_lower, region_upper)
    )
    height = np.empty(region_shape, dtype=np.float32)
    if spatial_ndim == 2:
        y_lower, x_lower = int(region_lower[0]), int(region_lower[1])
        y_upper, x_upper = int(region_upper[0]), int(region_upper[1])
        plane = boundary_source.read_plane(0)
        height[...] = np.asarray(
            plane[y_lower:y_upper, x_lower:x_upper], dtype=np.float32
        )
        return height
    z_lower, y_lower, x_lower = (
        int(region_lower[0]),
        int(region_lower[1]),
        int(region_lower[2]),
    )
    z_upper, y_upper, x_upper = (
        int(region_upper[0]),
        int(region_upper[1]),
        int(region_upper[2]),
    )
    for z_index in range(z_lower, z_upper):
        plane = boundary_source.read_plane(z_index)
        height[z_index - z_lower] = np.asarray(
            plane[y_lower:y_upper, x_lower:x_upper], dtype=np.float32
        )
    return height


def _read_staging_roi_uint32(
    staging: np.memmap,
    region_lower: tuple[int, ...],
    region_upper: tuple[int, ...],
) -> np.ndarray:
    slices = _slices_for_bounds(region_lower, region_upper)
    return np.array(staging[slices], dtype=np.uint32, copy=True)


def _write_staging_roi_mask(
    staging: np.memmap,
    region_lower: tuple[int, ...],
    region_upper: tuple[int, ...],
    mask: np.ndarray,
    values: np.ndarray,
) -> None:
    slices = _slices_for_bounds(region_lower, region_upper)
    target = staging[slices]
    target[mask] = values


def _fill_component_local(
    component: _GaspZeroComponent,
    *,
    superpixel_source: _PlaneSource,
    boundary_source: _PlaneSource,
    node_component: np.ndarray,
    staging: np.memmap,
    spatial_shape: tuple[int, ...],
    spatial_ndim: int,
    task_name: str,
) -> None:
    expanded_lower, expanded_upper = _clipped_expanded_bounds(
        component.bbox_lower, component.bbox_upper, spatial_shape, halo=1
    )
    height = _read_height_roi(
        boundary_source, expanded_lower, expanded_upper, spatial_ndim
    )
    markers = _read_staging_roi_uint32(staging, expanded_lower, expanded_upper)
    component_mask = _component_pixel_mask(
        superpixel_source,
        node_component,
        component.component_id,
        expanded_lower,
        expanded_upper,
        spatial_ndim,
        include_background=component.include_background,
    )
    result = np.asarray(
        bic.segmentation.watershed(height, markers),
        dtype=np.uint32,
    )
    if result.shape != markers.shape:
        raise StreamingUnsupportedError(
            task_name,
            "seeded watershed returned an unexpected component shape "
            f"{result.shape}, expected {markers.shape}",
        )
    if np.any(component_mask & (result == 0)):
        raise StreamingUnsupportedError(
            task_name,
            "component-local seeded watershed left zero pixels in a removed "
            "GASP component",
        )
    _write_staging_roi_mask(
        staging,
        expanded_lower,
        expanded_upper,
        component_mask,
        result[component_mask],
    )


@dataclass(frozen=True)
class _CheckerboardTile:
    tile_id: int
    parity: int
    inner_lower: tuple[int, ...]
    inner_upper: tuple[int, ...]
    expanded_lower: tuple[int, ...]
    expanded_upper: tuple[int, ...]


def _checkerboard_tiles_3d(
    component: _GaspZeroComponent,
    *,
    spatial_shape: tuple[int, ...],
    task_name: str,
    streaming_enabled: bool,
    bbox_error: StreamingUnsupportedError | None,
) -> list[_CheckerboardTile]:
    z_extent, y_extent, x_extent = spatial_shape
    z_lower, z_upper = component.bbox_lower[0], component.bbox_upper[0]
    span = int(z_upper - z_lower)
    if streaming_enabled:
        budget = host_memory_budget()
        plane_cost = (
            int(y_extent) * int(x_extent) * _GASP_COMPONENT_FILL_BYTES_PER_VOXEL
        )
        max_slab_thickness = budget // plane_cost - 2 if plane_cost > 0 else 0
        if max_slab_thickness < 1:
            working_set = WorkingSet(
                unit_name=(
                    "streaming GASP component checkerboard slab "
                    f"{(1, int(y_extent), int(x_extent))} with one-plane halo"
                ),
                task_scratch=int(
                    3
                    * int(y_extent)
                    * int(x_extent)
                    * _GASP_COMPONENT_FILL_BYTES_PER_VOXEL
                ),
            )
            context = "before reading or allocating GASP component checkerboard slab"
            if bbox_error is not None:
                bbox_shape = tuple(
                    int(hi) - int(lo)
                    for lo, hi in zip(component.bbox_lower, component.bbox_upper)
                )
                context += (
                    f" (component bounding box {bbox_shape} exceeded: "
                    f"{bbox_error.reason})"
                )
            _check_gasp_fill_budget(
                task_name,
                working_set,
                streaming_enabled=True,
                context=context,
            )
            raise StreamingUnsupportedError(
                task_name,
                "streaming GASP component bounding box exceeds the host memory "
                "budget and no checkerboard Z-slab fits the remaining budget",
            )
        thickness = max(1, min(span, int(max_slab_thickness)))
    else:
        thickness = max(1, span)
    tiles: list[_CheckerboardTile] = []
    tile_index = 0
    for z_start in range(int(z_lower), int(z_upper), thickness):
        z_end = min(int(z_upper), z_start + thickness)
        expanded_lower, expanded_upper = _clipped_expanded_bounds(
            (z_start, 0, 0),
            (z_end, int(y_extent), int(x_extent)),
            spatial_shape,
            halo=1,
        )
        tiles.append(
            _CheckerboardTile(
                tile_id=tile_index,
                parity=tile_index % 2,
                inner_lower=(z_start, 0, 0),
                inner_upper=(z_end, int(y_extent), int(x_extent)),
                expanded_lower=expanded_lower,
                expanded_upper=expanded_upper,
            )
        )
        tile_index += 1
    return tiles


def _checkerboard_tiles_2d(
    component: _GaspZeroComponent,
    *,
    spatial_shape: tuple[int, ...],
    task_name: str,
    streaming_enabled: bool,
    bbox_error: StreamingUnsupportedError | None,
) -> list[_CheckerboardTile]:
    y_extent, x_extent = spatial_shape
    y_lower, y_upper = component.bbox_lower[0], component.bbox_upper[0]
    x_lower, x_upper = component.bbox_lower[1], component.bbox_upper[1]
    block_y = max(1, int(y_upper - y_lower))
    block_x = max(1, int(x_upper - x_lower))
    if streaming_enabled:
        budget = host_memory_budget()
        while (
            gasp_component_working_set((block_y, block_x), halo=1).total_bytes > budget
        ):
            if block_y <= 1 and block_x <= 1:
                working_set = gasp_component_working_set((1, 1), halo=1)
                context = (
                    "before reading or allocating GASP component checkerboard 2D block"
                )
                if bbox_error is not None:
                    context += f" ({bbox_error.reason})"
                _check_gasp_fill_budget(
                    task_name,
                    working_set,
                    streaming_enabled=True,
                    context=context,
                )
                raise StreamingUnsupportedError(
                    task_name,
                    "streaming GASP component bounding box exceeds the host "
                    "memory budget and no checkerboard 2D block fits it",
                )
            if block_y >= block_x and block_y > 1:
                block_y = max(1, (block_y + 1) // 2)
            else:
                block_x = max(1, (block_x + 1) // 2)
    tiles: list[_CheckerboardTile] = []
    tile_index = 0
    y_starts = list(range(int(y_lower), int(y_upper), block_y))
    x_starts = list(range(int(x_lower), int(x_upper), block_x))
    for row_index, y_start in enumerate(y_starts):
        y_end = min(int(y_upper), y_start + block_y)
        for column_index, x_start in enumerate(x_starts):
            x_end = min(int(x_upper), x_start + block_x)
            expanded_lower, expanded_upper = _clipped_expanded_bounds(
                (y_start, x_start),
                (y_end, x_end),
                spatial_shape,
                halo=1,
            )
            tiles.append(
                _CheckerboardTile(
                    tile_id=tile_index,
                    parity=(row_index + column_index) % 2,
                    inner_lower=(y_start, x_start),
                    inner_upper=(y_end, x_end),
                    expanded_lower=expanded_lower,
                    expanded_upper=expanded_upper,
                )
            )
            tile_index += 1
    return tiles


def _fill_component_checkerboard(
    component: _GaspZeroComponent,
    *,
    superpixel_source: _PlaneSource,
    boundary_source: _PlaneSource,
    node_component: np.ndarray,
    staging: np.memmap,
    spatial_shape: tuple[int, ...],
    spatial_ndim: int,
    task_name: str,
    streaming_enabled: bool,
    bbox_error: StreamingUnsupportedError | None,
) -> None:
    """Fill one oversized zero component with checkerboard slabs or 2D blocks.

    This fallback is bounded and keeps surviving labels immutable, but unlike
    exact component-local fill its sequential parity passes can change which
    surviving seed reaches a removed pixel compared with eager's single global
    watershed.  Only partition-level invariants (no zeros, surviving labels
    exact, every removed pixel assigned to a surviving seed label, bounded
    convergence) are guaranteed for components that take this path.
    """
    if spatial_ndim == 3:
        tiles = _checkerboard_tiles_3d(
            component,
            spatial_shape=spatial_shape,
            task_name=task_name,
            streaming_enabled=streaming_enabled,
            bbox_error=bbox_error,
        )
        tile_kind = "slab"
    else:
        tiles = _checkerboard_tiles_2d(
            component,
            spatial_shape=spatial_shape,
            task_name=task_name,
            streaming_enabled=streaming_enabled,
            bbox_error=bbox_error,
        )
        tile_kind = "2D block"
    for tile in tiles:
        expanded_shape = tuple(
            int(hi) - int(lo)
            for lo, hi in zip(tile.expanded_lower, tile.expanded_upper)
        )
        working_set = WorkingSet(
            unit_name=(
                f"streaming GASP component checkerboard {tile_kind} "
                f"{tuple(int(hi) - int(lo) for hi, lo in zip(tile.expanded_upper, tile.expanded_lower))}"
            ),
            task_scratch=int(
                math.prod(expanded_shape) * _GASP_COMPONENT_FILL_BYTES_PER_VOXEL
            ),
        )
        _check_gasp_fill_budget(
            task_name,
            working_set,
            streaming_enabled=streaming_enabled,
            context=(
                "before reading or allocating GASP component checkerboard "
                f"{tile_kind} for bounding box {tuple(int(hi) - int(lo) for hi, lo in zip(component.bbox_upper, component.bbox_lower))}"
            ),
        )

    max_rounds = max(2, len(tiles) + _GASP_CHECKERBOARD_RETRY_SLACK)
    last_tile_zeros = [0] * len(tiles)
    for _round_index in range(max_rounds):
        changed_any = False
        for parity in (0, 1):
            for tile in tiles:
                if tile.parity != parity:
                    continue
                height = _read_height_roi(
                    boundary_source,
                    tile.expanded_lower,
                    tile.expanded_upper,
                    spatial_ndim,
                )
                markers = _read_staging_roi_uint32(
                    staging, tile.expanded_lower, tile.expanded_upper
                )
                inner_in_expanded = tuple(
                    slice(
                        int(inner_lo) - int(expanded_lo),
                        int(inner_hi) - int(expanded_lo),
                    )
                    for inner_lo, inner_hi, expanded_lo in zip(
                        tile.inner_lower,
                        tile.inner_upper,
                        tile.expanded_lower,
                    )
                )
                inner_mask = _component_pixel_mask(
                    superpixel_source,
                    node_component,
                    component.component_id,
                    tile.inner_lower,
                    tile.inner_upper,
                    spatial_ndim,
                    include_background=component.include_background,
                )
                before_values = markers[inner_in_expanded][inner_mask].copy()
                result = np.asarray(
                    bic.segmentation.watershed(height, markers),
                    dtype=np.uint32,
                )
                if result.shape != markers.shape:
                    raise StreamingUnsupportedError(
                        task_name,
                        "seeded watershed returned an unexpected checkerboard "
                        f"{tile_kind} shape {result.shape}, expected {markers.shape}",
                    )
                values = result[inner_in_expanded][inner_mask]
                changed = bool(np.any(values != before_values))
                changed_any = changed_any or changed
                last_tile_zeros[tile.tile_id] = int(np.count_nonzero(values == 0))
                _write_staging_roi_mask(
                    staging,
                    tile.inner_lower,
                    tile.inner_upper,
                    inner_mask,
                    values,
                )
        zeros_remaining = int(sum(last_tile_zeros))
        if zeros_remaining == 0:
            return
        if not changed_any:
            raise StreamingUnsupportedError(
                task_name,
                "streaming GASP component checkerboard fill made no progress "
                f"while filling bounding box "
                f"{tuple(int(hi) - int(lo) for hi, lo in zip(component.bbox_upper, component.bbox_lower))}: "
                f"{zeros_remaining} zero pixel(s) remain after {_round_index + 1} "
                "pass(es)",
            )
    raise StreamingUnsupportedError(
        task_name,
        "streaming GASP component checkerboard fill did not converge within "
        f"{max_rounds} bounded retry pass(es); "
        f"{int(sum(last_tile_zeros))} zero pixel(s) remain in component "
        f"bounding box {tuple(int(hi) - int(lo) for hi, lo in zip(component.bbox_upper, component.bbox_lower))}",
    )


def _fill_post_minsize_components(
    components: list[_GaspZeroComponent],
    *,
    superpixel_source: _PlaneSource,
    boundary_source: _PlaneSource,
    node_component: np.ndarray,
    staging_path: Path,
    out_shape: tuple[int, ...],
    task_name: str,
    streaming_enabled: bool,
) -> None:
    if not components:
        return
    spatial_ndim = len(out_shape)
    staging = np.memmap(staging_path, mode="r+", dtype=np.int64, shape=out_shape)
    try:
        for component in components:
            bbox_shape = tuple(
                int(hi) - int(lo)
                for lo, hi in zip(component.bbox_lower, component.bbox_upper)
            )
            try:
                check_gasp_component_bounding_box(
                    bbox_shape,
                    halo=1,
                    task_name=task_name,
                    streaming_enabled=streaming_enabled,
                )
            except StreamingUnsupportedError as bbox_error:
                _fill_component_checkerboard(
                    component,
                    superpixel_source=superpixel_source,
                    boundary_source=boundary_source,
                    node_component=node_component,
                    staging=staging,
                    spatial_shape=tuple(int(size) for size in out_shape),
                    spatial_ndim=spatial_ndim,
                    task_name=task_name,
                    streaming_enabled=streaming_enabled,
                    bbox_error=bbox_error,
                )
            else:
                _fill_component_local(
                    component,
                    superpixel_source=superpixel_source,
                    boundary_source=boundary_source,
                    node_component=node_component,
                    staging=staging,
                    spatial_shape=tuple(int(size) for size in out_shape),
                    spatial_ndim=spatial_ndim,
                    task_name=task_name,
                )
        staging.flush()
    finally:
        mmap_handle = getattr(staging, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()
        del staging


def _write_projection_staging(
    superpixel_source: _PlaneSource,
    out_shape: tuple[int, ...],
    lut: np.ndarray,
    background_value: int | None,
    staging_path: Path,
) -> None:
    """Pass 2: write projected planes one at a time to private staging."""
    out_ndim = len(out_shape)
    z_count = 1 if out_ndim == 2 else out_shape[0]
    staging = np.memmap(staging_path, mode="w+", dtype=np.int64, shape=out_shape)
    try:
        for z_index in range(z_count):
            superpixels_plane = superpixel_source.read_plane(z_index)
            projected = project_superpixel_plane(
                superpixels_plane, lut, background_value
            )
            if out_ndim == 2:
                staging[...] = projected
            else:
                staging[z_index] = projected
        staging.flush()
    finally:
        mmap_handle = getattr(staging, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()
        del staging


def _unlink_staging_path(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _close_staging_path(holder: list[Path | None]) -> None:
    """Release callback: unlink the staging file referenced by ``holder``."""
    path = holder[0]
    holder[0] = None
    _unlink_staging_path(path)


class _StagingGroup:
    """Failure-cleanup scope for one timepoint task run.

    A failure aborts only the unpublished staging states belonging to the
    failing run/frame token; unrelated concurrent runs keep their handles.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._states: weakref.WeakSet[Any] = weakref.WeakSet()
        self._aborted = False

    @property
    def is_aborted(self) -> bool:
        with self._lock:
            return self._aborted

    def register(self, state: "_StreamingGaspState") -> None:
        abort_now = False
        with self._lock:
            if self._aborted:
                abort_now = True
            else:
                self._states.add(state)
        if abort_now:
            state.abort("discarded after an earlier timepoint failure")

    def abort(self, reason: str) -> None:
        with self._lock:
            self._aborted = True
            states = list(self._states)
        for state in states:
            try:
                state.abort(reason)
            except Exception:  # pragma: no cover - cleanup must not mask failure
                logger.debug(
                    "failed to discard streaming GASP staging after failure",
                    exc_info=True,
                )

    def exhaust_other_staging(self, keep: "_StreamingGaspState") -> None:
        with self._lock:
            if self._aborted:
                return
            states = list(self._states)
        for state in states:
            if state is keep:
                continue
            try:
                state.exhaust()
            except Exception:  # pragma: no cover - cleanup must not mask solve
                logger.debug(
                    "failed to release superseded streaming GASP staging",
                    exc_info=True,
                )


class _StreamingGaspState:
    """Runtime-only staged output state for one timepoint lazy result.

    The state is created at graph construction so it can be attached to the
    result's ``_panseg_runtime_resources`` (never serialized) before compute.
    The staging file path is attached after pass 2 succeeds.  A
    ``ResourceOwner``/``ResourceLease`` pair owns the file: releasing the
    result's runtime resource, dropping the lazy output (lease finalizer), or
    failure/cancellation unlinks the file.  A single complete plane sweep
    without repeated requests auto-releases the file after its last plane.
    Repeated bounded plane requests (for example sub-plane export writer
    blocks) keep the seekable file alive until explicit release/GC for both
    sequential and composite results.  Single-plane YX results retain the file
    until release/GC because a repeated sub-plane request cannot be observed
    before the only plane is consumed.  When another timepoint in the same run
    starts solving, any such retained file is unlinked and the state is marked
    exhausted without becoming permanently released, so at most one staging
    file is live per run and sequential results can still be re-solved while
    composite results refuse re-solve structurally.  Reads after release,
    abort, or full/exhausted consumption raise a structured error and never
    return zero labels.
    """

    def __init__(
        self,
        task_name: str,
        shape: tuple[int, ...],
        n_planes: int,
        group: _StagingGroup,
        out_dtype: np.dtype | type = np.int64,
        retain_on_repeated_reads: bool = True,
        allow_resolve_after_exhaustion: bool = True,
    ):
        self.task_name = str(task_name)
        self.shape = tuple(int(size) for size in shape)
        self.n_planes = int(n_planes)
        self.out_dtype = np.dtype(out_dtype)
        self._retain_on_repeated_reads = bool(retain_on_repeated_reads)
        self._allow_resolve_after_exhaustion = bool(allow_resolve_after_exhaustion)
        self._group = group
        self._lock = threading.RLock()
        self._path_holder: list[Path | None] = [None]
        self._stage_owner: ResourceOwner | None = None
        self._stage_lease: ResourceLease | None = None
        self._released = False
        self._release_reason: str | None = None
        self._aborted = False
        self._abort_reason: str | None = None
        self._consumed = False
        self._remaining_planes = set(range(self.n_planes))
        self._read_planes: set[int] = set()
        self._repeated_read = False
        with self._lock:
            self._install_owner_locked()
        self._group.register(self)

    def __dask_tokenize__(self):
        return ("panseg-gasp-timepoint-state", id(self))

    def _install_owner_locked(self) -> None:
        holder = self._path_holder
        owner = ResourceOwner(lambda h=holder: _close_staging_path(h))
        lease = owner.retain()
        owner.release()
        self._stage_owner = owner
        self._stage_lease = lease

    def _unavailable_error_locked(self) -> StreamingUnsupportedError | None:
        if self._released:
            reason = self._release_reason or "released"
            return StreamingUnsupportedError(
                self.task_name,
                f"streaming GASP staging was {reason} and cannot be read; "
                "it must not be exposed as zero labels",
            )
        if self._aborted:
            reason = self._abort_reason or "discarded after a streaming GASP failure"
            return StreamingUnsupportedError(
                self.task_name,
                f"streaming GASP staging was aborted ({reason}) and cannot be "
                "read; it must not be exposed as zero labels",
            )
        return None

    @property
    def is_aborted(self) -> bool:
        with self._lock:
            return self._aborted

    @property
    def is_released(self) -> bool:
        with self._lock:
            return self._released

    @property
    def is_exhausted(self) -> bool:
        with self._lock:
            return self._consumed and not self._released and not self._aborted

    @property
    def is_permanently_unavailable(self) -> bool:
        with self._lock:
            return self._released or self._aborted

    def check_available_for_solve(self) -> None:
        with self._lock:
            error = self._unavailable_error_locked()
            if (
                error is None
                and self._consumed
                and self._path_holder[0] is None
                and not self._allow_resolve_after_exhaustion
            ):
                error = StreamingUnsupportedError(
                    self.task_name,
                    "streaming GASP staging was exhausted after all planes were "
                    "consumed and cannot be re-solved because the composite "
                    "superpixel staging was released; keep a retained staging "
                    "file for repeated reads or compute before release",
                )
        if error is not None:
            raise error

    def has_active_staging(self) -> bool:
        with self._lock:
            return (
                not self._released
                and not self._aborted
                and not self._consumed
                and self._path_holder[0] is not None
            )

    def attach_staging_path(self, path: Path) -> None:
        path = Path(path)
        with self._lock:
            error = self._unavailable_error_locked()
            if error is not None:
                _unlink_staging_path(path)
                raise error
            if self._path_holder[0] is not None and not self._consumed:
                # Another solve already published active staging; keep it and
                # discard this duplicate file without touching its path.
                _unlink_staging_path(path)
                return
            self._consumed = False
            self._remaining_planes = set(range(self.n_planes))
            self._read_planes = set()
            self._repeated_read = False
            if self._stage_lease is None or self._stage_lease.is_released:
                self._install_owner_locked()
            self._path_holder[0] = path

    def read_plane(self, index: int) -> np.ndarray:
        with self._lock:
            error = self._unavailable_error_locked()
            if error is not None:
                raise error
            if index < 0 or index >= self.n_planes:
                raise IndexError(f"staging plane {index} out of range")
            if self._consumed:
                raise StreamingUnsupportedError(
                    self.task_name,
                    f"streaming GASP staging plane {index} was already consumed; "
                    "an exhausted staged output must not expose zero labels",
                )
            path = self._path_holder[0]
            if path is None:
                raise StreamingUnsupportedError(
                    self.task_name,
                    "streaming GASP staging is unavailable before the timepoint "
                    "solve completed",
                )
            try:
                memmap = np.memmap(path, mode="r", dtype=np.int64, shape=self.shape)
            except FileNotFoundError as error_path:
                raise StreamingUnsupportedError(
                    self.task_name,
                    f"streaming GASP staging file for plane {index} is missing "
                    "(released, cancelled or failed); it must not be exposed "
                    "as zero labels",
                ) from error_path
            try:
                if len(self.shape) == 2:
                    result = np.array(memmap, dtype=self.out_dtype, copy=True)
                else:
                    result = np.array(memmap[index], dtype=self.out_dtype, copy=True)
            finally:
                mmap_handle = getattr(memmap, "_mmap", None)
                if mmap_handle is not None:
                    mmap_handle.close()
                del memmap
            return result

    def release_plane(self, index: int) -> None:
        lease: ResourceLease | None = None
        with self._lock:
            if (
                self._released
                or self._aborted
                or self._consumed
                or self._path_holder[0] is None
            ):
                return
            if index in self._read_planes:
                # A bounded consumer (for example streaming export with
                # sub-plane writer chunks) requested the same staged plane
                # again.  Keep the seekable staging file alive until explicit
                # release/GC instead of exhausting it after one full pass.
                self._repeated_read = True
            else:
                self._read_planes.add(index)
            self._remaining_planes.discard(index)
            keep_for_repeated = self._retain_on_repeated_reads and (
                self._repeated_read or self.n_planes == 1
            )
            if not self._remaining_planes and not keep_for_repeated:
                self._consumed = True
                lease = self._stage_lease
                self._stage_lease = None
        if lease is not None:
            lease.release()

    def release(self, reason: str = "released") -> None:
        path: Path | None = None
        lease: ResourceLease | None = None
        with self._lock:
            if self._released:
                return
            self._released = True
            self._release_reason = str(reason)
            lease = self._stage_lease
            self._stage_lease = None
            path = self._path_holder[0]
            self._path_holder[0] = None
        if lease is not None:
            lease.release()
        _unlink_staging_path(path)

    def abort(self, reason: str = "discarded after a streaming GASP failure") -> None:
        path: Path | None = None
        lease: ResourceLease | None = None
        with self._lock:
            if self._released:
                return
            if not self._aborted:
                self._aborted = True
                self._abort_reason = str(reason)
            lease = self._stage_lease
            self._stage_lease = None
            path = self._path_holder[0]
            self._path_holder[0] = None
        if lease is not None:
            lease.release()
        _unlink_staging_path(path)

    def abort_group(self, reason: str) -> None:
        self._group.abort(reason)

    def exhaust(self) -> None:
        """Unlink retained staging and mark this state exhausted, not released.

        Used when another timepoint in the same run starts solving: all planes
        of this timepoint have already been read via the timepoint barrier, so
        its retained staging file must not overlap the next timepoint's live
        staging file.  ``_consumed`` preserves read-after-exhaustion refusal
        and lets sequential results re-solve (or composite results raise their
        structured exhausted refusal when the private superpixel store is
        gone), unlike permanent explicit release/abort.
        """
        path: Path | None = None
        lease: ResourceLease | None = None
        with self._lock:
            if (
                self._released
                or self._aborted
                or self._consumed
                or self._path_holder[0] is None
            ):
                return
            self._consumed = True
            self._remaining_planes = set()
            self._read_planes.clear()
            self._repeated_read = False
            lease = self._stage_lease
            self._stage_lease = None
            path = self._path_holder[0]
            self._path_holder[0] = None
        if lease is not None:
            lease.release()
        _unlink_staging_path(path)

    def exhaust_other_timepoint_staging(self) -> None:
        """Exhaust any other live staging state in this timepoint-run group."""
        self._group.exhaust_other_staging(self)

    def prepare_timepoint_solve(self) -> None:
        """Check this state and drop superseded live staging before solving."""
        self.check_available_for_solve()
        self.exhaust_other_timepoint_staging()

    def cancel(self) -> None:
        self.release("cancelled")

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.release()


def _staging_group_for(timepoint_context: Any) -> _StagingGroup:
    if timepoint_context is None:
        return _StagingGroup()
    groups = getattr(timepoint_context, "staging_groups", None)
    if groups is None:
        groups = {}
        try:
            setattr(timepoint_context, "staging_groups", groups)
        except Exception:  # pragma: no cover - defensive for custom contexts
            return _StagingGroup()
    group = groups.get("streaming_gasp")
    if group is None:
        group = _StagingGroup()
        groups["streaming_gasp"] = group
    return group


def _solve_timepoint_task(
    superpixel_source: _PlaneSource,
    boundary_source: _PlaneSource,
    beta: float,
    post_minsize: int,
    gasp_linkage_criteria: str,
    task_name: str,
    streaming_enabled: bool,
    out_shape: tuple[int, ...],
    state: _StreamingGaspState,
    _previous_timepoint: Any = None,
    cleanup_state: Any = None,
) -> None:
    """Stage a marked lazy boundary once, then solve one timepoint."""
    with _GASP_SOLVE_LOCK:
        state.prepare_timepoint_solve()
        if state.has_active_staging():
            # A separate lazy compute request reuses the already staged output;
            # do not restage a lazy boundary source for repeated block reads.
            if cleanup_state is not None:
                try:
                    cleanup_state.release()
                except Exception:  # pragma: no cover - cleanup must not mask
                    logger.debug(
                        "failed to release task-private streaming GASP state",
                        exc_info=True,
                    )
            return None
        with _active_boundary_source(boundary_source, task_name) as active_boundary:
            return _solve_timepoint_core(
                superpixel_source,
                active_boundary,
                beta,
                post_minsize,
                gasp_linkage_criteria,
                task_name,
                streaming_enabled,
                out_shape,
                state,
                _previous_timepoint,
                cleanup_state,
            )


def _solve_timepoint_core(
    superpixel_source: _PlaneSource,
    boundary_source: _PlaneSource,
    beta: float,
    post_minsize: int,
    gasp_linkage_criteria: str,
    task_name: str,
    streaming_enabled: bool,
    out_shape: tuple[int, ...],
    state: _StreamingGaspState,
    _previous_timepoint: Any = None,
    cleanup_state: Any = None,
) -> None:
    """Run passes 0-2 for one timepoint and attach staging only on success."""
    state.prepare_timepoint_solve()
    try:
        with _GASP_SOLVE_LOCK:
            state.prepare_timepoint_solve()
            if state.has_active_staging():
                # A separate lazy compute request reuses the already staged output.
                return None
            try:
                features = _accumulate_from_sources(
                    superpixel_source,
                    boundary_source,
                    collect_bboxes=post_minsize > 0,
                    task_name=task_name,
                    streaming_enabled=streaming_enabled,
                )
                node_labels = _solve_gasp_node_labels(
                    features,
                    beta,
                    gasp_linkage_criteria,
                    task_name=task_name,
                )
                remapped_lut, background_value = _build_gasp_projection_lut(
                    node_labels, features, 0, task_name=task_name
                )
                node_component = None
                components: list[_GaspZeroComponent] = []
                if post_minsize > 0:
                    lut, node_component, components = _build_zero_components(
                        remapped_lut,
                        features,
                        int(post_minsize),
                        task_name=task_name,
                    )
                else:
                    lut = remapped_lut
                fd, path_string = tempfile.mkstemp(
                    prefix="panseg-gasp-", suffix=".staging"
                )
                os.close(fd)
                staging_path = Path(path_string)
                try:
                    _write_projection_staging(
                        superpixel_source,
                        out_shape,
                        lut,
                        background_value,
                        staging_path,
                    )
                    if post_minsize > 0 and node_component is not None:
                        _fill_post_minsize_components(
                            components,
                            superpixel_source=superpixel_source,
                            boundary_source=boundary_source,
                            node_component=node_component,
                            staging_path=staging_path,
                            out_shape=out_shape,
                            task_name=task_name,
                            streaming_enabled=streaming_enabled,
                        )
                    state.attach_staging_path(staging_path)
                    return None
                except BaseException:
                    _unlink_staging_path(staging_path)
                    raise
            except BaseException:
                if not state.is_permanently_unavailable:
                    state.abort("failed while solving streaming GASP timepoint")
                    state.abort_group(
                        "discarded after a streaming GASP timepoint failed"
                    )
                raise
    finally:
        if cleanup_state is not None:
            try:
                cleanup_state.release()
            except Exception:  # pragma: no cover - cleanup must not mask failure
                logger.debug(
                    "failed to release task-private streaming GASP state",
                    exc_info=True,
                )


def _read_staging_plane_task(
    state: _StreamingGaspState,
    index: int,
    _solve_token: Any = None,
    _previous_barrier: Any = None,
) -> np.ndarray:
    try:
        plane = state.read_plane(index)
    except BaseException:
        if not state.is_permanently_unavailable:
            state.abort("failed while reading a staged streaming GASP plane")
            state.abort_group("discarded after a streaming GASP plane read failed")
        raise
    state.release_plane(index)
    return plane


def _plane_release_token(_previous_barrier: Any, _plane: Any) -> None:
    """Serialized plane-read/barrier token with no retained pixel payload."""
    return None


def streaming_gasp(
    boundary_pmaps: Any,
    superpixels: Any,
    *,
    beta: float = 0.5,
    post_minsize: int = 0,
    gasp_linkage_criteria: str = "average",
    n_threads: int = 6,
    task_name: str = "clustering_segmentation_task",
    streaming_enabled: bool | None = None,
    timepoint_context: Any = None,
    cleanup_state: Any = None,
) -> da.Array:
    """Streaming GASP over a materialized superpixel and boundary source.

    Returns a lazy Dask array of shape ``YX`` or ``ZYX`` with dtype ``int64``
    when ``post_minsize == 0`` and ``uint32`` after post-minsize filtering.
    Constructing the graph performs metadata-only source/provenance/chunk
    checks and reads no pixels; computing it runs the bounded plane sweep,
    solver, staged projection and post-minsize component fill.  Components
    whose bounding box fits the budget use exact component-local seeded
    watershed; oversized components fall back to bounded checkerboard slabs or
    2D blocks, whose sequential parity passes may acceptably change the
    removed-pixel partition relative to eager (surviving labels stay exact and
    all removed pixels receive valid surviving labels without zeros).  The
    returned array carries runtime-only staging resources via
    ``_panseg_runtime_resources`` (non-serialized) that are inherited by
    derived ``PanSegImage`` results.
    """
    if streaming_enabled is None:
        streaming_enabled = is_streaming()
    if not isinstance(post_minsize, (int, np.integer)) or isinstance(
        post_minsize, bool
    ):
        raise StreamingUnsupportedError(
            task_name,
            f"post_minsize must be an integer, got {post_minsize!r}",
        )
    if int(post_minsize) < 0:
        raise StreamingUnsupportedError(
            task_name,
            f"post_minsize must be non-negative, got {post_minsize!r}",
        )
    post_minsize = int(post_minsize)
    if not (0.0 <= float(beta) <= 1.0):
        raise StreamingUnsupportedError(
            task_name,
            f"beta must be in [0, 1], got {beta!r}",
        )
    superpixel_source = _PlaneSource(superpixels, "superpixel layer", task_name)
    boundary_source = _PlaneSource(
        boundary_pmaps, "boundary probability map", task_name
    )
    if superpixel_source.shape != boundary_source.shape:
        raise ValueError(
            "The boundary probability map and the over-segmentation map "
            "should have the same shape."
        )
    out_ndim = superpixel_source.ndim
    if out_ndim not in (2, 3):
        raise StreamingUnsupportedError(
            task_name,
            "streaming GASP supports only YX and ZYX inputs, got shape "
            f"{superpixel_source.shape}",
        )
    out_shape = tuple(superpixel_source.shape)
    n_planes = 1 if out_ndim == 2 else int(out_shape[0])
    # 'n_threads' is accepted for signature parity with eager GASP; the
    # bioimage-cpp GASP backend ignores it and the plane sweep is sequential.
    del n_threads

    previous_timepoint = (
        getattr(timepoint_context, "previous", None)
        if timepoint_context is not None
        else None
    )
    group = _staging_group_for(timepoint_context)
    result_dtype = np.dtype(np.uint32) if post_minsize > 0 else np.dtype(np.int64)
    state = _StreamingGaspState(
        task_name,
        out_shape,
        n_planes,
        group,
        out_dtype=result_dtype,
        retain_on_repeated_reads=True,
        allow_resolve_after_exhaustion=cleanup_state is None,
    )
    solve_token = dask.delayed(_solve_timepoint_task, pure=False)(
        superpixel_source,
        boundary_source,
        float(beta),
        int(post_minsize),
        str(gasp_linkage_criteria),
        str(task_name),
        bool(streaming_enabled),
        out_shape,
        state,
        previous_timepoint,
        cleanup_state,
    )
    plane_delayed_tasks = []
    barrier = None
    for z_index in range(n_planes):
        plane_delayed = dask.delayed(_read_staging_plane_task, pure=False)(
            state, z_index, solve_token, barrier
        )
        plane_delayed_tasks.append(plane_delayed)
        barrier = dask.delayed(_plane_release_token, pure=False)(barrier, plane_delayed)
    if timepoint_context is not None:
        # Order the next timepoint's solve after every plane of this timepoint
        # has been read and its staging released, bounding live staging to one
        # file per run without gathering plane payloads into the token task.
        timepoint_context.previous = barrier
    if out_ndim == 2:
        result = da.from_delayed(
            plane_delayed_tasks[0], shape=out_shape, dtype=result_dtype
        )
    else:
        planes = [
            da.from_delayed(plane_delayed, shape=out_shape[1:], dtype=result_dtype)
            for plane_delayed in plane_delayed_tasks
        ]
        result = da.stack(planes, axis=0)
    source_resources = (
        []
        if cleanup_state is not None
        else collect_attached_runtime_resources((boundary_pmaps, superpixels))
    )
    result._panseg_runtime_resources = [*source_resources, state]
    return result


def check_clustering_segmentation_streaming(
    kwargs: Mapping[str, Any],
) -> WorkingSet:
    """Metadata-only streaming capability check for clustering segmentation.

    Validates the requested mode/parameters, materialized source provenance
    and plane-aligned chunk geometry before the task body or timepoint wrapper
    reads pixels.  The real GASP working unit (node range, edge count and
    per-plane scratch) is data-dependent and is checked after superpixel
    generation inside the task; at dispatch we enforce the one-node and
    one-plane scratch lower bound against the shared budget.
    """
    task_name = "clustering_segmentation_task"
    image = kwargs.get("image")
    over_segmentation = kwargs.get("over_segmentation")
    mode = kwargs.get("mode", "gasp")
    beta = kwargs.get("beta", 0.5)
    post_min_size = kwargs.get("post_min_size", 100)

    if mode != "gasp":
        raise StreamingUnsupportedError(
            task_name,
            f"streaming clustering segmentation supports only mode='gasp', "
            f"got {mode!r}; other modes have no bounded streaming "
            "implementation and are never fallen back to eager",
        )
    if image is None:
        raise StreamingUnsupportedError(
            task_name, "clustering segmentation requires an input image"
        )
    if over_segmentation is None:
        raise StreamingUnsupportedError(
            task_name,
            "streaming GASP requires an over_segmentation superpixel layer "
            "from a materialized source",
        )
    if getattr(image, "is_multichannel", False) or getattr(
        over_segmentation, "is_multichannel", False
    ):
        raise StreamingUnsupportedError(
            task_name,
            "multichannel images are not supported for clustering segmentation",
        )
    layout = getattr(image, "image_layout", None)
    layout_value = (
        str(getattr(layout, "value", layout)).upper() if layout is not None else None
    )
    spatial = getattr(layout, "spatial_axes", None)
    if spatial is None:
        spatial = (
            layout_value.replace("T", "").replace("C", "")
            if layout_value is not None
            else None
        )
    if spatial not in ("YX", "ZYX"):
        raise StreamingUnsupportedError(
            task_name,
            f"streaming GASP supports only YX and ZYX spatial layouts, got {spatial!r}",
        )
    if tuple(image.shape) != tuple(over_segmentation.shape):
        raise StreamingUnsupportedError(
            task_name,
            "the boundary probability map and the over-segmentation map "
            f"should have the same shape, got {tuple(image.shape)} and "
            f"{tuple(over_segmentation.shape)}",
        )
    semantic_type = getattr(over_segmentation, "semantic_type", None)
    if str(getattr(semantic_type, "value", semantic_type)) != "segmentation":
        raise StreamingUnsupportedError(
            task_name,
            "the input over_segmentation is not a segmentation map",
        )
    if not isinstance(post_min_size, (int, np.integer)) or isinstance(
        post_min_size, bool
    ):
        raise StreamingUnsupportedError(
            task_name,
            f"post_min_size must be an integer, got {post_min_size!r}",
        )
    if int(post_min_size) < 0:
        raise StreamingUnsupportedError(
            task_name,
            f"post_min_size must be non-negative, got {post_min_size!r}",
        )
    if not (0.0 <= float(beta) <= 1.0):
        raise StreamingUnsupportedError(
            task_name,
            f"beta must be in [0, 1], got {beta!r}",
        )
    decoded_source_bytes = 0
    for role, source_image in (
        ("boundary probability map", image),
        ("superpixel layer", over_segmentation),
    ):
        array = getattr(source_image, "lazy_data", source_image)
        if role == "boundary probability map" and _is_stageable_unet_boundary(array):
            decoded_source_bytes += _stageable_boundary_bytes(array, task_name)
            continue
        _validate_materialized_source(array, role, task_name)
        _validate_plane_chunk_alignment(array, role, task_name, layout=layout_value)
        decoded_source_bytes += _source_block_decode_bytes(array)
    plane_shape = (int(image.shape[-2]), int(image.shape[-1]))
    lower_bound = gasp_graph_working_set(
        1,
        0,
        collect_bboxes=int(post_min_size) > 0,
        plane_shape=plane_shape,
    )
    return WorkingSet(
        unit_name=(
            "streaming GASP superpixel graph lower bound (one superpixel node, "
            f"one {plane_shape[0]}x{plane_shape[1]} plane scratch and decoded "
            "source storage blocks)"
        ),
        decoded_input=decoded_source_bytes,
        task_scratch=lower_bound.total_bytes,
    )


__all__ = [
    "GaspRagFeatures",
    "accumulate_streaming_gasp_rag",
    "build_gasp_projection_lut",
    "check_clustering_segmentation_streaming",
    "check_gasp_component_bounding_box",
    "gasp_component_working_set",
    "gasp_graph_working_set",
    "project_superpixel_plane",
    "streaming_gasp",
]
