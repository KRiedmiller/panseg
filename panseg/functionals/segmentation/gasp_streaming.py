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
  lookup and staging; staging files are cleaned up on success and failure.

Seams reserved for ticket 33 (post-minsize filtering and composite aio task):

* :func:`accumulate_streaming_gasp_rag` always returns per-superpixel pixel
  counts and, with ``collect_bboxes=True``, per-superpixel half-open bounding
  boxes (:attr:`GaspRagFeatures.bbox_lower` / ``bbox_upper``);
* :func:`build_gasp_projection_lut` and :func:`project_superpixel_plane` are
  the shared node-label projection helpers;
* the staging write in :func:`_solve_timepoint_task` happens before the
  :class:`_StagingHandle` is published, leaving one place for ticket 33 to
  zero removed clusters and run component-local/checkerboard fill in the
  staging array;
* :func:`gasp_component_working_set` and
  :func:`check_gasp_component_bounding_box` check a component bounding box
  against the shared budget before reading or allocating it.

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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bioimage_cpp as bic  # type: ignore[import-not-found]
import dask  # type: ignore[import-not-found]
import dask.array as da  # type: ignore[import-not-found]
import numpy as np
from elf.segmentation import run_GASP  # type: ignore[import-not-found]

from panseg.core.lifetime import ResourceOwner
from panseg.core.streaming import (
    StreamingUnsupportedError,
    WorkingSet,
    check_working_set,
    execution_mode,
    host_memory_budget,
    is_streaming,
    remaining_host_memory,
)

logger = logging.getLogger(__name__)

# Conservative host-memory working-unit cost model for streaming GASP.
#
# These constants were calibrated with a small prototype (see the ticket-32
# implementation notes): on synthetic graphs the ELF/bioimage-cpp graph plus
# GASP solver peaked around ~160 B/node and ~230 B/edge, and the Python-side
# accumulation dictionary added roughly ~100 B/edge during pass 1.  The
# constants below deliberately round those measured peaks up so the shared
# admission check is conservative for graph nodes and edges.  The per-bbox
# number covers six int64 values per superpixel when ticket 33 requests
# bounding boxes.
_GASP_BYTES_PER_NODE = 192
_GASP_BYTES_PER_EDGE = 320
_GASP_BBOX_BYTES_PER_NODE = 48

# Ticket 33 component fill runs the seeded watershed on the bounding box plus
# a one-voxel halo.  Reuse the watershed per-voxel working-set estimate
# (threshold/marker/watershed temporaries) conservatively.
_GASP_COMPONENT_FILL_BYTES_PER_VOXEL = 64

# All GASP solves are serialized in this process so independent timepoints (or
# concurrent runs) never hold two graph solves at once; source reads, graph
# construction and pass 2 happen inside one working unit at a time.
_GASP_SOLVE_LOCK = threading.Lock()

# Private staging files are tracked weakly so a failure in any timepoint of a
# lazy graph (or a failed staged-plane read) discards all unpublished staged
# outputs instead of waiting for an uncomputed chunk lease to be collected.
_ACTIVE_STAGING_LOCK = threading.Lock()
_ACTIVE_STAGING_HANDLES: weakref.WeakSet[_StagingHandle] | None = None

_STRUCTURAL_TASK_FUNCTIONS = frozenset(
    {
        "getitem",
        "getter",
        "stack",
        "concatenate",
        "concatenate_shaped",
        "rechunk",
        "rechunk_merge",
        "partition",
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


def gasp_graph_working_set(
    node_range: int,
    edge_count: int,
    *,
    collect_bboxes: bool = False,
) -> WorkingSet:
    """Shared host-memory working unit of a streaming GASP graph."""
    if isinstance(node_range, bool) or not isinstance(node_range, int):
        raise TypeError("node_range must be an integer")
    if isinstance(edge_count, bool) or not isinstance(edge_count, int):
        raise TypeError("edge_count must be an integer")
    if node_range < 0 or edge_count < 0:
        raise ValueError("node_range and edge_count must be non-negative")
    node_bytes_per_node = _GASP_BYTES_PER_NODE
    if collect_bboxes:
        node_bytes_per_node += _GASP_BBOX_BYTES_PER_NODE
    task_scratch = node_range * node_bytes_per_node + edge_count * _GASP_BYTES_PER_EDGE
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


def _validate_materialized_source(
    array: Any,
    role: str,
    task_name: str,
) -> None:
    """Metadata-only refusal of lazy sources that recompute upstream work.

    A seekable materialized layer is either an eager NumPy array or a Dask
    array made only of materialized read/structural layers (``from_delayed``
    read blocks, aliases, slicing, concatenation/stacking and rechunking).
    Dask reduction/blockwise/elementwise layers or tasks depending on other
    lazy computations are refused before any pixel read: slicing a plane out
    of such a source would recompute the upstream work on every plane read.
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
    ]
    if non_materialized:
        preview = ", ".join(non_materialized[:3])
        raise StreamingUnsupportedError(
            task_name,
            f"{role} is not a seekable materialized source: lazy graph layer(s) "
            f"[{preview}] would recompute upstream work on each plane read; "
            "materialize or stage the source before streaming GASP",
        )

    try:
        graph = array.__dask_graph__()
        tasks = graph.to_dict() if hasattr(graph, "to_dict") else dict(graph)
    except Exception as error:  # pragma: no cover - defensive graph inspection
        raise StreamingUnsupportedError(
            task_name,
            f"{role} lazy source graph could not be inspected metadata-only: {error}",
        ) from error
    for key, task in tasks.items():
        func = getattr(task, "func", None)
        if func is None:
            continue
        dependencies = getattr(task, "dependencies", None)
        if not dependencies:
            continue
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
        if validate:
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
        self.array = array
        self.role = role
        self.task_name = task_name
        self.ndim = int(array.ndim)
        self.shape = tuple(int(size) for size in array.shape)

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
) -> None:
    """Deduplicate one plane/interface's edges and merge into the graph."""
    ua = np.asarray(ua)
    va = np.asarray(va)
    if ua.size == 0:
        return
    values = np.asarray(values)
    if values.shape != ua.shape:
        raise ValueError("affinity values and edge labels must have the same shape")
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
            used_nodes = gasp_graph_working_set(node_range, 0).total_bytes
            raise StreamingUnsupportedError(
                task_name,
                "streaming GASP edge count exceeds the incremental edge cap "
                f"of {edge_cap} edges for the remaining host memory budget "
                f"(attempted edge {len(edge_sums) + 1}, node range "
                f"{node_range} needs {used_nodes} bytes of {budget} bytes, "
                f"per-edge cost {_GASP_BYTES_PER_EDGE} bytes)",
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
    task_name: str,
    streaming_enabled: bool,
) -> int | None:
    """Check node range after superpixel scan and return the edge cap."""
    node_working_set = gasp_graph_working_set(
        node_range, 0, collect_bboxes=collect_bboxes
    )
    if not streaming_enabled:
        return None
    with execution_mode(True):
        check_working_set(
            task_name,
            node_working_set,
            context=(
                "after superpixel generation before graph or label arrays "
                f"are allocated (node range {node_range})"
            ),
        )
        node_bytes = node_working_set.total_bytes
        remaining = remaining_host_memory(node_bytes)
    return remaining // _GASP_BYTES_PER_EDGE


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

    edge_cap = _check_node_range_budget(
        node_range,
        collect_bboxes=collect_bboxes,
        task_name=task_name,
        streaming_enabled=streaming_enabled,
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
    if collect_bboxes:
        spatial_ndim = 3 if superpixels_source.ndim == 3 else 2
        initial_lower = (
            np.array([z_count, plane_shape[0], plane_shape[1]], dtype=np.int64)
            if spatial_ndim == 3
            else np.array([plane_shape[0], plane_shape[1]], dtype=np.int64)
        )
        bbox_lower = np.broadcast_to(initial_lower, (node_range, spatial_ndim)).copy()
        bbox_upper = np.zeros((node_range, spatial_ndim), dtype=np.int64)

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
    return _accumulate_from_sources(
        superpixel_source,
        boundary_source,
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
) -> tuple[np.ndarray, int | None]:
    """Build the superpixel-to-output lookup table and eager background rule.

    Reproduces eager GASP's output rule when ``-1`` background is present:
    background pixels restore to ``0``, and if a zero-valued solver cluster is
    present it is remapped to ``max_label + 1`` (with the existing warning).
    """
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
    return lut, background_value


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


class _StagingHandle:
    """Task-private seekable staging file with lease-based cleanup."""

    def __init__(
        self,
        path: Path,
        shape: tuple[int, ...],
        n_planes: int,
    ):
        self.path = Path(path)
        self.shape = tuple(shape)
        self.n_planes = int(n_planes)
        self._lock = threading.Lock()
        self._aborted = False
        self._leases: list[Any] | None = None
        owner = ResourceOwner(self._unlink)
        leases: list[Any] = [owner.retain() for _ in range(self.n_planes)]
        owner.release()
        self._leases = leases
        global _ACTIVE_STAGING_HANDLES
        with _ACTIVE_STAGING_LOCK:
            if _ACTIVE_STAGING_HANDLES is None:
                _ACTIVE_STAGING_HANDLES = weakref.WeakSet()
            _ACTIVE_STAGING_HANDLES.add(self)

    def _unlink(self) -> None:
        with _ACTIVE_STAGING_LOCK:
            if _ACTIVE_STAGING_HANDLES is not None:
                _ACTIVE_STAGING_HANDLES.discard(self)
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass

    @property
    def is_aborted(self) -> bool:
        with self._lock:
            return self._aborted

    @property
    def plane_shape(self) -> tuple[int, ...]:
        return self.shape if len(self.shape) == 2 else self.shape[1:]

    def read_plane(self, index: int) -> np.ndarray:
        if index < 0 or index >= self.n_planes:
            raise IndexError(f"staging plane {index} out of range")
        memmap = np.memmap(self.path, mode="r", dtype=np.int64, shape=self.shape)
        try:
            if len(self.shape) == 2:
                result = np.array(memmap, dtype=np.int64, copy=True)
            else:
                result = np.array(memmap[index], dtype=np.int64, copy=True)
        finally:
            mmap_handle = getattr(memmap, "_mmap", None)
            if mmap_handle is not None:
                mmap_handle.close()
            del memmap
        return result

    def release_plane(self, index: int) -> None:
        with self._lock:
            if self._leases is None or index >= len(self._leases):
                return
            lease = self._leases[index]
            self._leases[index] = None
        if lease is not None:
            lease.release()

    def abort(self) -> None:
        with self._lock:
            self._aborted = True
            leases = self._leases
            self._leases = [None] * self.n_planes if leases is not None else None
        if leases is not None:
            for lease in leases:
                if lease is not None:
                    lease.release()
        self._unlink()


def _abort_active_staging() -> None:
    """Discard all currently unpublished private staging files."""
    with _ACTIVE_STAGING_LOCK:
        handles = (
            list(_ACTIVE_STAGING_HANDLES) if _ACTIVE_STAGING_HANDLES is not None else []
        )
    for handle in handles:
        try:
            handle.abort()
        except Exception:  # pragma: no cover - cleanup must not mask failure
            logger.debug("failed to discard GASP staging after failure", exc_info=True)


def _solve_timepoint_task(
    superpixel_source: _PlaneSource,
    boundary_source: _PlaneSource,
    beta: float,
    post_minsize: int,
    gasp_linkage_criteria: str,
    task_name: str,
    streaming_enabled: bool,
    out_shape: tuple[int, ...],
    _previous_timepoint: Any = None,
) -> _StagingHandle:
    """Run passes 0-2 for one timepoint and publish only on full success."""
    with _GASP_SOLVE_LOCK:
        try:
            if post_minsize > 0:
                raise StreamingUnsupportedError(
                    task_name,
                    "streaming GASP post_minsize filtering is deferred to ticket "
                    "33; pass post_minsize=0",
                )
            features = _accumulate_from_sources(
                superpixel_source,
                boundary_source,
                collect_bboxes=False,
                task_name=task_name,
                streaming_enabled=streaming_enabled,
            )
            node_labels = _solve_gasp_node_labels(
                features,
                beta,
                gasp_linkage_criteria,
                task_name=task_name,
            )
            lut, background_value = build_gasp_projection_lut(node_labels, features)
            out_ndim = len(out_shape)
            n_planes = 1 if out_ndim == 2 else int(out_shape[0])
            fd, path_string = tempfile.mkstemp(prefix="panseg-gasp-", suffix=".staging")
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
                # Ticket 33 seam: before publishing the staged timepoint output,
                # zero clusters below post_minsize and fill removed components in
                # this private staging file using features.pixel_counts/bboxes and
                # RAG edges.  Only after that succeeds do we create the handle.
                return _StagingHandle(staging_path, out_shape, n_planes)
            except BaseException:
                try:
                    staging_path.unlink()
                except FileNotFoundError:
                    pass
                raise
        except BaseException:
            _abort_active_staging()
            raise


def _read_staging_plane_task(
    handle: _StagingHandle,
    index: int,
) -> np.ndarray:
    try:
        if handle.is_aborted:
            return np.zeros(handle.plane_shape, dtype=np.int64)
        plane = handle.read_plane(index)
    except FileNotFoundError:
        if handle.is_aborted:
            return np.zeros(handle.plane_shape, dtype=np.int64)
        handle.abort()
        _abort_active_staging()
        raise
    except BaseException:
        handle.abort()
        _abort_active_staging()
        raise
    finally:
        handle.release_plane(index)
    return plane


def _timepoint_done_token(_handle: _StagingHandle) -> None:
    """Lightweight dependency token ordering lazy solves of one timepoint run."""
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
) -> da.Array:
    """Streaming GASP over a materialized superpixel and boundary source.

    Returns a lazy Dask array of shape ``YX`` or ``ZYX`` with dtype ``int64``
    when ``post_minsize == 0``.  Constructing the graph performs metadata-only
    source checks and reads no pixels; computing it runs the bounded plane
    sweep, solver and staged projection.
    """
    if streaming_enabled is None:
        streaming_enabled = is_streaming()
    if post_minsize > 0:
        raise StreamingUnsupportedError(
            task_name,
            "streaming GASP post_minsize filtering is deferred to ticket 33; "
            "pass post_minsize=0",
        )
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
    # 'n_threads' is accepted for signature parity with eager GASP; the
    # bioimage-cpp GASP backend ignores it and the plane sweep is sequential.
    del n_threads

    previous_timepoint = (
        getattr(timepoint_context, "previous", None)
        if timepoint_context is not None
        else None
    )
    handle_delayed = dask.delayed(_solve_timepoint_task, pure=False)(
        superpixel_source,
        boundary_source,
        float(beta),
        int(post_minsize),
        str(gasp_linkage_criteria),
        str(task_name),
        bool(streaming_enabled),
        out_shape,
        previous_timepoint,
    )
    if timepoint_context is not None:
        timepoint_context.previous = dask.delayed(_timepoint_done_token, pure=False)(
            handle_delayed
        )
    if out_ndim == 2:
        plane_delayed = dask.delayed(_read_staging_plane_task, pure=False)(
            handle_delayed, 0
        )
        return da.from_delayed(plane_delayed, shape=out_shape, dtype=np.int64)
    planes = [
        da.from_delayed(
            dask.delayed(_read_staging_plane_task, pure=False)(handle_delayed, z_index),
            shape=out_shape[1:],
            dtype=np.int64,
        )
        for z_index in range(out_shape[0])
    ]
    return da.stack(planes, axis=0)


def check_clustering_segmentation_streaming(
    kwargs: Mapping[str, Any],
) -> WorkingSet:
    """Metadata-only streaming capability check for clustering segmentation.

    Validates the requested mode/parameters and materialized source structure
    before the task body or timepoint wrapper reads pixels.  The real GASP
    working unit (node range and edge count) is data-dependent and is checked
    after superpixel generation inside the task; at dispatch we only enforce
    that even the smallest possible graph can fit the shared budget.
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
    if post_min_size > 0:
        raise StreamingUnsupportedError(
            task_name,
            "streaming GASP post_min_size filtering is deferred to ticket 33; "
            "pass post_min_size=0 for the bounded GASP path",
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
    spatial = getattr(layout, "spatial_axes", None)
    if spatial is None:
        spatial = str(layout).replace("T", "").replace("C", "") if layout else None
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
    if not (0.0 <= float(beta) <= 1.0):
        raise StreamingUnsupportedError(
            task_name,
            f"beta must be in [0, 1], got {beta!r}",
        )
    for role, source_image in (
        ("boundary probability map", image),
        ("superpixel layer", over_segmentation),
    ):
        array = getattr(source_image, "lazy_data", source_image)
        _validate_materialized_source(array, role, task_name)
    return WorkingSet(
        unit_name=("streaming GASP superpixel graph lower bound (one superpixel node)"),
        task_scratch=_GASP_BYTES_PER_NODE,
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
