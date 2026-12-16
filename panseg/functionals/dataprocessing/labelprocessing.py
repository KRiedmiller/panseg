from dataclasses import dataclass

import numpy as np
from skimage import measure  # lazy


def relabel_segmentation(
    segmentation_image: np.ndarray, background: int | None = None
) -> np.ndarray:
    r"""
    Relabels contiguously a segmentation image, non-touching instances with same id will be relabeled differently.
    To be noted that measure.label is different from ndimage.label.

    1-connectivity     2-connectivity     diagonal connection close-up

         [ ]           [ ]  [ ]  [ ]             [ ]
          |               \  |  /                 |  <- hop 2
    [ ]--[x]--[ ]      [ ]--[x]--[ ]        [x]--[ ]
          |               /  |  \             hop 1
         [ ]           [ ]  [ ]  [ ]

    Args:
        segmentation_image (np.ndarray): A 2D or 3D segmentation image where connected components represent different instances.
        background (int | None, optional): Label of the background. If None, the function will assume the background
                                           label is 0. Default is None.

    Returns:
        np.ndarray: A relabeled segmentation image where each connected component is assigned a unique integer label.
    """
    relabeled_segmentation = measure.label(
        segmentation_image,
        background=background,
        return_num=False,
        connectivity=None,
    )
    assert isinstance(relabeled_segmentation, np.ndarray)
    return relabeled_segmentation


def get_largest_instance_id(
    segmentation: np.ndarray, include_zero: bool = False
) -> int:
    """
    Returns the label of the largest instance in the segmentation image based on pixel count.

    Args:
        segmentation (np.ndarray): A 2D or 3D segmentation image.
        include_zero (bool, optional): Whether to include the background (label 0) in the computation.
                                       Default is False.

    Returns:
        int: The label of the largest instance in the segmentation image.
    """
    instance_ids, counts = np.unique(segmentation, return_counts=True)

    if not include_zero and 0 in instance_ids:
        instance_ids = instance_ids[1:]
        counts = counts[1:]

    largest_instance_index = np.argmax(counts)
    largest_instance_id = instance_ids[largest_instance_index]

    return largest_instance_id


def set_biggest_instance_to_value(
    segmentation_image: np.ndarray, value: int = 0, instance_could_be_zero: bool = False
) -> np.ndarray:
    """
    Sets the largest segment in the segmentation image to a specified value.

    This function identifies the largest connected component (by pixel count) in the segmentation image and
    replaces its label with the specified value. Note that if the new value already exists in the image, it
    could lead to ambiguous labels.

    Args:
        segmentation_image (np.ndarray): A 2D or 3D numpy array representing an instance segmentation.
        value (int, optional): The value to assign to the largest segment. Default is 0.
        instance_could_be_zero (bool, optional): If True, treats label 0 as a valid instance label rather than background.
                                                 In this case, 1 is added to all labels before processing. Default is False.

    Returns:
        np.ndarray: The segmentation image with the largest instance set to `value`.
    """
    largest_label = get_largest_instance_id(
        segmentation_image, include_zero=instance_could_be_zero
    )
    modified_segmentation_image = np.where(
        segmentation_image == largest_label, value, segmentation_image
    )

    return modified_segmentation_image


def set_biggest_instance_to_zero(
    segmentation_image: np.ndarray, instance_could_be_zero: bool = False
) -> np.ndarray:
    """
    Sets the largest segment in the segmentation image to zero.

    This function identifies the largest connected component (by pixel count) in the segmentation image and
    replaces its label with zero. By default, label 0 is considered the background, but this can be altered
    with the `instance_could_be_zero` parameter.

    Args:
        segmentation_image (np.ndarray): A 2D or 3D numpy array representing an instance segmentation.
        instance_could_be_zero (bool, optional): If True, treats label 0 as a valid instance label. Default is False.

    Returns:
        np.ndarray: The segmentation image with the largest instance set to 0.
    """
    return set_biggest_instance_to_value(
        segmentation_image, value=0, instance_could_be_zero=instance_could_be_zero
    )


def set_value_to_value(
    segmentation_image: np.ndarray, value: int = 0, new_value: int = 0
) -> np.ndarray:
    """
    Replaces all occurrences of a specific value in the segmentation image with a new value.

    Args:
        segmentation_image (np.ndarray): A 2D or 3D numpy array representing an instance segmentation.
        value (int, optional): The value to be replaced. Default is 0.
        new_value (int, optional): The new value to assign in place of the specified value. Default is 0.

    Returns:
        np.ndarray: A segmentation image where all occurrences of `value` have been replaced with `new_value`.
    """
    return np.where(segmentation_image == value, new_value, segmentation_image)


def set_background_to_value(
    segmentation_image: np.ndarray, value: int = 0
) -> np.ndarray:
    """
    Sets all occurrences of the background (label 0) in the segmentation image to a new value.

    Args:
        segmentation_image (np.ndarray): A 2D or 3D numpy array representing an instance segmentation.
        value (int, optional): The value to assign to the background. Default is 0.

    Returns:
        np.ndarray: A segmentation image where all background pixels (originally 0) are set to `value`.
    """
    return np.where(segmentation_image == 0, value, segmentation_image)


# --- Bounded streaming label transforms -------------------------------------
#
# Both streaming biggest-instance removal and foreground-probability filtering
# are two-pass bounded transforms:
#
#   pass 1  reduce bounded source blocks into a sparse per-label statistics
#           table (counts, and float64 foreground sums where needed);
#   pass 2  rewrite bounded output blocks through a sparse old-to-new lookup
#           table into a lazy staged output array.
#
# A Dask graph is constructed without reading pixels. The statistics pass is a
# single delayed task shared by all outputs of a transform (the foreground task
# builds its kept and removed remap graphs from the same statistics table), and
# every working-set decision before allocation goes through the shared streaming
# budget check. No full-volume materialization or disk spilling is used.


@dataclass(frozen=True)
class _LabelBlockPlan:
    boundaries: tuple[tuple[int, ...], ...]
    chunks: tuple[tuple[int, ...], ...]
    block_voxels: int


@dataclass(frozen=True)
class _LabelStatistics:
    labels: np.ndarray
    counts: np.ndarray
    sums: np.ndarray | None
    entry_bytes: int

    @property
    def nbytes(self) -> int:
        return int(self.labels.size) * self.entry_bytes


@dataclass(frozen=True)
class _SparseLookup:
    old_labels: np.ndarray
    new_labels: np.ndarray
    identity_fallback: bool
    nbytes: int


def _label_dependency_helpers():
    # Imported lazily so importing the dataprocessing package from
    # panseg.core.image never creates a core <-> functionals import cycle.
    from panseg.functionals.dataprocessing.dataprocessing import (
        _aligned_lazy_array,
        _array_chunk_boundaries,
        _chunks_from_boundaries,
        _iter_boundary_selections,
        _LazyArrayVolume,
        _read_lazy_block,
        _union_boundaries,
    )

    return (
        _LazyArrayVolume,
        _aligned_lazy_array,
        _array_chunk_boundaries,
        _chunks_from_boundaries,
        _iter_boundary_selections,
        _read_lazy_block,
        _union_boundaries,
    )


def _stats_entry_bytes(label_dtype: np.dtype, *, with_sums: bool) -> int:
    return int(np.dtype(label_dtype).itemsize) + 8 + (8 if with_sums else 0)


def _lookup_entry_bytes(label_dtype: np.dtype, output_dtype: np.dtype) -> int:
    return int(np.dtype(label_dtype).itemsize) + int(np.dtype(output_dtype).itemsize)


def _biggest_output_dtype(label_dtype: np.dtype) -> np.dtype:
    """Metadata-only output dtype of eager ``np.where(seg == largest, 0, seg)``.

    Integer label dtypes are preserved, while a bool segmentation is promoted
    to NumPy's integer result type for the Python scalar ``0`` (int64 on this
    platform), matching eager ``set_biggest_instance_to_zero``.
    """
    probe = np.empty(0, dtype=np.dtype(label_dtype))
    condition = np.empty(0, dtype=bool)
    return np.dtype(np.where(condition, 0, probe).dtype)


def _foreground_label_dtype_streaming_refusal(dtype) -> str | None:
    """Return a structured refusal reason for unsupported foreground dtypes.

    Unsigned integer labels are supported. Non-integer labels are refused as
    eager ``relabel_sequential`` does. Signed integer labels are refused in
    streaming mode because eager ``relabel_sequential`` changes the output
    dtype when the number of distinct labels saturates the signed range (for
    example int8 with all 127 nonzero labels becomes uint8) and that count is
    data-dependent, so it cannot be predicted metadata-only before building a
    lazy Dask output graph.
    """
    dtype = np.dtype(dtype)
    if not np.issubdtype(dtype, np.integer):
        return (
            "segmentation labels must have an integer dtype for foreground "
            f"probability filtering, got {dtype}"
        )
    if np.issubdtype(dtype, np.signedinteger):
        return (
            "signed integer segmentation labels are not supported for streaming "
            "foreground probability filtering: eager relabel_sequential upcasts "
            "saturated signed labels (for example int8 with all 127 nonzero "
            "labels to uint8), which cannot be predicted metadata-only; got "
            f"{dtype}. Use an unsigned integer dtype or eager mode."
        )
    return None


def _reduction_scratch_bytes(
    block_voxels: int, label_itemsize: int, *, foreground: bool
) -> int:
    # Bounded per-block temporary storage for unique/inverse/sum reductions.
    # np.unique(return_counts=True) internally holds labels, an inverse/count
    # index and mask temporaries (~2*itemsize+17 bytes per voxel); the
    # foreground path additionally keeps return_inverse (~3*itemsize+25).
    # Charge conservative per-voxel bounds with fixed headroom.
    label_itemsize = int(label_itemsize)
    if foreground:
        return int(block_voxels) * (3 * label_itemsize + 32)
    return int(block_voxels) * (2 * label_itemsize + 32)


def _apply_scratch_bytes(block_voxels: int, output_itemsize: int) -> int:
    # _apply_sparse_lookup_block holds, per voxel: positions (int64, 8),
    # clipped positions (int64, 8), found (bool, 1), mapped labels (output
    # itemsize) and the np.where result (output itemsize): 17 + 2*itemsize.
    return int(block_voxels) * (17 + 2 * int(output_itemsize))


def _block_scratch_bytes(
    block_voxels: int,
    label_itemsize: int,
    output_itemsize: int,
    *,
    foreground: bool,
    output_count: int = 1,
) -> int:
    reduction_scratch = _reduction_scratch_bytes(
        block_voxels, label_itemsize, foreground=foreground
    )
    apply_scratch = _apply_scratch_bytes(block_voxels, output_itemsize)
    if output_count > 1:
        # Foreground kept and removed output blocks can be applied
        # concurrently, so each may hold its own apply temporaries.
        apply_scratch *= int(output_count)
    return max(reduction_scratch, apply_scratch)


def _label_block_plan(
    arrays,
    *,
    time_axes: tuple[int | None, ...] | None = None,
) -> _LabelBlockPlan:
    """Metadata-only union block grid for one label transform."""
    (
        _LazyArrayVolume,
        _aligned_lazy_array,
        _array_chunk_boundaries,
        _chunks_from_boundaries,
        _iter_boundary_selections,
        _read_lazy_block,
        _union_boundaries,
    ) = _label_dependency_helpers()
    arrays = list(arrays)
    if not arrays:
        raise ValueError("label transform needs at least one input array")
    if time_axes is None:
        time_axes = (None,) * len(arrays)
    if len(time_axes) != len(arrays):
        raise ValueError("time_axes must match the number of input arrays")
    boundary_sets = []
    for array, time_axis in zip(arrays, time_axes, strict=True):
        if time_axis is not None:
            ndim = len(array.shape)
            if not -ndim <= time_axis < ndim:
                raise ValueError(f"time axis {time_axis} is out of range")
        boundary_sets.append(_array_chunk_boundaries(array, drop_axis=time_axis))
    boundaries = _union_boundaries(boundary_sets)
    chunks = _chunks_from_boundaries(boundaries)
    block_voxels = 1
    for axis_chunks in chunks:
        if len(axis_chunks) == 0:
            continue
        block_voxels *= max(int(size) for size in axis_chunks)
    return _LabelBlockPlan(
        boundaries=boundaries, chunks=chunks, block_voxels=int(block_voxels)
    )


def _label_transform_memory_components(
    arrays,
    *,
    time_axes: tuple[int | None, ...],
    foreground: bool,
):
    from panseg.core.streaming import max_chunk_bytes

    plan = _label_block_plan(arrays, time_axes=time_axes)
    label_dtype = np.dtype(arrays[0].dtype)
    if foreground:
        output_dtype = label_dtype
        output_count = 2
    else:
        output_dtype = _biggest_output_dtype(label_dtype)
        output_count = 1
    output_block_bytes = plan.block_voxels * int(output_dtype.itemsize)
    decoded_input = 0
    for array, time_axis in zip(arrays, time_axes, strict=True):
        drop_axes = (int(time_axis),) if time_axis is not None else ()
        decoded_input += int(max_chunk_bytes(array, drop_axes=drop_axes))
    block_scratch = _block_scratch_bytes(
        plan.block_voxels,
        int(label_dtype.itemsize),
        int(output_dtype.itemsize),
        foreground=foreground,
        output_count=output_count,
    )
    return {
        "plan": plan,
        "label_dtype": label_dtype,
        "output_dtype": output_dtype,
        "output_count": output_count,
        "output_block_bytes": output_block_bytes,
        "decoded_input": decoded_input,
        "block_scratch": block_scratch,
    }


def label_transform_working_set(
    arrays,
    *,
    time_axes: tuple[int | None, ...] | None = None,
    foreground: bool = False,
):
    """Declared streaming working unit for one label transform.

    Metadata-only: computes the union block grid, the largest decoded source
    chunk(s), the output block byte size(s) and bounded per-block reduction and
    apply temporaries. For foreground filtering both compacted outputs and
    their two lookup tables can be live concurrently, so both output blocks
    and both apply scratch sets are charged. Data-dependent sparse table and
    lookup bytes (including merge transient working memory) are rechecked
    against the same shared budget inside the delayed statistics/lookup tasks
    before those allocations.
    """
    from panseg.core.streaming import WorkingSet

    arrays = list(arrays)
    if time_axes is None:
        time_axes = (None,) * len(arrays)
    components = _label_transform_memory_components(
        arrays, time_axes=tuple(time_axes), foreground=foreground
    )
    return WorkingSet(
        unit_name=(
            "one label-transform output block per output plus sparse table/lookups"
        ),
        decoded_input=components["decoded_input"],
        output_buffers=components["output_block_bytes"] * components["output_count"],
        task_scratch=components["block_scratch"],
    )


class _LabelTransformBudget:
    """Runtime recheck of the declared working unit before each allocation."""

    def __init__(
        self,
        *,
        task_name: str,
        streaming_enabled: bool,
        decoded_input: int,
        output_buffers: int,
        block_scratch: int,
        lookup_count: int = 1,
    ):
        self.task_name = str(task_name)
        self.streaming_enabled = bool(streaming_enabled)
        self.decoded_input = int(decoded_input)
        self.output_buffers = int(output_buffers)
        self.block_scratch = int(block_scratch)
        self.lookup_count = int(lookup_count)

    def __dask_tokenize__(self):
        return (
            "panseg-label-transform-budget",
            self.task_name,
            self.streaming_enabled,
            self.decoded_input,
            self.output_buffers,
            self.block_scratch,
            self.lookup_count,
        )

    def check(
        self,
        *,
        table_bytes: int = 0,
        lookup_bytes: int = 0,
        transient_bytes: int = 0,
        context: str | None = None,
    ) -> None:
        if not self.streaming_enabled:
            return
        from panseg.core.streaming import (
            WorkingSet,
            check_working_set,
            execution_mode,
        )

        working_set = WorkingSet(
            unit_name=(
                "one label-transform output block per output plus sparse label "
                "statistics table/lookups"
            ),
            decoded_input=self.decoded_input,
            output_buffers=self.output_buffers,
            task_scratch=(
                self.block_scratch
                + int(table_bytes)
                + int(lookup_bytes) * self.lookup_count
                + int(transient_bytes)
            ),
        )
        with execution_mode(True):
            check_working_set(self.task_name, working_set, context=context)


def _budget_for_arrays(
    arrays,
    *,
    task_name: str,
    foreground: bool,
) -> _LabelTransformBudget:
    from panseg.core.streaming import is_streaming

    arrays = list(arrays)
    components = _label_transform_memory_components(
        arrays,
        time_axes=(None,) * len(arrays),
        foreground=foreground,
    )
    return _LabelTransformBudget(
        task_name=task_name,
        streaming_enabled=is_streaming(),
        decoded_input=components["decoded_input"],
        output_buffers=components["output_block_bytes"] * components["output_count"],
        block_scratch=components["block_scratch"],
        lookup_count=components["output_count"],
    )


class _SparseLabelStats:
    """Sorted sparse per-label count/sum table, grown block by block."""

    def __init__(self, label_dtype: np.dtype, *, with_sums: bool):
        self._label_dtype = np.dtype(label_dtype)
        self._with_sums = bool(with_sums)
        self.entry_bytes = _stats_entry_bytes(self._label_dtype, with_sums=with_sums)
        self.labels = np.empty(0, dtype=self._label_dtype)
        self.counts = np.empty(0, dtype=np.int64)
        self.sums = np.empty(0, dtype=np.float64) if self._with_sums else None

    @property
    def label_count(self) -> int:
        return int(self.labels.size)

    @property
    def nbytes(self) -> int:
        return int(self.labels.size) * self.entry_bytes

    @property
    def label_itemsize(self) -> int:
        return int(self._label_dtype.itemsize)

    def table_bytes(self, label_count: int) -> int:
        return int(label_count) * self.entry_bytes

    def merged_label_count_working_bytes(
        self, old_label_count: int, new_label_count: int
    ) -> int:
        """Peak bytes held while computing the merged label count.

        Includes the old table, the new block's per-label arrays, and the
        searchsorted/clipped/equality temporaries allocated by
        :meth:`merged_label_count`. Checked before that allocation.
        """
        old_table = self.table_bytes(old_label_count)
        new_block = self.table_bytes(new_label_count)
        search_work = int(new_label_count) * (8 + 8 + self.label_itemsize + 1 + 1 + 1)
        return old_table + new_block + search_work

    def merge_working_bytes(
        self,
        old_label_count: int,
        new_label_count: int,
        merged_label_count: int,
    ) -> int:
        """Peak bytes held during :meth:`merge`.

        Charges the old table, the new block's per-label arrays, the merged
        replacement table, np.union1d concatenate/sort temporaries, and the
        per-merged-label search/found/count/sum arrays plus indexed gather
        temporaries. This is checked before ``merge`` allocates them so
        growing the sparse table cannot exceed the admitted budget mid-merge.
        """
        old_table = self.table_bytes(old_label_count)
        if new_label_count == 0:
            return old_table
        new_block = self.table_bytes(new_label_count)
        merged_table = self.table_bytes(merged_label_count)
        union_work = (
            int(old_label_count) + int(new_label_count)
        ) * self.label_itemsize * 2 + int(merged_label_count) * self.label_itemsize
        per_entry = (
            4 * 8 + 2 + 8 + (8 if self._with_sums else 0) + self.label_itemsize + 16
        )
        merge_work = int(merged_label_count) * per_entry
        return old_table + new_block + merged_table + union_work + merge_work

    def merged_label_count(self, new_labels: np.ndarray) -> int:
        old_labels = self.labels
        if new_labels.size == 0:
            return int(old_labels.size)
        if old_labels.size == 0:
            return int(new_labels.size)
        positions = np.searchsorted(old_labels, new_labels)
        clipped = np.minimum(positions, old_labels.size - 1)
        overlap = int(
            np.count_nonzero(
                (positions < old_labels.size) & (old_labels[clipped] == new_labels)
            )
        )
        return int(old_labels.size + new_labels.size - overlap)

    def merge(
        self,
        new_labels: np.ndarray,
        new_counts: np.ndarray,
        new_sums: np.ndarray | None,
    ) -> None:
        if new_labels.size == 0:
            return
        new_labels = np.asarray(new_labels, dtype=self._label_dtype)
        new_counts = np.asarray(new_counts, dtype=np.int64)
        if self.labels.size == 0:
            self.labels = new_labels.copy()
            self.counts = new_counts.copy()
            if self._with_sums:
                assert new_sums is not None
                self.sums = np.asarray(new_sums, dtype=np.float64).copy()
            return

        old_labels = self.labels
        old_counts = self.counts
        old_sums = self.sums
        merged_labels = np.union1d(old_labels, new_labels).astype(
            self._label_dtype, copy=False
        )
        old_positions = np.searchsorted(old_labels, merged_labels)
        old_clipped = np.minimum(old_positions, old_labels.size - 1)
        old_found = (old_positions < old_labels.size) & (
            old_labels[old_clipped] == merged_labels
        )
        new_positions = np.searchsorted(new_labels, merged_labels)
        new_clipped = np.minimum(new_positions, new_labels.size - 1)
        new_found = (new_positions < new_labels.size) & (
            new_labels[new_clipped] == merged_labels
        )

        merged_counts = np.zeros(merged_labels.size, dtype=np.int64)
        if old_found.any():
            merged_counts[old_found] += old_counts[old_clipped[old_found]]
        if new_found.any():
            merged_counts[new_found] += new_counts[new_clipped[new_found]]

        merged_sums = None
        if self._with_sums:
            assert old_sums is not None
            assert new_sums is not None
            new_sums = np.asarray(new_sums, dtype=np.float64)
            merged_sums = np.zeros(merged_labels.size, dtype=np.float64)
            if old_found.any():
                merged_sums[old_found] += old_sums[old_clipped[old_found]]
            if new_found.any():
                merged_sums[new_found] += new_sums[new_clipped[new_found]]

        self.labels = merged_labels
        self.counts = merged_counts
        self.sums = merged_sums

    def freeze(self) -> _LabelStatistics:
        return _LabelStatistics(
            labels=self.labels,
            counts=self.counts,
            sums=self.sums,
            entry_bytes=self.entry_bytes,
        )


def _reduce_biggest_block(block: np.ndarray):
    labels, counts = np.unique(block, return_counts=True)
    return (
        np.asarray(labels, dtype=block.dtype),
        np.asarray(counts, dtype=np.int64),
        None,
    )


def _reduce_foreground_block(
    segmentation_block: np.ndarray, foreground_block: np.ndarray
):
    if segmentation_block.shape != foreground_block.shape:
        raise ValueError("Segmentation and probability map must have the same shape.")
    if foreground_block.size > 0 and (
        np.min(foreground_block) < 0 or np.max(foreground_block) > 1
    ):
        raise ValueError("Foreground must be a probability map with values in [0, 1].")
    if segmentation_block.size > 0 and np.any(segmentation_block < 0):
        # Match eager relabel_sequential's refusal for negative labels.
        raise ValueError("Cannot relabel array that contains negative values.")
    flat_labels = np.asarray(segmentation_block).ravel()
    labels, inverse = np.unique(flat_labels, return_inverse=True)
    counts = np.bincount(inverse, minlength=labels.size).astype(np.int64, copy=False)
    probabilities = np.asarray(foreground_block, dtype=np.float64).ravel()
    sums = np.bincount(inverse, weights=probabilities, minlength=labels.size).astype(
        np.float64, copy=False
    )
    return (
        np.asarray(labels, dtype=segmentation_block.dtype),
        counts,
        sums,
    )


def _collect_label_statistics(
    segmentation_volume,
    foreground_volume,
    *,
    mode: str,
    budget: _LabelTransformBudget,
    label_dtype: np.dtype,
) -> _LabelStatistics:
    (
        _LazyArrayVolume,
        _aligned_lazy_array,
        _array_chunk_boundaries,
        _chunks_from_boundaries,
        _iter_boundary_selections,
        _read_lazy_block,
        _union_boundaries,
    ) = _label_dependency_helpers()
    arrays = [segmentation_volume.array]
    if foreground_volume is not None:
        arrays.append(foreground_volume.array)
    plan = _label_block_plan(arrays)
    budget.check(context="before label statistics pass")
    stats = _SparseLabelStats(label_dtype, with_sums=(mode == "foreground_filter"))
    for selection in _iter_boundary_selections(plan.boundaries):
        budget.check(
            table_bytes=stats.nbytes,
            context="before reading a label statistics block",
        )
        segmentation_block = _read_lazy_block(segmentation_volume.array, selection)
        if mode == "foreground_filter":
            assert foreground_volume is not None
            foreground_block = _read_lazy_block(foreground_volume.array, selection)
            labels, counts, sums = _reduce_foreground_block(
                segmentation_block, foreground_block
            )
        else:
            labels, counts, sums = _reduce_biggest_block(segmentation_block)
        if labels.size:
            old_label_count = stats.label_count
            new_label_count = int(labels.size)
            budget.check(
                table_bytes=stats.merged_label_count_working_bytes(
                    old_label_count, new_label_count
                ),
                context="sparse label statistics table",
            )
            merged_count = stats.merged_label_count(labels)
            budget.check(
                table_bytes=stats.merge_working_bytes(
                    old_label_count, new_label_count, merged_count
                ),
                context="sparse label statistics table",
            )
            stats.merge(labels, counts, sums)
    return stats.freeze()


def _largest_eligible_label(
    labels: np.ndarray,
    counts: np.ndarray,
    *,
    instance_could_be_zero: bool,
) -> np.generic:
    """Argmax label without copying the eligible label/count arrays.

    Labels are sorted ascending and unique. When zero is excluded it is
    skipped via slicing views; np.argmax returns the first maximum so ties
    break toward the first sorted label ID, matching eager np.unique/argmax.
    """
    if labels.size == 0:
        raise ValueError("attempt to get argmax of an empty sequence")
    if instance_could_be_zero:
        return labels[int(np.argmax(counts))]
    zero_position = int(np.searchsorted(labels, 0))
    if zero_position >= labels.size or labels[zero_position] != 0:
        return labels[int(np.argmax(counts))]
    left_counts = counts[:zero_position]
    right_start = zero_position + 1
    right_counts = counts[right_start:]
    if left_counts.size == 0 and right_counts.size == 0:
        raise ValueError("attempt to get argmax of an empty sequence")
    if left_counts.size == 0:
        return labels[right_start + int(np.argmax(right_counts))]
    if right_counts.size == 0:
        return labels[int(np.argmax(left_counts))]
    left_index = int(np.argmax(left_counts))
    right_index = right_start + int(np.argmax(right_counts))
    if counts[left_index] >= counts[right_index]:
        return labels[left_index]
    return labels[right_index]


def _build_biggest_lookup(
    statistics: _LabelStatistics,
    *,
    instance_could_be_zero: bool,
    budget: _LabelTransformBudget,
    label_dtype: np.dtype,
    output_dtype: np.dtype,
) -> _SparseLookup:
    labels = statistics.labels
    counts = statistics.counts
    if labels.size == 0 or (
        not instance_could_be_zero and labels.size == 1 and labels[0] == 0
    ):
        raise ValueError("attempt to get argmax of an empty sequence")

    label_dtype = np.dtype(label_dtype)
    output_dtype = np.dtype(output_dtype)
    lookup_bytes = int(labels.size) * _lookup_entry_bytes(label_dtype, output_dtype)
    # Eligible-label selection is view-only. The remaining transient before
    # the lookup table allocation is the boolean comparison mask in
    # `new_labels[labels == largest_label]`, one byte per sparse label.
    budget.check(
        table_bytes=statistics.nbytes,
        lookup_bytes=lookup_bytes,
        transient_bytes=int(labels.size),
        context="sparse label lookup table",
    )
    largest_label = _largest_eligible_label(
        labels,
        counts,
        instance_could_be_zero=instance_could_be_zero,
    )
    new_labels = labels.astype(output_dtype, copy=True)
    new_labels[labels == largest_label] = 0
    return _SparseLookup(
        old_labels=labels,
        new_labels=new_labels,
        identity_fallback=True,
        nbytes=int(lookup_bytes),
    )


def _build_foreground_lookup(
    statistics: _LabelStatistics,
    *,
    threshold: float,
    keep: bool,
    budget: _LabelTransformBudget,
    label_dtype: np.dtype,
    output_dtype: np.dtype,
) -> _SparseLookup:
    labels = statistics.labels
    counts = statistics.counts
    sums = statistics.sums
    assert sums is not None
    label_dtype = np.dtype(label_dtype)
    output_dtype = np.dtype(output_dtype)
    lookup_bytes = int(labels.size) * _lookup_entry_bytes(label_dtype, output_dtype)
    budget.check(
        table_bytes=statistics.nbytes,
        lookup_bytes=lookup_bytes,
        context="sparse label lookup table",
    )
    new_labels = np.zeros(labels.size, dtype=output_dtype)
    if np.issubdtype(output_dtype, np.integer):
        max_label = int(np.iinfo(output_dtype).max)
    else:
        max_label = None
    next_label = 1
    for index in range(labels.size):
        label = labels[index]
        if label == 0:
            continue
        # Documented threshold-boundary tolerance: eager
        # remove_false_positives_by_foreground_probability evaluates
        # foreground[region].mean() and its comparison with threshold in the
        # foreground map's dtype (float32 for float32 maps), while streaming
        # accumulates sums and counts in float64 and compares the exact
        # float64 quotient with the Python float threshold. Results match
        # eager outside the input-dtype rounding band at the threshold.
        mean_probability = float(sums[index] / counts[index])
        region_kept = mean_probability >= threshold
        if region_kept == keep:
            if max_label is not None and next_label > max_label:
                raise ValueError(
                    "Cannot relabel array: number of regions exceeds label dtype capacity."
                )
            new_labels[index] = next_label
            next_label += 1
    return _SparseLookup(
        old_labels=labels,
        new_labels=new_labels,
        identity_fallback=False,
        nbytes=int(lookup_bytes),
    )


def _apply_sparse_lookup_block(
    block: np.ndarray,
    *,
    lookup: _SparseLookup,
    output_dtype: np.dtype,
) -> np.ndarray:
    old_labels = lookup.old_labels
    new_labels = lookup.new_labels
    if old_labels.size == 0:
        if lookup.identity_fallback:
            return np.asarray(block, dtype=output_dtype)
        return np.zeros(block.shape, dtype=output_dtype)
    positions = np.searchsorted(old_labels, block)
    clipped = np.minimum(positions, old_labels.size - 1)
    found = old_labels[clipped] == block
    mapped = new_labels[clipped]
    if lookup.identity_fallback:
        result = np.where(found, mapped, block)
    else:
        result = np.where(found, mapped, np.zeros((), dtype=new_labels.dtype))
    return np.asarray(result, dtype=output_dtype)


def _make_label_output(
    aligned_segmentation,
    *,
    lookup_delayed,
    output_dtype: np.dtype,
):
    import dask.array as da

    return da.map_blocks(
        _apply_sparse_lookup_block,
        aligned_segmentation,
        dtype=np.dtype(output_dtype),
        lookup=lookup_delayed,
        output_dtype=np.dtype(output_dtype),
    )


def _stream_label_transform(
    segmentation,
    *,
    foreground=None,
    mode: str,
    task_name: str,
    instance_could_be_zero: bool = False,
    threshold: float | None = None,
):
    import dask

    (
        _LazyArrayVolume,
        _aligned_lazy_array,
        _array_chunk_boundaries,
        _chunks_from_boundaries,
        _iter_boundary_selections,
        _read_lazy_block,
        _union_boundaries,
    ) = _label_dependency_helpers()
    arrays = [segmentation]
    if foreground is not None:
        arrays.append(foreground)
    if len(set(tuple(array.shape) for array in arrays)) != 1:
        raise ValueError("Segmentation and probability map must have the same shape.")
    if len(arrays[0].shape) not in (2, 3):
        raise ValueError(
            "Bounded label transforms operate on YX or ZYX spatial frames, got "
            f"{len(arrays[0].shape)} dimensions"
        )
    if mode not in {"biggest_instance", "foreground_filter"}:
        raise ValueError(f"Unsupported label transform mode: {mode}")
    label_dtype = np.dtype(segmentation.dtype)
    if mode == "foreground_filter":
        refusal = _foreground_label_dtype_streaming_refusal(label_dtype)
        if refusal is not None:
            from panseg.core.streaming import StreamingUnsupportedError

            raise StreamingUnsupportedError(task_name, refusal)
        output_dtype = label_dtype
    else:
        output_dtype = _biggest_output_dtype(label_dtype)
    plan = _label_block_plan(arrays)
    budget = _budget_for_arrays(
        arrays,
        task_name=task_name,
        foreground=(mode == "foreground_filter"),
    )
    segmentation_volume = _LazyArrayVolume(segmentation)
    foreground_volume = _LazyArrayVolume(foreground) if foreground is not None else None
    statistics_delayed = dask.delayed(_collect_label_statistics, pure=False)(
        segmentation_volume,
        foreground_volume,
        mode=mode,
        budget=budget,
        label_dtype=label_dtype,
    )
    aligned_segmentation = _aligned_lazy_array(segmentation, plan.chunks)

    if mode == "biggest_instance":
        lookup_delayed = dask.delayed(_build_biggest_lookup, pure=False)(
            statistics_delayed,
            instance_could_be_zero=instance_could_be_zero,
            budget=budget,
            label_dtype=label_dtype,
            output_dtype=output_dtype,
        )
        return _make_label_output(
            aligned_segmentation,
            lookup_delayed=lookup_delayed,
            output_dtype=output_dtype,
        )

    if mode == "foreground_filter":
        assert threshold is not None
        kept_lookup = dask.delayed(_build_foreground_lookup, pure=False)(
            statistics_delayed,
            threshold=threshold,
            keep=True,
            budget=budget,
            label_dtype=label_dtype,
            output_dtype=output_dtype,
        )
        removed_lookup = dask.delayed(_build_foreground_lookup, pure=False)(
            statistics_delayed,
            threshold=threshold,
            keep=False,
            budget=budget,
            label_dtype=label_dtype,
            output_dtype=output_dtype,
        )
        kept = _make_label_output(
            aligned_segmentation,
            lookup_delayed=kept_lookup,
            output_dtype=output_dtype,
        )
        removed = _make_label_output(
            aligned_segmentation,
            lookup_delayed=removed_lookup,
            output_dtype=output_dtype,
        )
        return kept, removed

    raise ValueError(f"Unsupported label transform mode: {mode}")


def stream_set_biggest_instance_to_zero(
    segmentation_image,
    instance_could_be_zero: bool = False,
    *,
    task_name: str = "set_biggest_instance_to_zero_task",
):
    """Lazy bounded equivalent of :func:`set_biggest_instance_to_zero`.

    Label counting, tie breaking and the returned output dtype match eager
    exactly (including bool input, which eager ``np.where`` promotes to int64).
    """
    return _stream_label_transform(
        segmentation_image,
        mode="biggest_instance",
        task_name=task_name,
        instance_could_be_zero=instance_could_be_zero,
    )


def stream_remove_false_positives_by_foreground_probability(
    segmentation_image,
    foreground_image,
    threshold: float,
    *,
    task_name: str = "remove_false_positives_by_foreground_probability_task",
):
    """Lazy bounded implementation of foreground-probability filtering.

    Statistics accumulate per-label foreground sums and counts in float64 and
    regions are kept when their float64 mean is at or above ``threshold``.
    Partitions, compact labels and dtypes match eager for unsigned integer
    segmentation labels outside the threshold-boundary tolerance band: eager
    ``remove_false_positives_by_foreground_probability`` computes each
    region's mean with ``foreground[region].mean()`` and compares it with the
    threshold in the foreground map's dtype (float32 accumulation and
    comparison for float32 foreground), so a region whose exact mean lies
    within one input-dtype rounding step of the threshold may fall on the
    other side of the comparison. Signed integer labels are
    refused with a structured streaming error because eager
    ``relabel_sequential`` can upcast saturated signed label dtypes.
    """
    return _stream_label_transform(
        segmentation_image,
        foreground=foreground_image,
        mode="foreground_filter",
        task_name=task_name,
        threshold=threshold,
    )
