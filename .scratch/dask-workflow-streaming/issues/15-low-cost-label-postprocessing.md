# Identify low-cost streaming label postprocessing

Type: grilling
Status: resolved
Assignee: KRiedmiller
Blocked by: 05

## Question

Which existing label postprocessing paths are practical early additions for timepoint or spatial streaming? Evaluate whether biggest-instance removal and foreground-probability filtering can share bounded sparse reductions and label remapping. Check whether connected-component relabeling or nuclei-based correction is similarly cheap once seam reconciliation, label cardinality, and ROI memory are accounted for. Choose what to include and specify inexpensive evidence for result parity and bounded memory.

Start with [Classify every workflow task for streaming](05-workflow-task-capabilities.md) and its linked audit.

## Answer

- **Included tasks and deferred paths.** Add streaming for `set_biggest_instance_to_zero_task` and `remove_false_positives_by_foreground_probability_task` first. Keep `relabel_segmentation_task` and `fix_over_under_segmentation_from_nuclei_task` eager-only in streaming mode and reject them at dispatch through the shared streaming error, rather than falling back to eager execution. Relabeling needs unbounded connected-component seam metadata; nuclei correction needs dense overlap tables and ROI-sized seeded watersheds, so neither qualifies as a low-cost first addition.
- **Shared two-pass execution.** Use one shared bounded label-transform helper for both tasks. Pass 1 reduces bounded source blocks into a sparse per-label statistics table; pass 2 rewrites bounded output blocks through a sparse old-label-to-new-label LUT into staged output. The foreground task shares one statistics pass and produces both remapped outputs independently. Support `YX`/`ZYX` spatial blocks on any spatial axis and time series per timepoint through the existing wrapper, never mixing `T`. The declared working unit is one output block plus the sparse table/LUT. Check it against the shared budget; reject when it cannot fit. Do not add disk spilling initially.
- **Biggest-instance semantics.** Preserve exact eager behavior and labels: count each label value globally even when disconnected voxels share an ID; exclude `0` unless `instance_could_be_zero=True`; break count ties toward the first sorted label ID; raise as eager does when no eligible label exists.
- **Foreground-filter semantics.** Validate shapes and foreground values in `[0, 1]` with bounded checks before publishing output, treating disconnected voxels sharing an input ID as one region. Accumulate per-ID sums and counts in float64; keep regions with `mean >= threshold`. Return exact kept/removed partitions with deterministic compact label IDs matching eager, including independently compacted outputs. Document only floating-point tolerance at the threshold boundary.
- **Evidence.** Use tiny generated fixtures for sparse IDs, disconnected same-ID regions, exact count ties, background-only input, `instance_could_be_zero`, threshold boundary, all-kept and all-removed cases, static-foreground broadcast over time, uneven chunk grids, and seam-crossing regions. Use the slice-logged lazy source that rejects whole-array conversion and a counting/staging sink to assert lazy graphs, bounded read regions, validation before writes, and refusal when the sparse table exceeds budget. Add one `slow` fresh-process peak-RSS guard holding the working unit fixed while extent grows; keep parity and structural checks in the default suite, add no binary fixtures, and make no CI changes in this planning effort.
