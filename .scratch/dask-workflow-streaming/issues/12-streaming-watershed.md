# Choose the first streaming watershed method

Type: grilling
Status: resolved
Assignee: KRiedmiller
Blocked by: 05

## Question

Which existing distance-transform watershed mode should provide segmentation in the first streaming workflow? Compare stacked watershed, which only needs one XY plane and its scratch at a time if results are written incrementally, with blockwise watershed, which requires bounded checkerboard state and relabeling. Specify which axes and size limits the chosen mode supports. Preserve mask, label, and boundary behavior for that mode, and decide what happens when the plane or block plan cannot fit. Whole-volume watershed is not required for this first path. GASP agglomeration is required and is designed separately in [Design bounded-memory GASP agglomeration for streaming](16-gasp-streaming.md); the other agglomeration modes are deferred.

Start with [Classify every workflow task for streaming](05-workflow-task-capabilities.md) and its linked audit.

## Answer

- **Use stacked watershed as the first streaming mode.** Process one XY plane at a time along Z. `stacked_watershed` is already a per-plane loop plus a cumulative label offset, but it allocates the full-volume `uint64` output and parallelizes all planes at once. The streaming implementation should call `distance_transform_watershed` per plane in increasing Z, add a running offset, and write each plane to the output group. A plane-by-plane replica with the same mask handling is byte-identical to eager `stacked_watershed`; preserve that exact parity. Do not use the eager `output=` argument because it is full-volume.
- **Defer blockwise.** `blockwise_two_pass_watershed` allocates a full-volume `uint64` output plus a full-volume relabel copy and needs pass-one checkerboard results retained before pass two. It is 3D-only and only engages at 2,000,000 voxels. That cannot stream an output larger than RAM, so it is not part of the first path. A later 3D-connectivity path would need checkpointed checkerboard state and a bounded global relabel; revisit only if stacked plane cuts prove unacceptable.
- **Axes and size limits.** Support `YX` as a single plane and `ZYX` as one XY plane per step along Z, plus time series by per-timepoint independence. Do not stream along Y or X: the existing kernel is 2D and the supported spatial layouts are only `YX` and `ZYX`. The working unit is one XY plane plus the `distance_transform_watershed` scratch; there is no minimum extent, Z and the timepoint count are unbounded, and the XY plane must fit. Declare that working unit to the shared dispatch check in [Decide how workflows enforce bounded memory](08-execution-contract.md); do not add a watershed-specific memory estimator. If the plane cannot fit, the shared check rejects the task rather than falling back to a larger mode or eager execution.
- **Preserve mask, label, and boundary behavior.** Process planes in increasing Z with a running label offset equal to the sum of the prior planes' maximum IDs. Keep background `0` only outside the mask, apply `min_size` per plane, keep masks per plane, and allow no cross-plane merging: an object that crosses planes is cut at every plane. This is the existing `stacked=True` semantics. Labels remain independent per timepoint.
- **Use a 2D pixel pitch.** The distance transform on a plane takes a 2D sampling factor. Use `pixel_pitch[-2:]`, the `(Y, X)` components. Fix eager stacked mode to accept a 3-tuple the same way; it currently raises because the Z component is passed to the 2D transform. A 2-tuple remains valid.
- **Reject blockwise in streaming.** If streaming is selected and `blockwise=True`, reject at dispatch with a clear message; do not silently fall back to eager or switch modes. A 2D input ignores both flags and runs its single plane. The UI should present or force slice-by-slice for streaming inputs; the current `blockwise = not stacked` default would otherwise reject the default 3D case.
- **Keep GASP separate.** The first workflow still requires GASP agglomeration. Its bounded-memory design, including the streaming RAG and the `post_minsize` filter, is [Design bounded-memory GASP agglomeration for streaming](16-gasp-streaming.md). Multicut, mutex watershed, and lifted multicut are deferred.
- **Cheap verification.** Compare streaming and eager stacked for exact label equality at the same planes and parameters: `YX`, `ZYX` with at least three planes, a masked nuclei input, `min_size` filtering, an object crossing a plane boundary, and a non-unit `pixel_pitch`. Use a slice-logged source that rejects whole-array conversion and a bounded sink. Hold the plane working set fixed while Z grows and check bytes in flight or peak RSS to catch a whole-volume read or allocation.

