# Design bounded-memory native U-Net inference

Type: grilling
Status: resolved
Blocked by: 05

## Question

How can native U-Net inference bound host and device memory while keeping the existing result at the same patch, halo, and increment? Decide how to handle global normalization, padding, patch reads, and output overlap accumulation. Distinguish legacy built-in models, which can show tiling artifacts even when streaming matches eager inference, from future models that guarantee correct tiling with the right patch, halo, and increment. Decide how the latter models declare or otherwise establish those settings. Use small CPU fixtures to distinguish parity at a fixed plan from correctness of the tiling itself. Generic BioImage.IO execution is deferred.

Start with [Classify every workflow task for streaming](05-workflow-task-capabilities.md) and its linked audit.

## Answer

- **Use the existing native tile plan.** Reuse Panseg's automatic and manual patch/halo rules, model geometry, sliding-window stride, tile order, and flush-to-edge placement. The architecture's model increment is the alignment grid; it is distinct from the stride between patch starts. Resolve the plan for the input and hold it fixed for the run. Keep existing 2D and 3D native model paths, without changing model code or introducing a tiling metadata requirement. Agreement with the eager predictor at the same plan does not guarantee seam-free output for legacy models. Future models that tile correctly can use Panseg's existing geometry calculations.
- **Preserve input preparation.** Compute one mean and standard deviation for each selected timepoint over its original unpadded float32 input, including all input channels, in bounded passes. Reuse those statistics across its patches. Map halo reads to the existing two-stage reflection: first extend the high end to the aligned domain, then reflect the halo around that domain. Use real neighboring voxels at internal patch boundaries. Do not allocate a padded volume or normalize each patch separately.
- **Assemble by output block.** Each patch forward produces all output channels together; channel outputs share the upstream patch task. Within a bounded computation, share patch results across the output blocks that need them and reduce patch intersections in native order. Crop halo, apply activation, then average overlaps using block-local sums and counts. Publish lazy output blocks for browsing, downstream tasks, or direct export without full-volume accumulators or a temporary prediction file. Separate bounded requests may recompute boundary patches. Bound the active patch batch and contributing tiles for each output group in line with [Decide how workflows enforce bounded memory](08-execution-contract.md).
- **Keep spatial geometry fixed under pressure.** Bound host and accelerator work independently. A batch-size retry may use the same spatial plan; discard unfinished partial work before retrying. If the minimum supported working unit still does not fit, report the limit rather than changing patch geometry mid-run. Use the existing manual patch and halo settings when a test or replay needs a fixed plan across machines.
- **Cheap verification.** Compare streaming and eager CPU predictions at the same resolved plan within numeric tolerance. Reuse tiny local 2D and 3D models and include an off-grid input extent, a flush tail, a block boundary through overlapping patches, and multiple output channels. Check actual input tile reads, that a shared patch forward serves all channels, and the final values. Hold the working unit fixed as extent grows to catch full-input, padding, or output allocations. Judge legacy parity separately from model tiling quality.

