# Classify every workflow task for streaming

Type: grilling
Status: resolved

## Question

What streaming capability can Panseg promise for each registered task? Inventory all tasks reachable through interactive or headless workflows, including import and export, and inspect the functional implementations and task wrappers for implicit compute, whole-image allocations, timepoint splitting or restacking, and cross-chunk dependencies. For each task, distinguish existing bounded-memory behavior, changes needed for bounded-memory execution, and eager-only behavior; record where evidence is missing and how to settle it. Use the audit to decide which tasks need individual design tickets. Exclude UNet training.

[Workflow task streaming audit](../workflow-task-audit.md) covers the 20 in-scope registrations, their execution paths, and proposed verification.

## Answer

- Classify support per execution path and axis. **Timepoint streaming** is useful on its own when a timepoint plus its working data fits. **Spatial streaming** may be limited to one axis, as when a task streams along Z but requires a full XY plane. Record the actual working unit and size limit. The existing timepoint wrapper does not bound the number of resident frames; a bounded frame executor should reuse existing kernels only where the inputs, scratch space, and outputs of each active frame fit, and persist results incrementally. Settle execution details in [Decide how workflows enforce bounded memory](08-execution-contract.md).
- Preserve the chosen eager operation, with appropriate numerical tolerances and arbitrary label-ID differences allowed when object partitions and boundaries agree. An algorithm that changes the segmentation needs a separate opt-in. Evaluate legacy U-Net inference at the same patch, halo, and increment: parity can preserve existing tiling artifacts. Future models can guarantee tiling with an appropriate plan; how this guarantee is declared and verified belongs in [Design bounded-memory native U-Net inference](11-native-unet-streaming.md).
- Cover import and export through the format and shared execution designs. Carry crop, channel merge, metadata edits, and pointwise arithmetic through the shared design rather than creating individual algorithm tickets. Preserve the domain of any normalization reductions.
- Segmentation is required in the first streaming workflow. [Choose the first streaming watershed method](12-streaming-watershed.md) selects stacked plane streaming and defers blockwise. GASP agglomeration is also required and is designed in [Design bounded-memory GASP agglomeration for streaming](16-gasp-streaming.md). Do not require exact out-of-core monolithic watershed; multicut, mutex watershed, and lifted multicut are deferred.
- Follow up in [Define a chunked Gaussian filter with eager parity](13-gaussian-streaming-parity.md), [Define shared spatial resampling for streaming](14-spatial-resampling-streaming.md), and [Identify low-cost streaming label postprocessing](15-low-cost-label-postprocessing.md). The postprocessing decision starts with biggest-instance removal and foreground-probability filtering as candidates for shared reductions and checks whether connected components or nuclei correction are practical.
- Defer generic BioImage.IO prediction and mesh export. Keep their constraints in the audit for later work.

