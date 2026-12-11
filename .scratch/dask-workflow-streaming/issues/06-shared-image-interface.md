# Choose the shared image and storage interface

Type: grilling
Status: resolved
Blocked by: 02, 03, 04, 05

## Question

Where should Panseg put the shared interface for eager and lazy images so callers in napari, headless execution, and workflow tasks can work with data and metadata without knowing the source format? Decide what `PanSegImage`, format readers and writers, and the caller each own, including explicit computation, slicing and layout canonicalization, file or store lifetime, and preserving existing eager callers.

Use [How can OME-Zarr and HDF5 stream safely with Dask?](02-required-format-streaming.md), [What does napari materialize from Dask-backed layers?](03-napari-dask-layer-behavior.md), [Define what counts as one streaming time series](04-time-series-contract.md), and [Classify every workflow task for streaming](05-workflow-task-capabilities.md) to evaluate the seam.

## Answer

- **Image representation.** Keep one `PanSegImage` type for NumPy-backed and Dask-backed images. Shape, dtype, layout, calibration, time spacing, and identity are available without pixel reads. Give streaming-aware tasks and the napari layer bridge a non-computing accessor that returns the underlying array without normalization or copying. Keep eager `get_data()` behavior, including its normalization option, for NumPy-backed images; reject lazy data there with a clear error. Workflow YAML continues to reference task inputs and outputs symbolically.
- **Explicit computation.** Streaming code requests normalization as an operation with the existing reduction scope, separate from pixel access. Both entry points go through a shared capability check. When a legacy kernel is eligible to run on a bounded selection, select the view first, check its working set, then explicitly materialize just that selection immediately before the kernel. Constructors, metadata inspection, and layer reconstruction do not compute pixel data. Budget policy and scheduling belong in [Decide how workflows enforce bounded memory](08-execution-contract.md).
- **Import.** Open at the format reader before the eager load path. The format adapter exposes metadata without reading pixels and translates requested regions into format-specific reads. Shared import logic validates selected sequence members, applies Panseg's axis ordering and frame selection, and splits channels without materializing the input. Preserve the existing normalization scope for a single dataset versus a file sequence and preserve the agreed singleton behavior after selection.
- **Storage lifetime.** Format adapters manage handles. Delayed HDF5 reads reopen by path and dataset key; they do not capture a live dataset handle. A workflow run or napari session keeps backing data available while a lazy result still depends on it or a read is in flight. Removing a layer or dropping a runner variable is not enough to retire its backing data. Keep live handles and ownership out of serialized metadata. Resolve execution cleanup in [Decide how workflows enforce bounded memory](08-execution-contract.md) and layer-specific behavior in [Decide how napari displays and edits streaming images](10-napari-streaming-display.md).
- **Export.** Both entry points use the same `export_image_task` path for saving results. Enter the streaming path before the existing whole-image preprocessing. Shared code owns requested normalization, spatial resampling, and dtype conversion and hands bounded blocks to the selected writer. The writer owns format-specific chunking and metadata encoding, stages writes, and publishes only after success. Layer display and temporary workflow storage are separate from final export.

