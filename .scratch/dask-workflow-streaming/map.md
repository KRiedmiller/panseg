# Dask-backed streaming for Panseg workflows

Label: `wayfinder:map`

## Destination

An implementation-ready architecture and rollout for Dask-backed Panseg workflows in napari and headless mode, where inputs, intermediates, and outputs can each exceed available RAM, including time series. The design covers every registered workflow task and defines an end-to-end verification strategy that stays cheap on RAM and GPU.

## Notes

- OME-Zarr and HDF5 are required streaming inputs and outputs. Evaluate TIFF read and write separately, by layout; offer streaming only where it provides efficient chunk access. Preserve existing eager format support. Revisit PNG and JPEG only after the required formats are supported, and only if investigation and implementation are cheap.
- Streaming mode must not silently materialize a whole image. Tasks may use multiple passes, cross-chunk coordination, or temporary disk storage if they preserve the expected result within the memory budget. Existing eager workflows should keep working.
- Napari must support browsing large inputs, running tasks, and displaying results. Apply the same streaming contract to headless execution.
- Prioritize maintainable interfaces and shared behavior. Consult `codebase-design` for architecture decisions and `domain-modeling` for terminology; use the skill required by each ticket type. This is a planning effort.

## Decisions so far

<!-- One named link and a one-line gist per resolved ticket. -->

- [What does napari materialize from Dask-backed layers?](issues/03-napari-dask-layer-behavior.md#answer-resolution): napari 0.10.0 keeps lazy sources but reads full 2D planes or 3D volumes, and painting a Dask-backed Labels layer did not persist edits to Zarr.
- [How can OME-Zarr and HDF5 stream safely with Dask?](issues/02-required-format-streaming.md#answer-resolution): Zarr uses chunk/shard-owned writes; HDF5 reopens per read and uses one writer; both stage bounded exports.
- [Which TIFF layouts can stream efficiently?](issues/01-tiff-streaming-viability.md#answer-resolution): Map contiguous raw pixels; decode bounded tiles or strips for reads; write new OME-TIFF/BigTIFF with ordered tiles.
- [Define what counts as one streaming time series](issues/04-time-series-contract.md#answer): A time-axis dataset and an explicitly grouped file sequence share the same frame-selection and metadata rules.
- [Classify every workflow task for streaming](issues/05-workflow-task-capabilities.md#answer): Audit all 20 task registrations by path and axis; the first streaming workflow must include watershed segmentation.
- [Choose the shared image and storage interface](issues/06-shared-image-interface.md#answer): Keep one image type with explicit lazy access and share import and export preparation across both entry points.
- [Decide which format and layout combinations stream](issues/07-streaming-format-matrix.md#answer): Require OME-Zarr and HDF5, qualify TIFF by actual read geometry, and publish only to fresh destinations.
- [Decide how workflows enforce bounded memory](issues/08-execution-contract.md#answer): Replay an explicit streaming mode, check each task at dispatch, and write bounded output groups from the lazy graph without automatic disk caching.
- [Decide how napari displays and edits streaming images](issues/10-napari-streaming-display.md#answer): Guard actual slice requests, keep streaming labels read-only, and support streaming import and export through Panseg.
- [Design bounded-memory native U-Net inference](issues/11-native-unet-streaming.md#answer): Keep the existing tile plan and global normalization; combine patch contributions in bounded output blocks.
- [Choose the first streaming watershed method](issues/12-streaming-watershed.md#answer): Stream one XY plane at a time along Z with exact eager stacked labels; blockwise is deferred and GASP gets its own design.
- [Define a chunked Gaussian filter with eager parity](issues/13-gaussian-streaming-parity.md#answer): Use the per-axis VIGRA kernel radius as the block halo with a global sigma clamp and `boundary="none"`; VIGRA on padded blocks is element-exact and needs no rechunking.
- [Design bounded-memory GASP agglomeration for streaming](issues/16-gasp-streaming.md#answer): Build the superpixel RAG in one lexicographic plane sweep, solve in memory, project planes, and fill `post_minsize` removals by exact component-local seeded watershed with a checkerboard fallback.
- [Define shared spatial resampling for streaming](issues/14-spatial-resampling-streaming.md#answer): Stream spatial orders 0/1 with exact SciPy legacy-grid parity using exact input crops owned by source anchor chunks, keep higher orders eager, and use a bounded two-pass normalization for export.
- [Identify low-cost streaming label postprocessing](issues/15-low-cost-label-postprocessing.md#answer): Stream biggest-instance removal and foreground-probability filtering through a shared two-pass sparse label reduction and remap; keep relabeling and nuclei correction eager-only in streaming.
- [Choose the first streaming workflow and its cheap verification](issues/09-first-workflow-and-verification.md#answer): Use the explicit tiny-CPU chain through stacked watershed and GASP, test seams unit-first with logged sources/sinks and a shared refusal error, and keep the four-cell matrix and large-fixture guards behind `slow`.

## Not yet specified

- Exact chunk geometry, the shared per-unit memory constants, and any exceptional task-specific scratch needs depend on the algorithm decisions and small memory-budget checks.
- Whether a later path needs 3D-connectivity watershed. Blockwise streaming would need checkpointed checkerboard state and a bounded global relabel; revisit if the stacked plane cuts prove unacceptable.
- Streaming paths for the remaining agglomeration modes: multicut, mutex watershed, and lifted multicut. Deferred until after the first workflow.
- Worthwhile streaming support beyond the required formats and TIFF. Start with the existing format inventory; bring forward PNG and JPEG only if the follow-up meets the cost criterion above.

## Out of scope

- UNet training and training data ingestion. Workflow inference stays in scope.
- Changing `0` from a normal superpixel node to a background label in GASP; only `-1` is background in this effort.
- Reproducing eager's unseeded minima fallback when `post_minsize` removes every cluster; streaming rejects that case.
- Multiscale pyramid display, selection, or generation. Reading and writing a single resolution of an OME-Zarr image remains in scope.
- Generic BioImage.IO prediction and mesh export beyond the capability audit; streaming designs for these can follow later.

