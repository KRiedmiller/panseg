# Streaming mode

Workflows can opt into bounded-memory streaming with the workflow-level
`streaming` setting:

- In napari, check **Streaming** in the Input tab before importing.
- In workflow YAML, set `streaming: true`. Workflows that omit the setting (or set
  `streaming: false`) remain eager.
- The workflow editor exposes the same **Streaming** checkbox.

Headless replay uses the workflow YAML setting. When streaming is selected,
every registered task first passes a shared capability and working-set check
before its timepoint wrapper or task body reads pixels. Unsupported tasks,
modes, layouts or working units raise `panseg.core.streaming.StreamingUnsupportedError`
with structured `task_name` and `reason` attributes instead of falling back to
eager execution. Napari shows the refusal as a notification and the headless
CLI prints it to standard error.

## Host-memory budget

Streaming admission uses a conservative host-memory budget of half the
currently available RAM. Override it with an environment variable containing a
non-negative number of bytes:

```bash
export PANSEG_STREAMING_BUDGET_BYTES=4294967296
```

The override is read from the environment on every admission check, so it can
be changed per run. The budget is an admission policy for declared working units
(decoded input, halos, rechunking, task scratch, output buffers, browsing cache
and displayed data), not an operating-system RSS limit. GPU/accelerator
admission is tracked separately from this host budget.

## Streaming display in napari

In streaming mode, PanSeg's Open path publishes lazy images as stock hidden
napari `Image`/`Labels` layers through PanSeg's guarded publishing code. The
guard is installed at the pinned napari 0.10 slice-request seam before the layer
is added or shown, and every requested plane, unprojected slab or 3D volume is
checked against the shared host-memory budget before pixels are read. The
allowance includes the storage decode unit, the Dask graph chunks needed for the
request, the displayed buffers and a bounded share of napari's existing Dask
browser cache; cache hits are still admitted on every request.

`T` remains a slider axis: a `TZYX` timepoint can be browsed or shown as a `ZYX`
3D volume when it fits, while `TYX` is never treated as a spatial volume.
Multichannel `C` axes likewise remain a non-projected single-channel slider:
displaying `C` is refused, and any request that would slab or project across
`C` (for example widened margins with napari's default mean projection) is
denied rather than averaging channels. Denied views display a blank view with a
reason in the layer help/guard state, read no pixels, keep the lazy image
selectable for PanSeg tasks and export, and recover when navigating back to an
admitted view. Image contrast is initialized and reset from the admitted
displayed slice without a whole-image read, and manual contrast controls are
preserved. A denied view or an out-of-bounds empty response never initializes
or resets contrast from the blank placeholder: resetting while blocked reuses
the last admitted raw slice when one exists and otherwise is a safe no-op.
Async napari slicing computes requests off the main thread, while admission
state stays under the guard lock and layer help/contrast transitions are
applied on the main thread in the slice-response update seam.

A replaced result is prepared and validated before the old layer is removed;
preparation failure keeps the old layer, and a valid result whose current view
is oversized is published with a blocked view. Image identity and metadata are
preserved across the layer bridge, and old backing resources stay alive through
dependent graphs, tasks, queued/in-flight slice requests and runtime leases until
those claims finish. Preparation and failed `add_layer` paths release their
retained leases instead of leaking them.

Runtime resources live in `RuntimeResources`, which retains `ResourceOwner`
leases and adapts arbitrary release()-able resources (including staged
intermediate states from streaming tasks) with shared reference counting across
copies, merges, channel splits, timepoint restacking and multi-channel imports.
They are runtime-only: they are never included in image properties, workflow
YAML or task parameters, and `RuntimeResources` itself raises `TypeError` when
pickled or deep-copied.

PanSeg's Open and Export paths carry this streaming guarantee, including
exporting a lazy layer whose view is currently blocked. Native napari loading
and saving, menus, plugins and direct `viewer.add_image`/`add_labels` calls are
not intercepted or disabled and remain outside the streaming display contract.
Eager layer display and editing behavior is unchanged.

## Streaming GASP sources and staging

Streaming GASP (`clustering_segmentation_task`, `mode="gasp"`,
`post_min_size=0`) requires materialized, plane-aligned sources for the boundary
probability map and the superpixel layer:

- A Dask source must be made of materialized region-reader blocks plus
  metadata-only structural layers (slicing, stacking/concatenation, transpose).
  Rechunk/rechunk_merge layers are refused because changing block granularity
  (for example coarse `Z=2` blocks rechunked to plane-aligned `Z=1` chunks)
  would still materialize the original coarse source block on every plane
  read. Streaming import adapters (HDF5, OME-Zarr) and the streaming stacked
  watershed stage mark their lazy output with the seekable-source contract.
  Custom readers must opt in through the explicit marker protocol: set
  `_panseg_seekable_source` on the lazy array, or
  `__panseg_seekable_reader__` on the top-level region-reader function.
  Dependency-free delayed closures without that provenance (for example
  `dask.array.from_delayed(dask.delayed(lambda: recompute()))`) and derived
  blockwise/reduction expressions are refused before any read because they
  would recompute upstream work per plane. Every accepted leaf reader task is
  also checked on the bounding selection it reads (from both positional and
  keyword arguments, including nested mapping values; short selections are
  padded with full trailing slices before checking the leading axes), so known
  HDF5/Zarr readers with coarse read regions cannot bypass chunk validation.
  Known HDF5/Zarr reader provenance also requires the physical source-storage
  marker to be present, so a direct Dask `transpose`/`flip`/`stack` that drops
  runtime attributes cannot hide coarse storage chunks; the ticket-25 staged
  plane reader remains an unmarked allowlisted exception. The validation
  inspects metadata and the lazy graph only; it cannot prove that an opted-in
  custom reader is efficient, so reader authors must keep region reads
  bounded.
- Chunks must be plane aligned: chunk extent 1 along every `Z` chunk for 3D
  (and along `T` at task dispatch for a timeseries), with one chunk spanning
  the full `YX` plane; 2D `YX` input is a single chunk. Coarser multi-plane
  chunks are refused structurally before any read because Dask would
  materialize the whole intersecting chunk for each plane read. Coarse
  physical HDF5 storage chunks or Zarr chunks/shards are refused the same way
  even when the lazy read chunks were overridden to plane-aligned slices.
  Storage chunks padded larger than the dataset extent are accepted on `Y`/`X`
  when they form a single chunk spanning the plane (for example shape
  `(3, 4, 4)` with Zarr chunks `(1, 8, 8)` and read chunks `(1, 4, 4)`), while
  `Z`/`T` storage extent must still be 1; the adapter working set and task
  admission include the full padded chunk decode footprint.
- Streaming U-Net prediction outputs carry a runtime-only identity provenance
  registry entry for the reference workflow (`is_streaming_unet_output`),
  never a forgeable public metadata attribute. The marker follows only the
  exact lazy prediction array and explicit metadata-only channel/layout and
  timepoint-view propagation; ordinary Dask derived expressions, transpose,
  slicing, pickling and forged attributes/metadata do not carry it. When such
  a bounded lazy prediction is used as the boundary probability map in
  `clustering_segmentation_task`, `streaming_gasp` materializes it once into a
  private seekable boundary staging file inside the solve and deletes that file
  after success or failure, so upstream patch work is not recomputed for every
  plane read. Arbitrary derived lazy expressions and unmarked delayed closures
  still have no provenance and remain refused before any pixel read.

Staging lifetime is tied to the lazy result: each timepoint's private GASP
projection staging file has a non-serialized `ResourceOwner`/`ResourceLease`
attached to the result image's `runtime_resources`, is released automatically
after a single complete plane sweep without repeated plane requests or on
failure/cancellation, and is removed by explicit
`release_runtime_resources()`/`with result:` or when the lazy result is dropped
and garbage collected. This repeated-read retention applies to both sequential
`clustering_segmentation_task` and composite `aio_watershed_task` results: when
any plane is requested again (for example by sub-plane export writer blocks or
by completing a partially consumed result), the projection staging file stays
alive until explicit release or garbage collection instead of being re-solved
or re-staged. Single-plane `YX` results retain their projection staging until
explicit release or garbage collection because another sub-plane request can
arrive only after the sole plane was read. The composite path additionally
releases its task-private superpixel staged store as soon as the timepoint
solve finishes; therefore, after a single complete pass auto-released the GASP
projection staging, a later separate compute cannot re-solve against the
released superpixel store and raises a structured refusal. Reading a released,
cancelled, aborted or exhausted staging state raises a structured refusal; it
never returns zero labels.
Timepoints are solved and projected in increasing order: the next timepoint's
solve task depends on the previous timepoint's serialized plane-read barriers.
Before a timepoint solve creates staging, all earlier timepoint planes have
therefore been read, and any still-active retained GASP staging from another
timepoint state in the same run group is unlinked and marked exhausted. Thus
the previous staging file is removed before the next staging file is created
and at most one live GASP staging file exists per run, even when repeated
plane reads retained an earlier timepoint's file (or a later separate compute
re-solves a sequential timepoint and supersedes other live staging in the same
run). Lazy per-timepoint outputs preserve their independent label spaces and
can be computed separately without deadlock. An exhausted prior timepoint
refuses direct reads as already consumed/exhausted; a sequential result can
still be re-solved by a later separate compute, which creates new staging and
consumes it normally, while a composite result raises its structured exhausted
refusal because its task-private superpixel store has been released. Explicit
release, cancel and abort remain permanent. A failed timepoint aborts only
staging states in its own timepoint-run group; concurrent independent runs
keep their staged outputs intact.

The GASP admission model charges the superpixel node range, edge count and the
per-plane accumulation scratch (edge-deduplication arrays and, for ticket 33,
cross-plane bounding-box sort/coordinate arrays). Calibration evidence lives in
`tests/streaming/test_gasp_calibration.py`: deterministic `tracemalloc` peaks
of about 58 B/voxel for plane edge scratch, 83 B/voxel for bounding-box union
updates, and 193 B/edge including Python accumulation dictionaries on
512x512 labels, plus a fresh-subprocess `resource.ru_maxrss` measurement of
the ELF graph and GASP solver on a 512x512 synthetic graph (262144 nodes,
523264 grid edges) measuring about 150 B/node and 197 B/edge incremental. The
declared constants (192 B/node, 320 B/edge, 128 B/voxel plane scratch, plus
48 B/node and 96 B/voxel when collecting bounding boxes) round those
measurements up.

## GASP post-minsize component fill

With `post_minsize > 0`, removed GASP clusters are grouped into maximal zero
components (including `-1` background and any removed cluster touching it) and
filled by seeded watershed. A component whose bounding box plus halo fits the
budget uses exact component-local watershed and matches eager labels. An
oversized component falls back to bounded checkerboard Z-slabs (3D) or
checkerboard 2D blocks: each pass floods one parity from the current staged
labels, and a bounded number of retry passes must converge or the task refuses
with `StreamingUnsupportedError`. Because slabs are flooded sequentially rather
than in eager's single global watershed, the flood partition of removed pixels
may differ from eager for this oversized-component fallback. The accepted
invariants are that no zeros remain, surviving labels stay exact and immutable,
every removed pixel is assigned to a valid surviving seed label, the fill
converges within the retry bound, and the staged output cleans up normally.

## Verification and slow acceptance tests

The default test suite exercises the explicit reference streaming workflow
(import -> tiny local CPU U-Net -> stacked watershed -> GASP with
`post_min_size > 0` -> export), lazy construction and zero-I/O graph
construction, structural read/write bounds, workflow YAML/headless selection,
dispatch refusals, bounded timepoint execution, export staging/cleanup and a
narrow napari scrolling check.  All fixtures are generated deterministically
inside tests with fixed seeds; no large binary fixtures are committed.

The slower acceptance matrix is marked with the existing `slow` marker and is
excluded from the default run.  Run it locally with:

```bash
make test ARGS='-m slow'
```

That matrix contains the four format/time-series cells (chunked HDF5 ZYX ->
OME-Zarr 0.5 ZYX, OME-Zarr 0.4 ZYX -> chunked HDF5 ZYX, OME-Zarr 0.4 TZYX ->
OME-Zarr 0.5 TZYX and HDF5 TZYX -> HDF5 TZYX), the composite
`aio_watershed_task(mode="gasp")` equivalence/cleanup run, the fresh-process
peak-RSS guard holding a fixed working unit under a clamped budget, and the
sparse huge-apparent disk-backed import/transform/staged-export run.  CI
configuration is unchanged.

Verification ownership stays narrow: `tests/streaming/harness.py`,
`test_reference_workflow.py`, `test_format_matrix.py`,
`test_verification_harness.py`, `test_boundedness_guards.py` and
`tests/widgets/test_streaming_reference_scroll.py` own the shared harness,
reference workflow, format matrix, mode/dispatch/timepoint/export seams,
memory/sparse guards and the narrow napari scroll check.  Algorithm parity and
display decision contracts remain owned by their own suites:
`tests/functionals/prediction/test_unet_streaming*.py`,
`tests/streaming/test_stacked_watershed_streaming.py`,
`test_streaming_gaussian.py`, `test_spatial_resampling.py`,
`test_export_resampling.py`, `test_label_postprocessing.py`,
`test_gasp_streaming.py` / `tests/functionals/segmentation/test_gasp_streaming.py`,
and `tests/widgets/test_streaming_display.py` /
`test_streaming_labels_proofreading.py`.
