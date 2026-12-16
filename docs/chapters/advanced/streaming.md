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

Staging lifetime is tied to the lazy result: each timepoint's private staging
file has a non-serialized `ResourceOwner`/`ResourceLease` attached to the
result image's `runtime_resources`, is released automatically after all of its
planes were consumed or on failure/cancellation, and is removed by explicit
`release_runtime_resources()`/`with result:` or when the lazy result is dropped
and garbage collected. Reading a released, cancelled, aborted or exhausted
staging state raises a structured refusal; it never returns zero labels.
Timepoints are solved and projected in increasing order: the next timepoint's
solve task depends on the previous timepoint's serialized plane-read barriers,
so its staging is released before the next timepoint creates staging (at most
one live staging file per run) while lazy per-timepoint outputs preserve their
independent label spaces and can be computed separately without deadlock. A
failed timepoint aborts only staging states in its own timepoint-run group;
concurrent independent runs keep their staged outputs intact.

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
