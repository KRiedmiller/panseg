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
