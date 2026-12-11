# Decide how napari displays and edits streaming images

Type: grilling
Status: resolved
Blocked by: 03, 06, 08

## Question

Which 2D and 3D views can napari offer within the memory budget for single-resolution streaming images and labels, and what should happen before a view would exceed that budget? Decide how to initialize contrast, bound cached data, handle label editing, and keep the backing store alive while a replaced result still has readers. Address the cases where one plane or one timepoint alone exceeds the budget. Pyramids are out of scope.

Use [What does napari materialize from Dask-backed layers?](03-napari-dask-layer-behavior.md), [Choose the shared image and storage interface](06-shared-image-interface.md), and [Decide how workflows enforce bounded memory](08-execution-contract.md).

## Answer

- **Budget the requested view.** Offer native single-resolution 2D browsing and spatial 3D when the requested view fits. Keep `T` as a slider axis: a 3D view of `TZYX` can show one `ZYX` timepoint, but `TYX` must not become a spatial volume. Check the actual plane, slab before projection, or volume before reading pixels, including when adding a layer, showing it, changing axis order, or switching view modes. Include relevant storage decoding, graph dependencies and display buffers in the allowance. If a view is denied, show a blank view with a reason, leave the lazy image selectable for Panseg tasks and export, and allow navigation back to an admitted view. No automatic preview or pyramid is required.
- **Keep the guard local.** Use stock napari `Image` and `Labels` layers. Construct a streaming layer hidden, install a per-layer guard at the pinned napari slice-request seam, then add and show it. Isolate the private adapter in Panseg's publishing code and delegate admitted requests to napari. Viewer event callbacks alone are too late. Reuse napari's Dask browse cache under the execution budget; a cache hit does not exempt a request from admission.
- **Contrast and editability.** Initialize and reset contrast from an admitted displayed slice using existing behavior where possible, and keep manual contrast controls. Publish streaming Labels as read-only and exclude them from Panseg proofreading. Preserve eager layer editing. Invalidate or identity-check active proofreading sessions and pending writes so an old session cannot edit a replacement with the same name.
- **Supported entry points.** Streaming import and export are supported through Panseg's Open and Export paths. Native napari loading and saving are outside the streaming contract. Do not add action-by-action interception or disable native menus, plugins, or other napari actions merely to enforce Panseg's budget. Only the guarded display path and supported Panseg operations carry the bounded-memory guarantee.
- **Replace safely.** Prepare and validate a guarded replacement before removing the old layer. On preparation failure keep the old layer; on a valid result with an oversized current view, publish it with a blocked view. Preserve image identity and metadata across the layer bridge and retain any old backing resource until dependent graphs, tasks and in-flight reads finish. Removing a layer is not itself permission to retire the backing data.
- **Cheap verification.** Use tiny read-counting lazy Image and Labels fixtures with a deliberately low allowance. Assert zero pixel reads for denied construction/show, plane, slab and 3D requests; check recovery and task access to a blocked view. Verify that contrast initialization stays within the admitted view and that same-name replacement keeps streaming labels read-only and rejects stale proofreading writes.
