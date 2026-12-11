# What does napari materialize from Dask-backed layers?

Type: research
Status: resolved

## Question

For Panseg's supported napari versions, what do single-resolution Dask-backed Image and Labels layers compute during creation, contrast initialization, browsing 2D slices or timepoints, 3D display, and replacement after a task? Check dtype, metadata, and storage-lifetime constraints that affect the layer bridge, and identify actions that cannot be promised for larger-than-RAM data. Exclude pyramid behavior.

## Answer resolution

PanSeg pins napari 0.10.0. Image and Labels keep the Dask array as layer data, but materialize a full displayed plane in 2D and the full displayed volume in 3D. Initial Image contrast defaults to the first raw view (or the dtype range for `uint8`); explicit limits avoid that calculation. Post-task remove/add repeats initial slicing, and live backing data must outlast every reader. A tiny Qt probe confirmed the slice behavior; a separate probe showed native Dask Labels paint changed the graph without persisting to Zarr.

Decisions for follow-up: gate display by the requested plane/slab/volume; choose contrast and cache policies; decide whether streaming Labels stay read-only; and specify result publication and backing-store lifetimes.

Local findings commit `d81ba2a3`, based on `183c2c00`. Read it with `git show research/napari-dask-layer-behavior:docs/research/napari-dask-layer-behavior.md`. Push to `origin` was blocked: default SSH failed host-key verification, the retry with GitHub-published keys failed DNS resolution, and HTTPS had no credentials.

