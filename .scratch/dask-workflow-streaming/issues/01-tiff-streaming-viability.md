# Which TIFF layouts can stream efficiently?

Type: research
Status: resolved

## Question

For the TIFF layouts Panseg already reads and writes, which can support efficient bounded-memory random reads or incremental writes with its supported tifffile dependencies? Distinguish strip versus tile and page layout, compression, memory mapping versus tifffile's Zarr interface, and time series stored in one TIFF versus sequences of files. Identify unsupported or inefficient cases, the metadata needed to detect them before reading pixels, and the smallest practical evidence for any recommended support. Evaluate reads and writes independently.

## Answer resolution

Read contiguous raw TIFF through memmap and regular tiled or bounded-strip TIFF through tifffile's Zarr view. An oversized compressed strip cannot be made smaller by Dask rechunking. For independent files, stack per-file readers lazily to preserve spatial access within a timepoint. For streaming export, start with an ordered tile iterator into a new OME-TIFF/BigTIFF; preallocated uncompressed TIFF also allows region writes.

Findings are in local commit `28c5fb9c` on `research/tiff-streaming-viability`. Pushing to `origin` failed because SSH could not resolve `github.com` (`Temporary failure in name resolution`). Local context: `git show research/tiff-streaming-viability:docs/research/tiff-streaming-viability.md`.

Open decisions: TIFF segment and read-amplification limits, TIFF store lifetime across Dask scheduler modes, and whether streaming TIFF export standardizes on tiled OME-TIFF or also supports eager-style ImageJ and out-of-order writes.

