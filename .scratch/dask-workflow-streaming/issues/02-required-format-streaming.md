# How can OME-Zarr and HDF5 stream safely with Dask?

Type: research
Status: resolved

## Question

Which interfaces available with Panseg's supported Dask, Zarr, OME-Zarr, and h5py versions can read and write single-resolution images and time series without whole-array materialization? Compare chunk alignment, file or store lifetime across delayed reads, scheduler and locking constraints, safe incremental writing, and preservation of axis and physical metadata. Identify constraints the shared image and workflow designs will need to honor; include native Zarr if the same findings apply. Leave unstable or unsupported combinations explicit.

## Answer resolution

OME-Zarr 0.4/0.5 and native Zarr can use `dask.array.from_zarr` and write blockwise with exclusive chunk/shard ownership. HDF5 can reopen a read-only dataset by path/key per block and needs a single owner for writing. Both need bounded work in flight and staged publication. Tiny local probes verified lazy Zarr reads and HDF5 handle/scheduler behavior. Follow-up decisions include the tested direct Dask constraint, preservation of physical origin, linked labels for multiscale sources, and the overwrite/append contract. NGFF 0.5 output must set `dimension_names`.

Findings are in local commit `3c7981ef`: `git show research/required-format-streaming:docs/research/required-format-streaming.md`. Push to `origin` was blocked by GitHub SSH authentication (`Permission denied (publickey)`).

