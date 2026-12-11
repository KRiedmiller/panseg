# Define what counts as one streaming time series

Type: grilling
Status: resolved

## Question

What time-series inputs must both entry points treat as one logical image: a dataset with a time axis, an ordered file sequence, or both? Decide how the design preserves time and channel axes, frame order, time spacing, and frame selection, and how it reports incompatible frames. Ground the discussion in existing `PanSegImage` layouts and napari and headless input behavior. Define the logical semantics here; choose format-specific support separately.

## Answer

- Both napari and headless workflows recognize two representations of a time series: one dataset with a time axis, or an explicitly grouped sequence of files with one timepoint per file. Sequence members use Panseg's existing natural filename order. A flat headless directory stays a batch by default; grouping it as a series must be explicit. Format and layout eligibility, including TIFF, is decided in [Decide which format and layout combinations stream](07-streaming-format-matrix.md).
- Both representations use the same time selection. Resolve the selection before pixel I/O: skip unselected sequence members for pixel reads and request only the selected time range from a dataset. Storage may decode a chunk that spans additional frames. A selection yielding one frame produces a still image, as it does for a single dataset today.
- Preserve Panseg's current time-unit behavior. Use the existing handling of known physical spacing, leave unknown spacing unknown, and display frame indices in napari.
- Preserve the current channel model: expose one image per channel, each with the same selected timepoints. Tasks that take multiple time series pair frames by index and keep the existing frame-count and time-spacing checks.
- Before reading any pixels from a selected file sequence, validate the metadata of every selected member for matching shape, layout, channel count, and voxel size. Report the offending file and the field that differs.

