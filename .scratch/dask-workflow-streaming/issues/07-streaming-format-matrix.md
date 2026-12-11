# Decide which format and layout combinations stream

Type: grilling
Status: resolved
Blocked by: 01, 02, 04

## Question

What support matrix should Panseg publish for its existing workflow input and output formats? State which OME-Zarr and HDF5 layouts stream, which TIFF read and write layouts meet the efficiency bar, and where Panseg keeps eager support or reports that a streaming path is unavailable. Include applicable time-series representations and identify any input discovery changes needed for napari and headless mode. Defer PNG and JPEG streaming investigation until the required formats are supported and reassess only if the work is cheap.

Use [Which TIFF layouts can stream efficiently?](01-tiff-streaming-viability.md), [How can OME-Zarr and HDF5 stream safely with Dask?](02-required-format-streaming.md), and [Define what counts as one streaming time series](04-time-series-contract.md).

## Answer

The first streaming release targets local, fixed-shape inputs and fresh output destinations. Existing eager support stays available. In streaming mode, report ineligible layouts or destinations before pixel processing or writing; do not fall back to eager execution.

| Format | Streaming read | Streaming write |
| --- | --- | --- |
| OME-Zarr | NGFF 0.4 and 0.5 local stores. Resolve the selected image or label group and read its base resolution; the presence of other levels does not prevent import. Storage reads must fit the budget. | NGFF 0.5, single-resolution. Use the same image and label hierarchy, keys, source-link metadata, label semantics, and calibration as the existing eager exporter for the same fresh destination. Share metadata rules across both paths, including required axis names; do not create a streaming-only label format or add source pixels or pyramid levels. |
| HDF5 | Selected root-level or nested image dataset, contiguous or chunked. Use bounded slices for contiguous data; for chunked data, require supported filters and a decoded storage chunk that fits. Use metadata or an explicit user/workflow layout when the axes are ambiguous. | A chunked dataset at the configured key in a new file, with one writer and the existing axis and calibration attributes. |
| TIFF | First eligible series of a single TIFF, or an explicitly grouped sequence of independent TIFFs. Support eligible raw memory-mapped layouts and tested tiled or stripped layouts. Admit a layout only where its actual read or decode unit fits the budget and its read amplification is reasonable for the requested operation. A whole-plane compressed strip may be viable for plane or timepoint access but does not qualify for efficient sub-plane reads. Keep linked multi-file OME-TIFF and layouts that require oversized or unsupported decodes outside initial streaming support. | A new tiled, single-file OME-TIFF with one ordered writer, using BigTIFF when required by the size bound. Keep axis and voxel/time calibration behavior as close to eager export as the tiled OME-TIFF representation permits. No streaming ImageJ output, append, or in-place update. |
| Native Zarr | Legacy input: include streaming only if the existing key/layout resolver and shared Zarr array reader suffice with very little extra code. Otherwise leave eager support as-is pending eventual removal. | No export. |
| PNG and JPEG | Eager only for now. Revisit after the required formats are supported, and only if both investigation and implementation are cheap. | No export. |

- **Time series and discovery.** Apply [Define what counts as one streaming time series](04-time-series-contract.md) to eligible sources, including an explicit T axis and explicitly grouped inputs with one timepoint per member. The headless `.zarr` discovery fix is being handled separately and is expected to land before streaming implementation. Verify direct and explicitly grouped paths after it lands and preserve ordinary batch-folder behavior; do not duplicate the discovery fix here.
- **Calibration.** Keep Panseg's existing handling of voxel size, time spacing, and units, including unknown timing. Keep the current spacing-only interpretation of physical coordinates; do not add an origin field or a new warning for nonzero OME-Zarr translation.
- **Publication.** Validate that the destination is fresh, stage writes privately, then publish the completed output. Do not modify an existing HDF5 file or Zarr store in streaming mode, even if the requested key is unused. File bytes and physical chunking can differ from eager output, but the logical contents and user-visible metadata follow the same rules for the same target format and layout.
- **Verification.** Use small read-counting fixtures for contiguous and chunked HDF5, both OME-Zarr input versions, and TIFF tile/strip boundaries and refusal paths. Round-trip axes, timing, and integer labels, comparing the streaming and eager OME-Zarr group layout and metadata. Check that an existing destination or failed write cannot expose partial output. Use [Decide how workflows enforce bounded memory](08-execution-contract.md) to settle shared read budgets and in-flight limits.

