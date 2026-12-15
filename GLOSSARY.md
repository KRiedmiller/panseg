# Panseg

Panseg processes microscopy images and segments them through workflows run in napari or headlessly.

## Language

**Streaming workflow**:
A workflow that can process an input, intermediate, or output image larger than available memory without loading that whole image into memory.

**Time series**:
One logical image made up of ordered timepoints. The timepoints can belong to one dataset or come from a group of files that the user identifies as one series.

**Timepoint streaming**:
Processing a time series without keeping the whole series in memory. An individual timepoint and its working data may still need to fit in memory.

**Spatial streaming**:
Processing an image or timepoint without keeping its full spatial extent in memory. A path may support streaming along only some spatial axes, such as processing one XY plane at a time along Z.

**Stacked watershed**:
A watershed run independently on each 2D plane of a 3D image. Segment labels are unique across the volume, but no segment connects across planes.

**GASP**:
Agglomerative clustering of a superpixel graph using signed boundary evidence, used to merge an over-segmentation into a final segmentation.

**Superpixel**:
A connected label region produced by a watershed over-segmentation. Each superpixel is a node in the region adjacency graph.

**Region adjacency graph (RAG)**:
A graph whose nodes are superpixels and whose edges join adjacent superpixels, carrying accumulated boundary evidence.

**Working unit**:
The bounded data a task must hold at once for the shared memory check, such as one XY plane or a graph's node and edge counts.

**Batch**:
A set of independent workflow inputs, each processed as a separate job. An input in a batch can itself be a time series.

**Inference patch**:
The spatial region whose predictions Panseg retains from one model forward. The halo is the surrounding input context read for that forward.

**Model increment**:
The spatial alignment unit imposed by the model's pooling geometry. Patch stride is the nominal spacing between starts on the regular patch grid and can span multiple increments.

