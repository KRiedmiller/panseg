# Choose the first streaming workflow and its cheap verification

Type: grilling
Status: open
Blocked by: 05, 07, 08, 10, 11, 12, 16

## Question

Which realistic segmentation workflow should drive the rollout across napari and headless mode, and what inexpensive evidence will show that larger-than-RAM inputs, intermediates, and outputs stay bounded? Decide representative image and time-series paths for the required formats, CPU-friendly coverage of numerical equivalence and chunk boundaries, and checks that detect a full read, full allocation, or eager write without allocating huge fixtures or requiring a large GPU.

The reference workflow must include the method selected in [Choose the first streaming watershed method](12-streaming-watershed.md) and the GASP path from [Design bounded-memory GASP agglomeration for streaming](16-gasp-streaming.md). Use [Classify every workflow task for streaming](05-workflow-task-capabilities.md), [Decide which format and layout combinations stream](07-streaming-format-matrix.md), [Decide how workflows enforce bounded memory](08-execution-contract.md), [Decide how napari displays and edits streaming images](10-napari-streaming-display.md), and [Design bounded-memory native U-Net inference](11-native-unet-streaming.md) to select the workflow and verification strategy.

