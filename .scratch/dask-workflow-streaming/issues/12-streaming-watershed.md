# Choose the first streaming watershed method

Type: grilling
Status: open
Blocked by: 05

## Question

Which existing distance-transform watershed mode should provide segmentation in the first streaming workflow? Compare stacked watershed, which only needs one XY plane and its scratch at a time if results are written incrementally, with blockwise watershed, which requires bounded checkerboard state and relabeling. Specify which axes and size limits the chosen mode supports. Preserve mask, label, and boundary behavior for that mode, and decide what happens when the plane or block plan cannot fit. Whole-volume watershed and global graph solvers are not required for this first path.

Start with [Classify every workflow task for streaming](05-workflow-task-capabilities.md) and its linked audit.

