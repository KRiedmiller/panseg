# Define shared spatial resampling for streaming

Type: grilling
Status: open
Blocked by: 05

## Question

What shared resampling design can serve both rescale tasks and scale-to-origin export while preserving Panseg's spatial coordinates, shape rounding, and time/channel axes? Decide which interpolation orders to support initially and how each output block finds its input on the global grid. Determine whether higher-order interpolation needs an out-of-core spline prefilter or stays eager. Include cheap parity cases for awkward scale factors, boundaries, and labels.

Start with [Classify every workflow task for streaming](05-workflow-task-capabilities.md) and its linked audit.

