# Define a chunked Gaussian filter with eager parity

Type: grilling
Status: open
Blocked by: 05

## Question

What halo, padding, and sigma rules let chunked Gaussian smoothing match Panseg's VIGRA path across block seams and at image borders? Decide which dimensions and parameter ranges to support and what small evidence establishes parity on narrow axes and uneven chunks. Consider whether reusing VIGRA on bounded blocks is enough.

Start with [Classify every workflow task for streaming](05-workflow-task-capabilities.md) and its linked audit.

