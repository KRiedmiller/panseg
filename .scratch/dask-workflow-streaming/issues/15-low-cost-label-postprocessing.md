# Identify low-cost streaming label postprocessing

Type: grilling
Status: open
Blocked by: 05

## Question

Which existing label postprocessing paths are practical early additions for timepoint or spatial streaming? Evaluate whether biggest-instance removal and foreground-probability filtering can share bounded sparse reductions and label remapping. Check whether connected-component relabeling or nuclei-based correction is similarly cheap once seam reconciliation, label cardinality, and ROI memory are accounted for. Choose what to include and specify inexpensive evidence for result parity and bounded memory.

Start with [Classify every workflow task for streaming](05-workflow-task-capabilities.md) and its linked audit.
