# Streaming mode

Workflows can opt into bounded-memory streaming with the workflow-level
`streaming` setting:

- In napari, check **Streaming** in the Input tab before importing.
- In workflow YAML, set `streaming: true`. Workflows that omit the setting (or set
  `streaming: false`) remain eager.
- The workflow editor exposes the same **Streaming** checkbox.

Headless replay uses the workflow YAML setting. When streaming is selected,
every registered task first passes a shared capability and working-set check
before its timepoint wrapper or task body reads pixels. Unsupported tasks,
modes, layouts or working units raise `panseg.core.streaming.StreamingUnsupportedError`
with structured `task_name` and `reason` attributes instead of falling back to
eager execution. Napari shows the refusal as a notification and the headless
CLI prints it to standard error.

## Host-memory budget

Streaming admission uses a conservative host-memory budget of half the
currently available RAM. Override it with an environment variable containing a
non-negative number of bytes:

```bash
export PANSEG_STREAMING_BUDGET_BYTES=4294967296
```

The override is read from the environment on every admission check, so it can
be changed per run. The budget is an admission policy for declared working units
(decoded input, halos, rechunking, task scratch, output buffers, browsing cache
and displayed data), not an operating-system RSS limit. GPU/accelerator
admission is tracked separately from this host budget.
