---
name: manimux-inference
description: Check model or agent compatibility and select or edit a ManiMux inference strategy.
---

# Model and inference choices

Never start hardware services, connect a robot or cause motion without explicit permission.

## Determine support

- Identify the requested checkpoint, execution mode and embodiment. Consult the
  matching [runbook](references/deployment/) and [sampling matrix](references/inference-matrix.md).
  For an existing recipe, inspect its resolved settings. A policy used directly
  and the same policy called by [RPent](../manimux-development/references/rpent.md)
  can support different strategies.
- Separate documented support from a live backend's `HELLO.capabilities.sampling_modes`
  where applicable. If no live evidence is available, say so. Never silently
  substitute a sampler or start a service to answer a question.
- For a new checkpoint, verify normalization, camera order, action representation,
  timing and horizon against the training contract. Use [development](../manimux-development/SKILL.md)
  for a missing adapter or backend.

## Change a strategy

Keep the user's requested comparison intact. For an untested adapter or checkpoint,
start with a supported Serial baseline. For continuous execution, consider Async,
RTC with a verified guidance hook, or Train-Time RTC with matching prefix training.
Check adaptive horizons separately. Explain the tradeoff relevant to this task.

Use [scheduling semantics](references/inference.md) when changing timing. Async
`progress` and `refill` interpret `chunk_policy_steps` differently. Generate supported
comparisons with [build_inference_matrix.py](../../scripts/experiments/build_inference_matrix.py)
from a verified base. Inspect the resulting recipe or list and flag unintended changes.

For warmup, keep the selected sampler, adapter, IK, executor and timing. Distinguish
offline observations from an operator-controlled warmup on a connected station.
