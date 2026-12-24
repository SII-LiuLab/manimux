---
name: manimux-inference
description: Check model or agent compatibility and select or edit a ManiMux inference strategy.
---

# Model and inference choices

Never start hardware services, connect a robot or cause motion without explicit permission.

## Locate local weights

For a local model, resolve private recipe and station paths relative to the
files that define them. A stale path is a search clue. Check nearby or renamed
directories, deployment records, training outputs, configured model caches
and relevant mounted model directories in scope. Include ignored project files.
Search by run ID, checkpoint step and expected filenames before asking for help.

Check candidates against the training metadata, robot, task, expected files and
normalization data. Exclude empty files, Git LFS pointers and incomplete shards.
Do not load untrusted weights to identify them. Put a unique verified match in
the private draft. For multiple matches, offer recognizable runs to choose from.
If none match, ask for the model name or where it was trained before requesting
an exact path. Skip local weight discovery for a hosted endpoint.

## Determine support

- Identify the requested checkpoint, execution mode and embodiment. Consult the
  matching [runbook](references/deployment/) and [sampling matrix](references/inference-matrix.md).
  For an existing recipe, inspect its resolved settings. A policy used directly
  and the same policy called by [RPent](../manimux-development/references/rpent.md)
  can support different strategies.
- Separate documented support from a live backend's `HELLO.capabilities.sampling_modes`
  where applicable. If no live evidence is available, say so. Never silently
  substitute a sampler or start a service to answer a question.
- For a new checkpoint, compare available training metadata with the inference
  code, adapter and resolved recipe. Check preprocessing, camera order, state,
  normalization, action units/frame, joint and gripper conventions, timing and
  horizon. Surface missing evidence and resolve mismatches before launch. Use
  [development](../manimux-development/SKILL.md) for a missing adapter or backend.

## First trial with a checkpoint

For a free demo, resolve a single `--config`. For a study, review its selected
recipe. When compatible and no strategy is specified,
propose Serial with the full trained horizon and the direct executor.
Preserve the verified cadence, motion limits and any required executor or chunk
cap. Distinguish action rate from model request frequency.

Before the first launch or after a change, give one [short review](../../AGENTS.md#first-conversation).
Summarize how the actual views, action representation and timing compare with
training. State any unknowns or differences. Separate deployment choices such
as starting pose and scheduling from training facts. Ask whether the proposed
setup matches the operator's training and intent. Wait for their answer before
giving commands. Resolve mismatches and recheck affected settings. Agreement
on settings does not authorize startup or motion.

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
