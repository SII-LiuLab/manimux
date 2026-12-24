---
name: manimux-experiments
description: Plan or edit a ManiMux study, check trial counts and comparability, or analyze saved rollouts.
---

# Experiment design and evidence

Never start hardware services, connect controllers or cause motion without explicit permission.

## Edit an existing study

Read the list and the relevant variants. Change only the requested fields.
For example, edit `trials.repeats` in the selected entries to extend a study.
Keep its IDs, recording root, trained prompts and historical records intact.

Run `manimux inspect --summary --config-list LIST` with the appropriate station.
Report the affected entries and planned counts. Remaining trials require scored
records. Check any rejected history before claiming progress. `--index` writes
a derived inventory and belongs only to explicit index maintenance.

## Design a comparison

- For a study the operator wants to run, resolve the
  [station and environments](../manimux-station-setup/SKILL.md) and
  [model](../manimux-inference/SKILL.md) before validating the list. If bindings
  are missing, distinguish a draft plan from a runnable study. Never substitute
  a synthetic station for a real one.
- Start with the study design. Reuse the user's requirements and existing files.
  Ask together for missing tasks, methods per task, layout IDs and repeats per
  condition, scoring, initial pose, stopping rule and storage root. A free rollout
  uses `--config` without a study interview.
- Keep prompts and versioned rubrics in task YAML, model and inference settings
  in variants, and layout subsets, repeats and `recording.root` in the
  [list](../../manimux/configs/lists/README.md). Keep private variants and lists
  under `manimux/configs/experiments_local/`. Use new variant IDs for changed conditions.
- Build one list entry per requested task and method. Preserve unequal layout
  sets and repeat counts. Inspect the list and report trials per task and in total
  by summing each entry's layout count × repeats.
- Compare the resolved plan before attributing a difference to one algorithm.
  Check control frequency, nominal running time, action spacing, executor and
  execution mode. Verify checkpoint, prompt, pose, [reference layouts](references/reference-images.md)
  and scoring from the underlying recipes. Flag unintended differences before
  changing them. If `require_reference` is true, check the saved Top image for
  each task and layout. Explain how to capture missing references before
  **Prepare Experiment**. Do not weaken a study's reference requirement.
- Finish a runnable study with the [four manual commands](../manimux-deploy/SKILL.md#manual-launch-commands)
  by default. Never start services without an explicit startup request.

## Analyze saved trials

Use recorded configuration and rubric snapshots. Separate finalized, invalid,
unscored and missing trials. Preserve all raw data. For an explicit retest request,
use RoboGUI's reversible archive and retain the audit record.

[Evidence](references/evidence-and-reporting.md) · [Records](references/records.md) ·
[Trajectory reports](references/evaluation-reports.md) · [Human motion and seams](references/human-and-seam.md)
