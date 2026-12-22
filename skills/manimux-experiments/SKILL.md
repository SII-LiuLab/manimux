---
name: manimux-experiments
description: Build, validate, launch, and evaluate a scaled ManiMux real-robot study (Mode 2: --config-list with tasks, scoring rubrics, layouts, repeats, and trajectory/PRM reports), and format the 4 standalone manual launch commands.
---

# ManiMux Experiments (Mode 2: Scaled Real-Robot Study)

## Safety & semi-interactive rules

- **Never touch hardware without explicit permission:** Do not connect controllers, start services, or trigger robot motion (`Prepare`, `Warmup`, `Start`, `Home`, release). Asking for configs or launch commands never authorizes starting services.
- **Walk step-by-step with the human:** Follow [`AGENTS.md`](../../AGENTS.md#semi-interactive-workflow-human-in-the-loop-at-every-stage) in order:
  1. **Stage 1 — Robot & Station** ([manimux-station-setup](../manimux-station-setup/SKILL.md))
  2. **Stage 2 — Model / Agent Contract** ([manimux-inference](../manimux-inference/SKILL.md))
  3. **Stage 3 — Compared Inference Strategies & Recommended Baseline** ([manimux-inference](../manimux-inference/SKILL.md))
  4. **Stage 4 — Conversational Study Protocol Interview & Offline Validation** (below)
  5. **Stage 5 — Four Standalone Manual Launch Commands** (`#manual-launch-commands`)
- Apply the [model deployment boundary](../../AGENTS.md#model-deployment-and-experiment-switching): compatible tasks/strategies within one loaded model switch idle in RoboGUI; different checkpoints or model init flags require manual `Model` + `Runtime` restarts with matching `--experiment-id` (never enable `policy_switching: on_demand` unless explicitly requested).

## Start from the user's experiment

Confirm whether the user wants **Mode 1 · Demo / Free Rollout** (`manimux run --config <file>`, routed to [manimux-deploy](../manimux-deploy/SKILL.md), no rubric or layout interview needed) or **Mode 2 · Scaled Study** (`manimux run --config-list <file>`, formal task/method/layout tracking and rubric scoring). Reuse an answer already clear from the user's prompt.

### Conversational study interview (ask concisely, never dump a YAML form)

Inspect existing configs first so you only ask for unresolved decisions in small, plain-language batches (never impose another project's task list, 10-layout budget, or rubric weights as unconfirmed defaults):

| Study dimension | Confirm with the user in plain language |
|---|---|
| **Tasks & prompts** | Single-task or multi-task study? What instruction should the robot receive? (Preserve a checkpoint's trained `run.task_prompt` verbatim; keep `experiment.task` as the stable ID.) |
| **Compared methods** | Which inference strategies or models are being compared? Propose ManiMux's recommended baseline (`train_time_rtc` + `chunktrust`/`autohorizon` for prefix-trained weights, `rtc`/`async` otherwise, `rtc_retime` for high-dynamic/UMI) if undecided. |
| **Scoring rubric** | Binary success (`0/1`) or staged partial credit? What observable physical milestones define each score, and is scoring based on final state or highest achieved milestone? |
| **Layouts, pose & bounds** | How many scene layouts and repeats per layout? Optional [reference overlay images](references/reference-images.md)? Named initial pose from `embodiment/initial_poses/` (never invent joint angles) and per-rollout timeout (`run.max_control_steps` in control ticks) / invalid-trial rules? |
| **Storage root** | Where should `recording.root` store episodes? (Inspect existing progress; never silently change roots to bypass completed trials.) |

### Authoring the study cleanly

1. **Task YAML (`manimux/configs/tasks/`):** Store `run.task_prompt`, `run.max_control_steps`, available layouts, named initial pose, and inline `evaluation` (`kind: stages` with explicit `{id, label, score, success}` options — list `0` and `1` explicitly even for binary tasks).
2. **Deliberate variants (`manimux/configs/experiments_local/experiments/<model>/<task>/`):** Use shallow `_base_.yaml` inheritance (`manimux.configuration.compose`), declare `experiment.task` and `experiment.variant`, and keep `run.output_dir` out of variants.
3. **Config list (`manimux/configs/experiments_local/lists/<study>.yaml`):** Define stable `id`, `recording.root`, and entries `{id, config, label?, trials}` (`trials` owns layout subsets and repeat counts; algorithm overrides belong in variants, never list entries). Version rubrics without mutating historical snapshots ([storage protocol](../../guideline.html#experiment-lists)).
4. **Disconnected validation:** Run `manimux inspect --config-list <path> --local <station> --index`, `manimux doctor`, and camera/model `--check`. Present a concise summary of authored files, resolved timing/windows, output paths, and check results to the user before giving launch commands.

## Manual launch commands

Always return **four labelled code blocks: `1. Camera`, `2. Model`, `3. RoboGUI`, `4. Runtime`**:

- **One standalone single-line command per block:** Each command must paste into a fresh terminal from *any* directory and run with one Enter press — **no shared setup block, no prior `cd`, `export`, `source`, or `conda/venv activate`**. Put required non-secret env vars inline (`NAME=value /abs/path/python ...`); never paste secret keys into commands.
- **Verified target-host absolute paths:** Expand every placeholder (`<runtime-env>`, `<model-env>`, `<experiment.yaml>`, `<station.yaml>`) to verified absolute paths on the target machine (ask if any path is unknown; keep committed files portable). If `<model-env>` does not have `manimux` installed in `site-packages`, prefix slot 2 inline with `PYTHONPATH=/abs/path/to/manimux` so it runs cleanly from any working directory. Use the exact same `--config` or `--config-list`, `--local <abs-station.yaml>`, and optional `--experiment-id` across Camera, Model, and Runtime.
- **Account for all 4 slots every time:** If slot 2 uses a hosted Cloud API (no local model server) or an already-running external endpoint, explicitly state that in slot 2 (and remind the user to export their API key in Terminal 4) rather than omitting the slot. For `Ora` (`SGLang`/`TRT-LLM`) or `Fast-RUA` (`vLLM`), put the exact `manimux engine ... --serve` command in slot 2.
- **Operator handoff note:** Remind the operator that starting the 4 terminals never moves hardware — they operate **Task/Method/Layout → Prepare → Warmup → Start → Finish → Score** in RoboGUI with an E-Stop in reach, and **stop `Runtime` (Terminal 4) first (`Ctrl-C`)** when shutting down.

## Stable storage & offline evaluation

Experiment recordings are first-class research evidence — never delete raw episodes, rejected responses, or timing traces during cleanup.

- **Evaluating saved trials:** Follow [Evidence & reporting](references/evidence-and-reporting.md), [HTML trajectory/smoothness reports](references/evaluation-reports.md) (`python -m manimux.evaluation --task-dir ...` for NLDLJ/NSPARC), [Human & seam metrics](references/human-and-seam.md), [PRM-as-a-Judge](references/prm.md), and [Record schemas](references/records.md). Identify cohorts from recorded config/rubric snapshots rather than current disk filenames, and report finalized, invalid, and missing trials transparently.
- **Explicit rollout deletion/retest:** Only when requested by the operator, inspect saved metadata and guide archival through RoboGUI's **Experiment records** panel (`_archive/deleted` with audit receipt and `.deleted` ID reservation, preserving undo and excluding archived rollouts from analysis).
