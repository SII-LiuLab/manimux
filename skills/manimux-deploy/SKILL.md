---
name: manimux-deploy
description: Prepare a demo or study, verify its environments and return four manual launch commands. Also covers offline previews and managed deployment.
---

# Deployment

Never start hardware services, connect controllers or cause motion without explicit permission.
Default to manual commands. Never start services (including synthetic, background
or tmux sessions) unless the user explicitly asks you to start them. Permission
to launch a service does not authorize robot operation.

## Offline preview

Check Python 3.11/3.12 and uv first. For a fresh checkout, prepare the root
environment with `uv sync --locked --no-dev` from the repo root. Keep independent
robot and model environments out of root sync.

- Visual preview only: give `uv run --locked --no-dev manimux-robogui --robot yam --demo --host 127.0.0.1 --port 8086`.
- Synthetic trial: run
  `uv run --locked --no-dev manimux inspect --summary --config-list manimux/configs/lists/example-synthetic.yaml`.
  Give the [two commands](../../manimux/configs/experiments/example-synthetic/README.md)
  for RoboGUI (without `--demo`) and Runtime. Skip `up`, `doctor`, station setup,
  camera checks and model installs. Empty camera panes are expected. Use
  **Prepare Run** for unscored practice. The 600-step budget is about six seconds.

## Prepare a manual launch

1. Check the [station and environments](../manimux-station-setup/SKILL.md) even
   on a first clone. Resolve missing SDKs, submodules and weights using the matching
   [model runbook](../manimux-inference/references/deployment/). For a free rollout,
   use one `--config`. For a [study](../manimux-experiments/SKILL.md), use `--config-list`.
   A list offers both **Prepare Run** (unscored practice) and **Prepare Experiment**
   (layout and repeat tracked, valid scores count toward study progress).
2. Inspect the effective configuration once. Reuse a current result for unchanged
   inputs. Run the applicable disconnected camera and local model or engine `--check`
   in their own environments. Treat placeholder serials such as `REPLACE_LEFT_CAMERA`
   as unresolved even when the check succeeds. A policy config check does not
   verify weights. For hosted APIs, check the required environment variable
   by name without printing its value. Skip local model startup and checks.
3. For RPent, verify the isolated planner, measured workspace and motion profile.
   Flag missing table calibration. Check offline motion construction and follow
   [RPent acceptance](../manimux-development/references/rpent.md#acceptance-and-migration),
   including the synthetic tool and Finish probes. For a new or modified integration,
   require [disconnected validation](../manimux-development/SKILL.md#deployment-handoff-requires-a-complete-run-without-hardware-commands).
4. Check `execute`, `move_to_start_on_connect`, required layout references and
   video support. Some example recipes enable motion. Report blockers before
   presenting commands as runnable. Follow the model's own
   launcher, including [Ora](../manimux-inference/references/deployment/ora-yam.md)
   and [Fast-RUA](../manimux-inference/references/deployment/fast-rua-yam.md).

## Manual launch commands

Complete the [first-trial review](../manimux-inference/SKILL.md#first-trial-with-a-checkpoint)
before handing over commands. Reuse confirmation for the same settings.
Once confirmed, flag any motion risk and give all four steps proactively.
Offer a friendly, optional link to the saved config or list. Explain in one
sentence which settings the operator can review there. Do not require a file
review or another reply to receive commands.
Tell the operator to run each local command in a separate terminal in order
and keep the terminals open. Give each command its own single-line code block.

1. **Camera** — the selected camera service in its SDK environment.
2. **Model / Engine** — the model runbook's launcher in its own environment.
3. **RoboGUI** — the matching robot preset, host and port.
4. **Runtime** — the robot interpreter and the selected config or list.

Each command must work in a fresh shell. Use quoted absolute paths and include
any needed `cd` or non-secret settings on that same line. No shared variables.
Use the same station, config/list and experiment ID where supported. For hosted
or reused services, mark the slot external and name any required variable in the
Runtime slot. Mark blocked steps and explain how to unblock them.

After the commands, give a clickable RoboGUI URL using the selected browser
host and port. Tell the operator to open it once the services are running.
Do not claim it is live without checking. Once Runtime is ready, guide them
to **Prepare Run** for a demo or **Prepare Experiment** for scoring.
Use the actual panel name, **Demo setup** for a single config or **Trial setup**
for an experiment list.
Leave Prepare, Warmup, Start, Finish and Home to the operator with an E-stop
in reach. Prepare or Home can move hardware. Stop Runtime first.

## Managed launch

Only use `up` when requested and authorized. For a preflight alone use `doctor`
with the same single supported `--config` and service options, or `--demo`.
It checks the services it owns. Skip duplicate probes. Manual launches and lists
do not require tmux or `doctor`.

Use `status --json` for managed health. On authorized shutdown signal once,
keep dependencies available through cleanup, and leave physical support and
release confirmation to the operator. Never force shutdown or release torque.
