---
name: manimux-deploy
description: Preview RoboGUI, prepare manual launch commands or check a managed ManiMux deployment.
---

# Deployment

Never start hardware services, connect controllers or cause motion without explicit permission.
A request for commands or checks leaves startup to the operator.

## Offline preview

For a visual preview, give `uv run manimux-robogui --robot yam --demo --host 127.0.0.1 --port 8086`.
For an interactive synthetic trial, use the [two-terminal example](../../manimux/configs/experiments/example-synthetic/README.md).
Neither requires a station, weights or a study interview.

## Prepare a manual launch

1. Reuse the [station](../manimux-station-setup/SKILL.md) and matching
   [model runbook](../manimux-inference/references/deployment/). For a free rollout,
   use one `--config`. For a [study](../manimux-experiments/SKILL.md), use `--config-list`.
   A list offers both **Prepare Run** (unscored practice) and **Prepare Experiment**
   (layout and repeat tracked, valid scores count toward study progress).
   Apply the [first-trial review](../manimux-inference/SKILL.md#first-trial-with-a-checkpoint)
   for a new or changed checkpoint, adapter or action contract.
2. Inspect the effective configuration once. Reuse a current result for unchanged
   inputs. Run the applicable disconnected camera and local model or engine `--check`
   in their own environments. For hosted APIs, check the required environment variable
   by name without printing its value. Skip local model startup and checks.
3. For RPent, verify the isolated planner, measured workspace and motion profile.
   Flag missing table calibration. Check offline motion construction and follow
   [RPent acceptance](../manimux-development/references/rpent.md#acceptance-and-migration),
   including the synthetic tool and Finish probes. For a new or modified integration,
   require [disconnected validation](../manimux-development/SKILL.md#deployment-handoff-requires-a-complete-run-without-hardware-commands).
4. Report blockers before presenting commands as runnable. Follow the model's own
   launcher, including [Ora](../manimux-inference/references/deployment/ora-yam.md)
   and [Fast-RUA](../manimux-inference/references/deployment/fast-rua-yam.md).

## Manual launch commands

Give one labelled, standalone command per required local terminal in order
(Camera, Model or Engine, RoboGUI, Runtime). Identify hosted or reused services.
Use verified absolute paths, inline non-secret environment settings and consistent
config, station and experiment IDs where supported. No shared shell setup.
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
