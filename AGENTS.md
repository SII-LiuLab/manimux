# Working with ManiMux

Start with the requested outcome. Read the relevant skill and follow its links
only for unresolved details. Reuse existing bindings and decisions. Ask together
for missing physical facts or choices that would change the result.

## Who starts the services?

The operator does, unless they explicitly ask you to start specific services.
This applies to demos, studies and background processes, including synthetic runs.
Setup, validation, "help me run" and a request for commands are not permission to
launch. Never substitute `manimux up` for a manual handoff.

For a real demo or study, prepare and verify the [environments and station](skills/manimux-station-setup/SKILL.md),
then the [model and inference settings](skills/manimux-inference/SKILL.md).
Use the [manual handoff](skills/manimux-deploy/SKILL.md#manual-launch-commands)
without waiting to be asked. Lead with four standalone commands in order:
**1. Camera, 2. Model / Engine, 3. RoboGUI, 4. Runtime**. Mark missing prerequisites
or external services in their slots. Never invent commands to fill them.
The hardware-free `example-synthetic` needs only RoboGUI and Runtime.

| Request | Start here |
| --- | --- |
| Bind hardware, SDKs, cameras or local paths | [Station setup](skills/manimux-station-setup/SKILL.md) |
| Check model support or change inference | [Inference](skills/manimux-inference/SKILL.md) |
| Plan trials, change repeats, score or analyze recordings | [Experiments](skills/manimux-experiments/SKILL.md) |
| Prepare a demo, deploy a study, preview RoboGUI or diagnose services | [Deployment](skills/manimux-deploy/SKILL.md) |
| Implement or review a driver, adapter, algorithm or UI change | [Development](skills/manimux-development/SKILL.md) |
| Produce media on request | [Demo video](skills/manimux-demo-video/SKILL.md) or [wall capture](skills/manimux-wall-capture/SKILL.md) |

## Scope checks to the change

- For questions, answer from the relevant code, recipe or saved evidence.
  Skip station setup and launch instructions unless requested.
- For YAML changes, inspect the affected recipe or list once with
  `manimux inspect --summary --config FILE` or `--config-list LIST`.
  Use `--local STATION` for a specific station. Omit `--summary` for full detail.
  A successful inspection validates configuration only. If bindings are missing,
  answer what the recipe establishes and identify the unverified station facts.
- For launch or integration work, follow the checks in the owning skill.
  Report the result, any blocker and what remains unverified.

## Hardware and data

Never start hardware services, connect controllers or cause motion without
explicit permission. Leave Prepare, Warmup, Start, Home and release to the operator.
`execute: false` alone does not isolate devices. Keep private bindings, recordings,
credentials and weights out of commits. Preserve raw trials and their metadata.

## Model deployment and experiment switching

Switching compatible experiments reuses the loaded model. Only enable automatic
model deployment, replacement or `policy_switching: on_demand` on explicit request.
For different checkpoints or initialization settings, give the operator matching
model and runtime commands with `--experiment-id`. Verify lifecycle changes against
the requested workflow and preserve compatibility checks.
