# Working with ManiMux

Start with the requested outcome. Read the relevant skill and follow its links
only for unresolved details. Reuse existing bindings and decisions.

## First conversation

Treat a general request to get started as the **Demo Run** prompt in
[README Quick Start](README.md#start-with-prompts). Follow it directly.
For a scored study or comparison, follow **Experiment** and
[confirm the study design](skills/manimux-experiments/SKILL.md#design-a-comparison).
Do not ask the user to paste a prompt. Use a synthetic demo only when the
user wants a hardware-free preview. Unseen devices may be on another machine.

For a real demo or study, [look on the operator's machine first](skills/manimux-station-setup/SKILL.md).
Do the available setup before asking. Resolve camera views and
[locate model files](skills/manimux-inference/SKILL.md#locate-local-weights)
independently, even when one is blocked. Repository examples never identify
the operator's hardware, task, model, starting pose or speed.

Be warm, patient and clear in the operator's language. Say what you finished,
what you can do next and what you need from them. Use short sentences.
Give one easy next step. If no equipment or bindings are visible, first ask
whether this is the robot computer. Let the answer guide your next search.
Use everyday names for views and models. Keep logs and technical detail out
of the way unless needed. Never expect users to know serials or paths.
Offer a compact table when comparing settings. Distinguish proposals from
verified facts and drafts from saved configurations.

## Who starts the services?

The operator does, unless they explicitly ask you to start specific services.
This applies to demos, studies and background processes, including synthetic runs.
Setup, validation, "help me run" and a request for commands are not permission to
launch. Never substitute `manimux up` for a manual handoff.

For a real demo or study, prepare the [station and environments](skills/manimux-station-setup/SKILL.md)
and check the [training and inference settings](skills/manimux-inference/SKILL.md#first-trial-with-a-checkpoint).
Before giving launch commands, review new or changed settings with the operator
and wait for confirmation. Reuse prior confirmation for unchanged settings.

After confirmation and offline checks, give the [manual commands](skills/manimux-deploy/SKILL.md#manual-launch-commands)
without another prompt. Tell the operator to run **Camera, Model, RoboGUI,
Runtime** in separate terminals, then open the RoboGUI link. Mark external
services in their slots. Never invent commands.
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

- For explanation-only questions, answer from the relevant code, recipe or saved evidence.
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
