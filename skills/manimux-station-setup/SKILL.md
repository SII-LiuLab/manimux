---
name: manimux-station-setup
description: Bind a supported robot, cameras, device SDKs and model paths to a local ManiMux installation.
---

# Bind a station

Never start hardware services, connect controllers or cause motion without explicit permission.
Driver construction can touch hardware even with `execute: false`.

1. Discover before asking. Read any private `manimux/configs/local/station.yaml`,
   assembly, driver, [station template](references/station.md) and calibration.
   Identify how each arm is controlled (CAN, dedicated or shared controller IP,
   serial or SDK). Check local interface and USB inventories without opening
   devices, probing hosts or changing networking. Template values are examples.
2. Match arm identities and camera serials against saved bindings, device aliases
   and calibration. Trace each view through its stream to `policy.adapter.camera_map`.
   Show proposed mappings with their evidence together for confirmation before
   saving new bindings. If ambiguous, list the candidates and ask only for the
   missing physical association. Bus order and GUI pane order prove neither side
   nor view. Never invent calibration or kill a process to pass a check. Route
   missing drivers to [development](../manimux-development/SKILL.md).
3. Preserve unrelated bindings in the private station file. Follow the
   [environment checks](references/environments.md#before-handoff) for the
   selected robot, cameras, model and recorder. Leave action semantics,
   control timing and execution flags in the experiment.
4. Inspect the affected experiment with `--local` if one is available. Report
   changed bindings, unresolved inputs and any limits of offline checks.
   For a demo or study, continue to the [manual handoff](../manimux-deploy/SKILL.md#prepare-a-manual-launch).

[Robot SDKs](references/robot-sdks.md) · [CAN and grippers](references/can-arms.md) · [Offline replay](references/replay.md)
