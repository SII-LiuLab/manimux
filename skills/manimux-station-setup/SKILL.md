---
name: manimux-station-setup
description: Bind a supported robot, cameras, device SDKs and model paths to a local ManiMux installation.
---

# Bind a station

Never start hardware services, connect controllers or cause motion without explicit permission.
Driver construction can touch hardware even with `execute: false`.

1. Read `manimux/configs/local/station.yaml` if present, then the relevant assembly,
   [station template](references/station.md) and calibration. Use read-only OS
   listings if needed. Route missing drivers to [development](../manimux-development/SKILL.md).
2. Confirm only unresolved mappings. Bus order cannot establish which arm is left.
   Trace each camera from physical serial through component, stream and sensor to
   `policy.adapter.camera_map`. RoboGUI pane order does not set model input order.
   Never invent calibration values, change networking or kill processes to pass a check.
3. Preserve unrelated bindings in the private station file. Keep robot SDK and
   model environments [separate](references/environments.md). Leave action semantics,
   control timing and execution flags in the experiment.
4. Inspect the affected experiment with `--local` if one is available. Report
   changed bindings, unresolved inputs and any limits of offline checks.
   A station file alone is insufficient to validate an experiment.

[Robot SDKs](references/robot-sdks.md) · [CAN and grippers](references/can-arms.md) · [Offline replay](references/replay.md)
