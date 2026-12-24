---
name: manimux-station-setup
description: Bind a supported robot, cameras, device SDKs and model paths to a local ManiMux installation.
---

# Bind a station

Never start hardware services, connect controllers or cause motion without explicit permission.
Driver construction can touch hardware even with `execute: false`.

1. Prepare the [core environment](references/environments.md#before-handoff).
   Check the selected station (`--local`, then the recipe's `local`, then
   `manimux/configs/local/station.yaml`). Look for other private stations,
   deployments, teleoperation configs and model metadata in the project's local folders
   and operator-provided paths. Check ignored files too. Keep candidates separate.
   Consult the matching assembly, driver and [station template](references/station.md)
   only after identifying a target. If nothing identifies it, ask before
   installing a robot SDK or selecting any demo recipe.
   Identify how each arm is controlled (CAN, dedicated or shared controller IP,
   serial or SDK). Check local interface and USB inventories without opening
   devices, probing hosts or changing networking. Template values are examples.
2. Match arms to controller records and aliases. [Identify camera views](references/station.md#identify-camera-views)
   yourself, then trace each view through its stream to `policy.adapter.camera_map`.
   Distinguish saved records from live observations. In parallel, [locate the model](../manimux-inference/SKILL.md#locate-local-weights)
   even if an old path is missing. Follow the [first conversation](../../AGENTS.md#first-conversation)
   for unresolved choices. Route missing drivers to [development](../manimux-development/SKILL.md).
3. Do the file work yourself. Reuse confirmed bindings. For a known robot with
   new bindings, draft the supported fields under the ignored `.local/` directory
   before asking. Never activate guesses or copy example values as facts.
   After the operator confirms the assignments, write the private station file
   (default `station.yaml`), preserving unrelated entries and relative path
   meanings. Never overwrite an unrelated station. Follow the
   [environment checks](references/environments.md#before-handoff) for the
   selected robot, cameras, model and recorder. Leave action semantics,
   control timing and execution flags in the experiment.
4. Inspect the affected experiment with `--local` against the draft when
   possible, then verify the saved station if bindings or paths changed. Report
   changed bindings, unresolved inputs and any limits of offline checks.
   For a demo or study, continue to the [manual handoff](../manimux-deploy/SKILL.md#prepare-a-manual-launch).

[Robot SDKs](references/robot-sdks.md) · [CAN and grippers](references/can-arms.md) · [Offline replay](references/replay.md)
