---
name: manimux-station-setup
description: Bind a ManiMux deployment to a local robot, cameras, SDK environments and model/service paths. Use as Stage 1 of any physical demo or study on supported hardware; route unsupported drivers to manimux-development.
---

# ManiMux Station Setup (Stage 1: Robot & Station)

## Safety & semi-interactive rules

- **Never touch hardware without explicit permission:** Do not connect controllers, enable actuators, start hardware services, or trigger motion (`Prepare`, `Warmup`, `Start`, `Home`, release). `execute: false` or "dry run" is not proof of physical isolation because SDK constructors/connect can move arms; keep all setup checks non-actuating.
- **Human stays informed at every step:** Inspect local files and read-only OS state first so you never re-ask known facts, then confirm genuinely missing physical mappings in short, plain-language questions and show the resolved summary before advancing to Stage 2 ([manimux-inference](../manimux-inference/SKILL.md)).
- Read the [station walkthrough](references/station.md) and [repository guide](../manimux-development/references/agent-guide.md) before editing. If the user's robot, gripper, or sensor has no driver in ManiMux yet, tell the user and route to [manimux-development](../manimux-development/SKILL.md).

## Step-by-step station binding

1. **Inspect existing local state (read-only):**
   - Check `manimux/configs/local/station.yaml` (if present), robot assembly YAMLs, `envs/*/.venv` interpreters, model directories, non-actuating OS device/CAN/USB listings, and occupied ports.
   - Reuse intrinsic tool geometry from the embodiment definition and existing station calibration; never ask the user to re-measure already known geometry ([policy information ownership](../manimux-development/references/policies.md#resolve-geometry-and-station-facts-before-asking-the-user)).
2. **Confirm only unresolved physical facts with the user:**
   - Ask concisely in plain language for anything that cannot be determined reliably from disk: e.g., which physical camera serial corresponds to `top` / `left_wrist` / `right_wrist` (enumeration order is *never* placement), CAN interface names or arm controller IPs, intended `--runtime-python` / `--policy-python` environments, or the local `paths.checkpoints` root.
   - Never fabricate calibration numbers or copy another machine's serials/IPs to make validation pass. Do not kill existing processes, rename CAN interfaces, or alter host networking silently.
3. **Prepare isolated environments & write `station.yaml`:**
   - Keep hardware SDKs (`envs/<robot>/.venv`) and model servers in **separate virtual environments** ([environments guide](references/environments.md)); root `uv sync` must never overwrite a hardware or model venv.
   - Create or update git-ignored `manimux/configs/local/station.yaml` from the matching template in `manimux/configs/local/`, preserving unrelated bindings. Keep all machine-specific paths, IPs, serials, and secrets out of committed files.
4. **Validate offline & report clearly to the human:**
   - Resolve the configuration via `load_config` / `manimux inspect` without constructing physical robot drivers.
   - Show the user a concise table/summary of the written `station.yaml` path, each resolved arm, camera serial → view mapping, interpreter path, and static check status (explicitly distinguishing static config checks from live hardware connectivity).
   - Once confirmed, proceed directly to **Stage 2 & 3** ([manimux-inference](../manimux-inference/SKILL.md)) for model and inference strategy setup, and finish with the four [manual launch commands](../manimux-experiments/SKILL.md#manual-launch-commands).

## Common station pitfalls to check

- **CAN & grippers:** YAM CAN names (`can_left`, `can_right`, etc.) are actual Linux interfaces not created by ManiMux; left/right arm assignment cannot be guessed from bus order. YAM grippers share arm CAN; TacCap gripper serials are separate from TacCap camera serials.
- **Camera chain:** Physical serial → sensor component → camera server stream → runtime sensor → `policy.adapter.camera_map`. Changing a RoboGUI preview pane does not alter model input order.
- **Shared `--config-list` & `--local`:** In formal studies, pass the same `--config-list`, `--local` station file, and optional `--experiment-id` across Camera, Model, and Runtime; keep `recording.root` in the config list rather than overriding output paths in `station.yaml`.
- **Embodiment aliases:** RoboGUI's Tianji preset flag is `--robot tianji`, whereas the runtime assembly identity is `tianji-taccap`.

## References

[Station schemas](references/station.md) · [Environments](references/environments.md) · [Robot SDKs](references/robot-sdks.md) · [CAN / ARX / PiPER](references/can-arms.md) · [Offline replay](references/replay.md).
