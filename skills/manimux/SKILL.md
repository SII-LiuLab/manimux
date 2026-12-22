---
name: manimux
description: Master entry-point orchestrator for ManiMux. Use first whenever a user wants to run a demo, deploy a policy or agent on a robot, or build a scaled real-robot experiment study; coordinates manimux-station-setup, manimux-inference, manimux-deploy, manimux-experiments, and manimux-development step by step in a semi-interactive human-in-the-loop workflow.
---

# ManiMux Master Workflow (`manimux` Orchestrator Skill)

This is the **top-level orchestrator skill** for ManiMux. Whenever a user asks to preview RoboGUI, deploy a model/API/agent on a robot, or set up a real-robot study, start here and invoke/read the specialized sub-skills in strict stage order.

## Non-negotiable semi-interactive & safety invariants

1. **Human-in-the-loop at every stage:** Never operate as a silent black box. Inspect existing local files and read-only OS facts first (so you never re-ask already verified settings), **briefly report what you found at each stage**, and **confirm any uncertain physical mappings, model weights, or study choices in plain language** before moving on.
2. **Never touch hardware on your own:** Without explicit user authorization for physical actuation, never connect controllers, start hardware services, enable actuators, or trigger `Prepare`, `Warmup`, `Start`, `Home`, or torque release. Asking for setup, validation, or launch commands never grants permission to start services.
3. **Default delivery is always 4 standalone manual terminal commands:** Do **not** auto-start services or replace manual commands with `manimux up` unless the user explicitly asks for managed `tmux` startup. Keep machine-specific paths out of committed files (put them only in git-ignored `manimux/configs/local/station.yaml`), and never enable automatic model loading (`policy_switching: on_demand`) unless explicitly requested ([model deployment boundary](../../AGENTS.md#model-deployment-and-experiment-switching)).

## Stage-by-stage orchestration (read & apply each sub-skill in order)

### Shortcut — Zero-hardware offline preview
If the user has no physical robot or asks for an `"offline demo"`, skip hardware questions and immediately return:
```bash
uv run manimux-robogui --robot yam --demo --host 127.0.0.1 --port 8086
```
(Or the 2-terminal `manimux-robogui` + `manimux run --config-list manimux/configs/lists/example-synthetic.yaml` synthetic trial loop if they want to rehearse `Prepare → Start → Pause → Finish → Scoring` offline.)

---

### Stage 1 — Robot & Station → read [`manimux-station-setup`](../manimux-station-setup/SKILL.md)
- Check `manimux/configs/local/station.yaml`, assembly YAMLs, and `envs/*/.venv` read-only.
- **If the robot/gripper/sensor has no ManiMux driver yet:** tell the user clearly and route to [`manimux-development`](../manimux-development/SKILL.md) (`references/components.md`).
- **If supported:** report any bindings already present on disk, ask *only* for missing physical facts (CAN interfaces, controller IPs, which camera serial is top/left/right, `--runtime-python` path, `paths.checkpoints` root), write/update git-ignored `station.yaml`, and confirm the resolved binding summary with the user.

### Stage 2 — Model, Engine, or Agent → read [`manimux-inference`](../manimux-inference/SKILL.md) + `references/deployment/<model>.md`
- Match the model, omni-action engine (`Ora` on `SGLang`/`TRT-LLM`), agent (`RPent` / `Fast-RUA` on `vLLM`), or Cloud API (`Dream-1` / `WALL-OSS` / `Poke-Aurora`) runbook under [`../manimux-inference/references/deployment/`](../manimux-inference/references/deployment/).
- **If the model architecture is unsupported:** route to [`manimux-development`](../manimux-development/SKILL.md) (`references/policies.md`).
- Confirm checkpoint/normalization subpaths under `${paths.checkpoints}`, isolated `--policy-python` interpreter (or API key env var name for Cloud APIs — never write secrets to disk), `camera_map` view order, and action space (joint vs. EEF pose).

### Stage 3 — Inference Strategy & Recommended Defaults → read [`manimux-inference`](../manimux-inference/SKILL.md)
- Check compatibility in [`../manimux-inference/references/inference-matrix.md`](../manimux-inference/references/inference-matrix.md) and backend `HELLO.capabilities.sampling_modes`.
- If the user has not chosen a strategy, **propose the matching recommended default below, explain why in one sentence, and confirm with the user**:
  1. **Prefix-conditioned checkpoints (`π0.5-TrainRTC`, `OpenWAM-TrainRTC`, `ABC-DiT`):** `train_time_rtc` + adaptive horizon (`chunktrust` AHS or `autohorizon`) *(primary recommended default)*.
  2. **Standard flow / diffusion checkpoints without prefix training (`π0.5` base, `MolmoAct2`, `XR-1`, `OpenWAM`, `DP`):** `rtc` (when guidance hook is supported) or `async` (`progress` trigger; also default for Cloud APIs & streaming models).
  3. **High-dynamic tasks or unevenly paced teleop / UMI policies:** `rtc_retime` (`Flash UMI / ReClock`) + arm-only `sigmoid` / `command_cosine` handoff + `position_lead` executor.
  4. **First hardware bring-up of an untested checkpoint or new adapter:** `serial`.

### Stage 4 — Mode Branch & Disconnected Preflight Validation
Branch according to which of the two modes the user requested (if genuinely ambiguous, ask in one sentence: *"Do you want a quick Demo free rollout, or a formal Scaled Study with layout/repeat tracking and scoring?"*):

- **Mode 1 · Demo / Free Rollout → read [`manimux-deploy`](../manimux-deploy/SKILL.md):**
  - **Do not** ask about layouts, repeat counts, or scoring rubrics.
  - Select or author one runtime `--config` YAML (records default to `data/trials/`).
- **Mode 2 · Scaled Study → read [`manimux-experiments`](../manimux-experiments/SKILL.md):**
  - Interview the user concisely in plain language for: (a) task prompt & timeout/invalid-trial rule, (b) binary or staged scoring rubric (`evaluation.kind: stages`), (c) initial pose & scene layouts × repeats, (d) compared inference variants, and (e) `recording.root`.
  - Author the task YAML, deliberate variants, and `--config-list` YAML.
- **Run disconnected validation (both modes):** Run `manimux inspect`, `manimux doctor`, and camera/model `--check` probes without opening hardware devices (plus disconnected command-sink verification for any newly written adapter), and report the check status clearly to the user.

### Stage 5 — Deliver All 4 Standalone Manual Launch Commands
Follow [`manimux-experiments` → Manual launch commands](../manimux-experiments/SKILL.md#manual-launch-commands) strictly:
- Always output **four labelled code blocks (`1. Camera`, `2. Model`, `3. RoboGUI`, `4. Runtime`)**, each containing **one single-line standalone command** with verified target-host absolute paths (no prior `cd`, `export`, `source`, or `venv activate`; if slot 2 is a hosted Cloud API or reused external service, explicitly state that in slot 2 and note the API key env var for Terminal 4).
- Close with the operator safety reminder: paste the 4 commands into 4 terminals, open RoboGUI with a physical E-Stop in reach to click **Prepare → Warmup → Start → Finish** manually, and **press `Ctrl-C` in Terminal 4 (`Runtime`) first** when shutting down.
