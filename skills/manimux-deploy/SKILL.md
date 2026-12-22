---
name: manimux-deploy
description: Set up and validate a ManiMux Demo (Mode 1) — either a hardware-free RoboGUI preview or a single real-robot free rollout (including RPent agent runs) — and hand off the 4 standalone manual launch commands. Also covers optional managed tmux launch when explicitly requested.
---

# ManiMux Demo & Deployment (Mode 1: Demo / Free Rollout)

## Safety & semi-interactive rules

- **Never touch hardware without explicit permission:** Do not connect controllers, start hardware services, enable actuators, or trigger `Prepare`, `Warmup`, `Start`, `Home`, or release. Leave physical controls in RoboGUI to the human operator.
- **Keep the human informed & skip study boilerplate:** For a **Demo**, follow [`AGENTS.md`](../../AGENTS.md#semi-interactive-workflow-human-in-the-loop-at-every-stage) in order — **Stage 1: Robot** ([manimux-station-setup](../manimux-station-setup/SKILL.md)) → **Stage 2: Model** → **Stage 3: Recommended Default Strategy** ([manimux-inference](../manimux-inference/SKILL.md)) — confirming any uncertain bindings or model choices with the user. **Do not** ask for layout counts, repetitions, or scoring rubrics (those belong only to Mode 2: [manimux-experiments](../manimux-experiments/SKILL.md)).
- **Default handoff is 4 manual terminal commands:** Unless the user *explicitly* asks you to launch services via `manimux up`, **do not start services yourself** — run offline checks and output the 4 standalone commands so the human launches each terminal cleanly.

## Path A — Hardware-free RoboGUI Demo (no robot, no GPU)

When the user wants to preview RoboGUI without hardware or model weights, give:

```bash
uv run manimux-robogui --robot yam --demo --host 127.0.0.1 --port 8086
```

(Or for an offline closed-loop synthetic trial with `Prepare → Start → Pause → Finish → Scoring`, give the 2-terminal `manimux-robogui` + `manimux run --config-list manimux/configs/lists/example-synthetic.yaml` commands.) Label any recorded footage **synthetic preview**.

## Path B — Real-Robot Demo / Free Rollout (`--config`)

1. **Resolve Robot → Model → Default Strategy (Stages 1–3):**
   - Reuse or bind git-ignored `manimux/configs/local/station.yaml` ([manimux-station-setup](../manimux-station-setup/SKILL.md)).
   - Select or write one minimal runtime `--config` YAML matching the model's [deployment runbook](../manimux-inference/references/deployment/) and confirmed default inference strategy ([manimux-inference](../manimux-inference/SKILL.md)). Free rollouts record to `data/trials/` without requiring a `--config-list` or rubric.
2. **Run disconnected preflight checks (Stage 4):**
   - Run `manimux inspect --config <recipe> --local <station>` and `manimux doctor --config <recipe> --local <station> --runtime-python <python> --policy-python <python> --json` (omit `--policy-python` for hosted Cloud APIs), plus applicable camera/model `--check` probes. None of these open hardware devices.
   - If the policy/adapter integration is newly written or modified, also complete the [disconnected command-sink run](../manimux-development/SKILL.md#deployment-handoff-requires-a-complete-run-without-hardware-commands) before handoff.
   - Report the validation results clearly to the user.
3. **Output the 4 standalone manual launch commands (Stage 5 — Default):**
   - Return **four labelled single-line commands (`1. Camera`, `2. Model / Engine`, `3. RoboGUI`, `4. Runtime`)** with verified target-host absolute paths following the [manual launch format](../manimux-experiments/SKILL.md#manual-launch-commands) (if using a Cloud API, note in slot 2 that no local model server is needed and remind the user to export the API key in Terminal 4).
   - Remind the user: paste into 4 terminals, open RoboGUI (`http://127.0.0.1:8086`) with a physical E-Stop in reach to click **Prepare → Warmup → Start → Finish** manually, and **press `Ctrl-C` in `Runtime` first** when stopping.

## RPent physical-agent demo on a real station

When the user asks to run an **RPent** agent demo ([RPent contract](../manimux-development/references/rpent.md)):

1. **Isolated planner env:** Prepare `third_party/RPent/.venv` (`uv venv --python 3.11 && uv pip install -e ./third_party/RPent -e .`), keeping the robot env (e.g., `envs/yam/.venv`) separate. For a local `Fast-RUA` planner, also prepare the `vLLM` engine recipe ([`fast-rua-vllm.md`](../manimux-inference/references/deployment/fast-rua-vllm.md)).
2. **Private configs under `manimux/configs/local/`:**
   - Motion profile from `configs/agents/rpent_<robot>_motion.example.yaml` with measured TCP workspace bounds in `base_frame` (warn explicitly if no `path_validator` table extrinsics are configured).
   - Agent recipe (`planner` / `engine.config`, motion profile, task) and runtime experiment inheriting the public RPent variant (e.g., `experiments/example-yam-pi05/put_bottles/rpent.yaml` or `example-yam-dream1/put_bottles/rpent.yaml`) with `Serial` base, chunk caps cleared, and blending off.
3. **Disconnected verification:** Validate with `load_config`, offline `MotionTools` construction, `manimux doctor`, camera/policy `--check`, `scripts.validation.rpent_offline_probe`, and `scripts.validation.rpent_finish_probe` (must confirm zero commands after `Finish`). Then output the standalone manual terminal commands; the operator selects **RPent** in RoboGUI and controls **Prepare → Start → Pause / Finish**.

## Optional managed `tmux` launch (`manimux up` — only when explicitly requested)

Only if the user explicitly asks you to start and supervise services with `manimux up` (for a single qualified XPolicyLab or hosted API `--config`) and authorizes service startup:
- Run `manimux up` in the background (use `--external-policy` / `--external-camera` to probe without adopting pre-existing services; never add `--once`), verify the rendered RoboGUI page, and **stop before `Prepare`** so the operator controls all motion.
- Use `manimux status --json` for read-only health checks. On requested shutdown, send **at most one `SIGINT`** (`Ctrl-C` stops Runtime first); never send a second force-kill `SIGINT` or release torque without operator-confirmed physical arm support in RoboGUI Hardware Recovery.
