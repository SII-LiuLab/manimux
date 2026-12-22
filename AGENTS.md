# ManiMux agent entry point

Task workflows live in [`skills/`](skills/), orchestrated by the master skill
[**`manimux`**](skills/manimux/SKILL.md) which calls the specialized sub-skills in
stage order. Claude Code (`.claude/skills`) and Codex (`.agents/skills`) discover
them automatically through symlinks; other agents must read
[`skills/manimux/SKILL.md`](skills/manimux/SKILL.md) and the matching sub-skill
`SKILL.md` files before starting.

| Skill | Role in hierarchy |
|---|---|
| [**manimux**](skills/manimux/SKILL.md) | **Master Orchestrator (`总 Skill`):** Entry point for any Demo or Scaled Study; drives the semi-interactive stage loop and invokes the sub-skills below in order |
| [manimux-station-setup](skills/manimux-station-setup/SKILL.md) | **Sub-skill · Stage 1:** Bind local robot, cameras, Python virtualenvs, and checkpoint paths in `station.yaml` |
| [manimux-inference](skills/manimux-inference/SKILL.md) | **Sub-skill · Stages 2–3:** Select model recipe/runbook (`references/deployment/`) and inference strategy (with recommended defaults) |
| [manimux-deploy](skills/manimux-deploy/SKILL.md) | **Sub-skill · Mode 1 (Demo):** Hardware-free `--demo` preview, single free-rollout `--config` setup, RPent agent demo, offline validation & handoff |
| [manimux-experiments](skills/manimux-experiments/SKILL.md) | **Sub-skill · Mode 2 (Scaled Study):** Conversational study design (tasks, rubric, layouts, repeats, `--config-list`), 4-terminal launch commands, evaluation |
| [manimux-development](skills/manimux-development/SKILL.md) | **Sub-skill · Extensions:** Add unsupported robot/sensor drivers, model adapters, inference strategies, or RoboGUI features |
| [manimux-demo-video](skills/manimux-demo-video/SKILL.md) | **Sub-skill · Media:** Product demo videos |
| [manimux-wall-capture](skills/manimux-wall-capture/SKILL.md) | **Sub-skill · Media:** Station footage for the video wall (invoke explicitly) |

## Semi-interactive workflow (human-in-the-loop at every stage)

ManiMux is **semi-interactive by design**: the agent handles file inspection, YAML
authoring, and disconnected preflight checks, while keeping the human informed at
every stage, confirming anything uncertain in plain language, and leaving service
startup and physical robot motion in human hands.

When a user asks to run a **Demo** or build a **Scaled Study**, execute these stages
in order (skipping stages already configured and verified on disk, after briefly
reporting what was reused):

1. **Shortcut — Hardware-free preview:** If the user has no robot or asks for an
   offline preview, immediately give the single command
   `uv run manimux-robogui --robot <preset> --demo --host 127.0.0.1 --port 8086`
   (or the 2-terminal `example-synthetic.yaml` loop) without unnecessary questions.
2. **Stage 1 — Robot & Station ([manimux-station-setup](skills/manimux-station-setup/SKILL.md)):**
   Inspect existing `manimux/configs/local/station.yaml` and `envs/*/.venv` read-only.
   If the hardware is unsupported, route to [manimux-development](skills/manimux-development/SKILL.md).
   Ask *only* for missing physical facts (CAN interface names, controller IPs, which
   camera serial is top/left/right, runtime Python path), write git-ignored
   `station.yaml`, and present a concise binding summary for user confirmation.
3. **Stage 2 — Model, Engine, or Agent ([manimux-inference](skills/manimux-inference/SKILL.md)):**
   Follow the model's runbook under `skills/manimux-inference/references/deployment/`
   (or route unsupported architectures to [manimux-development](skills/manimux-development/SKILL.md)).
   Confirm checkpoint paths (`paths.checkpoints`), isolated `--policy-python` env (or
   API key env var name for Cloud APIs — never write secrets to disk), camera mapping,
   and action contract.
4. **Stage 3 — Inference Strategy & Recommended Defaults ([manimux-inference](skills/manimux-inference/SKILL.md)):**
   Verify compatibility against `HELLO.capabilities.sampling_modes` and
   `references/inference-matrix.md`. When the user does not specify an algorithm,
   propose and confirm the recommended default:
   - **Prefix-conditioned checkpoints (`π0.5-TrainRTC`, `OpenWAM-TrainRTC`, `ABC-DiT`):**
     `train_time_rtc` + adaptive chunking (`chunktrust` AHS or `autohorizon`) *(primary recommended default)*.
   - **Standard flow / diffusion checkpoints without prefix training:** `rtc` (when guidance
     hook is supported) or `async` (`progress` trigger; also used for hosted APIs / streaming models).
   - **High-dynamic tasks or unevenly paced teleop / UMI policies:** `rtc_retime` (`ReClock`) +
     arm-only `sigmoid` / `command_cosine` handoff + `position_lead` executor.
   - **First hardware sanity check of a brand-new checkpoint or adapter:** `serial`.
5. **Stage 4 — Mode Configuration & Disconnected Validation:**
   - **Mode 1 · Demo ([manimux-deploy](skills/manimux-deploy/SKILL.md)):** Do *not* ask
     for layouts, repeat counts, or scoring rubrics. Prepare a single runtime `--config`
     (records default to `data/trials/`).
   - **Mode 2 · Scaled Study ([manimux-experiments](skills/manimux-experiments/SKILL.md)):**
     Interview the user concisely on task prompt, stage/binary scoring rubric, initial
     pose, layouts × repeats, compared variants, and `recording.root`, then write the
     task, variants, and `--config-list` YAML.
   - Run disconnected validation (`manimux inspect`, `manimux doctor`, camera/model
     `--check`, plus disconnected command-sink verification for new integrations) and
     report the results clearly to the user.
6. **Stage 5 — Output All 4 Standalone Manual Launch Commands:**
   By default, **do not auto-start services or replace manual commands with `manimux up`**.
   Always output **four labelled, single-line terminal commands (`1. Camera`, `2. Model`,
   `3. RoboGUI`, `4. Runtime`)** with verified target-host absolute paths (or explicitly
   note a hosted Cloud API / reused external service in its slot so all 4 slots are
   present). Remind the user to start the 4 terminals themselves, operate
   **Prepare → Warmup → Start → Finish** in RoboGUI with an E-Stop in reach, and
   **stop `Runtime` first (`Ctrl-C`)** when shutting down.

## Model deployment and experiment switching

- A request to list experiments, switch configurations, or "launch once and switch"
  authorizes selection among compatible experiments using an already deployed model.
  It does not authorize automatic model deployment or replacement.
- Do not enable `policy_switching: on_demand`, add model loading/unloading/restarts
  to Prepare or GUI selection, or introduce an equivalent wrapper unless the user
  explicitly requests automatic model deployment/switching itself. A configuration
  flag, available implementation, or example runbook is not evidence of that request.
  Without it, keep manual deployment; do not ask to expand the scope by default.
- For different checkpoints or model initialization settings, give explicit model
  and runtime commands with matching `--experiment-id`. The operator switches them
  in their terminals. Keep compatible task/method changes in the GUI and reuse
  unchanged services.
- Before changing service lifecycle, identify the user instruction authorizing that
  change and verify the resulting operator workflow. Do not weaken compatibility
  checks or regression expectations merely to enable an unrequested workflow.

## Rules that apply to every task

- Do not start or restart a robot, connect its controller or cause motion without the
  user's explicit permission. The operator performs Prepare, Warmup, Start and Finish
  in RoboGUI.
- Before giving launch commands, follow the model's runbook under
  `skills/manimux-inference/references/deployment/` and give every service it lists
  (model, camera, RoboGUI, runtime). Validate with `manimux inspect` and the applicable
  service `--check` modes first. For manual launches, give [one standalone command per
  terminal](skills/manimux-experiments/SKILL.md#manual-launch-commands) with verified
  target-host absolute paths, not a shared shell setup block.
- Keep machine-specific absolute paths out of committed files; use the repository's
  placeholders and `--local` station files.
