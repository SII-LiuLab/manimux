# Fast-RUA on dual YAM

## Install

From the ManiMux root, prepare [vLLM](fast-rua-vllm.md), the [YAM environment](../../../../manimux/embodiments/arm/yam/README.md) and [SAM3](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md).

```bash
git submodule update --init third_party/Fast-RUA
uv venv --python 3.11 third_party/Fast-RUA/.venv
uv pip install --python third_party/Fast-RUA/.venv/bin/python -r third_party/Fast-RUA/harness/requirements.txt scipy==1.17.1
```

Copy `configs/agents/fast_rua_yam{,_motion}.example.yaml` under `manimux/configs/local/` as `fast_rua_yam_agent.yaml` and `fast_rua_yam_motion.yaml`. Set the SAM3 interpreter, checkpoint and measured base-frame workspace bounds. Keep `allow_motion: false` for the first trial.

## Prompt and sampling

Each episode combines the submodule's [RoboDojo RGB instructions](../../../../third_party/Fast-RUA/harness/prompts/robodojo/)
with [YAM templates](../../../../manimux/agents/fast_rua/templates/) for hardware, permissions and completion.
Inspect `system/yam.md` in the episode directory. After updating Fast-RUA, run
`pytest tests/unit/test_fast_rua.py` and review the rendered prompt.

The YAM gateway uses the [real-robot launcher](../../../../third_party/Fast-RUA/examples/eval/eval_franka_real.sh)
defaults. For greedy decoding, set `temperature: 0.0` and `top_p: 1.0` in
`fast_rua_yam_agent.yaml` before starting the model terminal.

## Check offline

```bash
cfg=manimux/configs/experiments/example-yam-fast-rua/serial.yaml
local=manimux/configs/local/station.yaml
agent=manimux/configs/local/fast_rua_yam_agent.yaml
envs/yam/.venv/bin/python -m manimux inspect --config "$cfg" --local "$local"
envs/yam/.venv/bin/python -m manimux.servers.camera.server --config "$cfg" --local "$local" --check
.venv/bin/python -m manimux.agents.fast_rua.services --config "$agent" --check
.venv/bin/python -c 'from manimux.robogui.dashboard import load_robot_view, load_robogui_config; load_robot_view(load_robogui_config(None, robot="yam"))'
envs/yam/.venv/bin/python -m manimux.agents.fast_rua.runtime --check --config "$cfg" --local "$local"
```

## Run

Use four terminals from the repository root. Wait for `Fast-RUA ready` before Prepare.

```bash
envs/yam/.venv/bin/python -m manimux.servers.camera.server --config manimux/configs/experiments/example-yam-fast-rua/serial.yaml --local manimux/configs/local/station.yaml
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m manimux.agents.fast_rua.services --config manimux/configs/local/fast_rua_yam_agent.yaml --serve
.venv/bin/python -m manimux.robogui.dashboard --robot yam --host 127.0.0.1 --port 8086
envs/yam/.venv/bin/python -m manimux run --config manimux/configs/experiments/example-yam-fast-rua/serial.yaml --local manimux/configs/local/station.yaml
```

Open http://127.0.0.1:8086. Prepare connects and holds both arms. Start runs the native Harness. Pause cancels the current episode. Resume starts with fresh views. Read the summary, then Finish & Home. Home returns both arms to zero and opens the grippers even when agent motion is disabled.

The model terminal owns vLLM, SAM3 and the capture gateway. Stop it with Ctrl+C after the rollout. Provider records are under `data/fast_rua/gateway/`. Each trial stores its Harness transcript, images and calls under `agents/fast-rua-*/`.

## Inspect a turn

Choose **Prepare Run** for a free rollout without a layout or reference image.
Find **Harness** below the cameras on the left. SAM3 outlines and crops are visible by default.
Click an image to enlarge it. Expand **Results** for tool returns, coordinates and errors.
Center and point coordinates are measurements. Target XYZ is a requested move.
Read each reply in **Model Output** at the bottom. Expand **tool_calls** for the original arguments.
**Action chunks** shows the current step until a plan arrives. One Python cell counts as one step.
Run RoboGUI on the runtime host so it can read the local step files.

## Enable manipulation

Copy `manimux/configs/agents/fast_rua_yam_calibration.example.yaml` to `manimux/configs/local/fast_rua_yam_calibration.yaml`. Enter measured data for both bases, the table and all three rectified RGB views. Use the front view as head and each wrist mount relative to its own grasp_site. Check [reprojection and wrist pairing](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot_adaptation.md) before setting `verified: true`. Recheck offline, enable `allow_motion` in the private agent profile and select a task in RoboGUI.

Only single-arm joint-interpolated goto and separate gripper calls are enabled. TCP checks require 10 mm above the table and 120 mm between grasp points. They do not check whole-arm or object collisions.
