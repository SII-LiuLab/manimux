# Pi05 through XPolicyLab on YAM

[Back to ManiMux](../../../../README.md#quick-start) · [Deployment guide](https://sii-liulab.github.io/manimux/guideline.html#configuration)

Run Pi05 (put-bottles, joint positions) on a configured dual-arm YAM station with three
cameras. The model is served locally by [XPolicyLab](../../../../third_party/XPolicyLab);
ManiMux connects to it over WebSocket. This example study shows how a comparison is
organized: one shared base, one task, one file per method, and a list that selects them.

```text
example-yam-pi05/
├── _base_.yaml               # station, Pi05 client + model recipe, Serial 30 Hz, RoboGUI
└── put_bottles/
    ├── serial.yaml           # base + task, nothing else
    ├── rtc.yaml              # RTC, 100 Hz control
    ├── async10.yaml          # Async, 10 Hz playback, Smooth executor
    ├── rpent.yaml            # same model driven by the RPent agent
    ├── chunktrust_ahs.yaml   # ChunkTrust adaptive horizon (not in the list)
    └── chunktrust_ahs_rtc.yaml  # ChunkTrust adaptive horizon + RTC (not in the list)
../../lists/example-yam-pi05.yaml   # selects the four entries, trials and recording root
```

The [shared base](_base_.yaml) is a simple **30 Hz serial baseline** that executes all 50
returned actions before requesting the next chunk. It is a starting example, not a claim of
validated task performance. [`put_bottles/rpent.yaml`](put_bottles/rpent.yaml) ships with
`robot.options.execute: false`; enable actuation in a private variant only after the RPent
offline and Finish checks.

First complete the [station setup](../../../../skills/manimux-station-setup/SKILL.md),
including the YAM SDK, camera bindings and your private
`manimux/configs/local/station.yaml`. Its `paths.checkpoints` is the root below which the
[model recipe](../../policy/pi05/yam/put-bottles/joint.yaml) selects the
checkpoint and normalization statistics: it expects
`<paths.checkpoints>/finetuned/pi05-yam-put-bottles-joint/` with openpi's `params/` and
`assets/<repo_id>/`. Point `model_path` and `norm_stats_path` at your own export, and keep the
task prompt identical to the training label (`put_bottles_into_the_bin`).

Initialize the pinned framework with `git submodule update --init -- third_party/XPolicyLab`
and follow the Pi05 README in `third_party/XPolicyLab/policy/Pi_05/`.
Verify the runtime's [video dependencies](../../../../skills/manimux-station-setup/references/environments.md#before-handoff).

The serial example enables execution and motion on connection. Check your station,
initial pose and motion settings before starting. Keep the physical E-stop within
reach. Run each command in its own terminal from the repository root. Stop Runtime first.

**1. Camera**

```bash
envs/yam/.venv/bin/python -m manimux.servers.camera.server --config manimux/configs/experiments/example-yam-pi05/put_bottles/serial.yaml --local manimux/configs/local/station.yaml
```

**2. Model**

```bash
third_party/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python -m manimux.servers.policy --config manimux/configs/experiments/example-yam-pi05/put_bottles/serial.yaml --local manimux/configs/local/station.yaml
```

**3. RoboGUI**

```bash
envs/yam/.venv/bin/python -m manimux.robogui.dashboard --robot yam --host 127.0.0.1 --port 8086
```

**4. Runtime**

```bash
envs/yam/.venv/bin/python -m manimux run --config manimux/configs/experiments/example-yam-pi05/put_bottles/serial.yaml --local manimux/configs/local/station.yaml
```

Open **http://127.0.0.1:8086/**, then use **Prepare Run → Activate Warmup → Start
rollout**. Prepare moves the robot to its selected initial pose; warmup previews predictions
without dispatching them. Finish with **Finish & Home**.

For a scored study, replace all arguments starting at `--config` in
terminals 1, 2 and 4 with `--config-list manimux/configs/lists/example-yam-pi05.yaml`.
The list uses the default private station file. Keep the same RoboGUI command.

For scored trials, save a [Top reference](../../../../skills/manimux-experiments/references/reference-images.md)
for each selected layout before **Prepare Experiment**. **Prepare Run** does not require one.

Managed `manimux up` is optional for a single supported config, never for a list.
