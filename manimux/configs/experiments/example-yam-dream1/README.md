# Dream-1 hosted inference on YAM

[Back to ManiMux](../../../../README.md#quick-start) · [Deployment guide](https://sii-liulab.github.io/manimux/guideline.html#configuration)

Run Dream-1 beta on a configured dual-arm YAM station with three cameras. No local
model server, checkpoint download or inference GPU is required. This example study has
the same layout as your own studies:

```text
example-yam-dream1/
├── _base_.yaml               # station, hosted Dream-1 client, Serial 30 Hz, RoboGUI
└── put_bottles/
    ├── serial.yaml           # direct Dream-1: base + task
    └── rpent.yaml            # same model driven by the RPent agent
../../lists/example-yam-dream1.yaml   # selects both entries, trials and recording root
```

The [shared base](_base_.yaml) is a simple **30 Hz serial baseline**, executing all 48
returned actions before requesting the next chunk. It does not use Smooth, blending or
latency cropping; API latency therefore produces a pause between chunks. This is a
starting example, not a claim of validated task performance.

First complete the [station setup](../../../../skills/manimux-station-setup/SKILL.md),
including the YAM SDK, camera bindings and your private
`manimux/configs/local/station.yaml`. Install the hosted client and MP4 support into the YAM
runtime from the repository root. Omit `video` if the SDK already supplies working OpenCV.

```bash
uv pip install --python envs/yam/.venv/bin/python -e '.[dream,realsense,video]'
envs/yam/.venv/bin/python -m manimux inspect --summary --config manimux/configs/experiments/example-yam-dream1/put_bottles/serial.yaml --local manimux/configs/local/station.yaml
```

The serial example enables execution and motion on connection. Check your station,
initial pose and motion settings before starting. Keep the physical E-stop within
reach. Run each command in its own terminal from the repository root. Stop Runtime first. The
Runtime command prompts for the API key in Bash without putting its value in history.

**1. Camera**

```bash
envs/yam/.venv/bin/python -m manimux.servers.camera.server --config manimux/configs/experiments/example-yam-dream1/put_bottles/serial.yaml --local manimux/configs/local/station.yaml
```

**2. Model** — Dream-1 is hosted. No local model terminal is needed.

**3. RoboGUI**

```bash
envs/yam/.venv/bin/python -m manimux.robogui.dashboard --robot yam --host 127.0.0.1 --port 8086
```

**4. Runtime**

```bash
(read -rsp "Dream API key: " DREAM_API_KEY && echo && export DREAM_API_KEY && envs/yam/.venv/bin/python -m manimux run --config manimux/configs/experiments/example-yam-dream1/put_bottles/serial.yaml --local manimux/configs/local/station.yaml --output-dir data/dream1-example)
```

Open **http://127.0.0.1:8086/**, edit the task prompt, then use **Prepare Run →
Activate Warmup → Start rollout**. Prepare moves the robot to its selected initial
pose; warmup previews predictions without dispatching them. Finish with **Finish &
Home**. Images, robot state and task text are sent to Dream Labs for inference;
provider capacity and network latency affect availability. Keep API keys in the
environment, never in YAML or commits.

[`put_bottles/rpent.yaml`](put_bottles/rpent.yaml) runs the same model with the RPent agent
([recipe](../../agents/rpent_dream1_yam.yaml)); it ships with `robot.options.execute: false`.
Enable actuation in a private variant only after the RPent offline and Finish checks. For
counted, scored trials, use these commands instead.

For scored trials, save a [Top reference](../../../../skills/manimux-experiments/references/reference-images.md)
for each selected layout before **Prepare Experiment**. **Prepare Run** does not require one.

**1. Camera**

```bash
envs/yam/.venv/bin/python -m manimux.servers.camera.server --config-list manimux/configs/lists/example-yam-dream1.yaml
```

**2. Model** — Dream-1 is hosted. No local model terminal is needed.

**3. RoboGUI**

```bash
envs/yam/.venv/bin/python -m manimux.robogui.dashboard --robot yam --host 127.0.0.1 --port 8086
```

**4. Runtime**

```bash
(read -rsp "Dream API key: " DREAM_API_KEY && echo && export DREAM_API_KEY && envs/yam/.venv/bin/python -m manimux run --config-list manimux/configs/lists/example-yam-dream1.yaml)
```

`manimux up` manages a single `--config`; a list always runs as these separate services.
