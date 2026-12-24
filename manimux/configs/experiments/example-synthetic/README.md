# Hardware-free study: synthetic robot and policy

[Back to ManiMux](../../../../README.md#quick-start) · [Deployment guide](https://sii-liulab.github.io/manimux/guideline.html#configuration)

Run the whole operator loop on any machine: RoboGUI, Prepare → Start → Finish, scoring,
counted trials, recordings and replay. The robot is a synthetic stand-in that echoes
commands back as state, and the policy is ManiMux's fake policy, so no station file,
camera, checkpoint, robot SDK or GPU is needed. Use it to learn the workflow before
touching a real station, or to test RoboGUI and recording changes.

```text
example-synthetic/
├── _base_.yaml        # synthetic robot + fake policy, Serial, RoboGUI, two layouts, scoring
└── demo/
    ├── serial.yaml    # base, nothing else
    └── async.yaml     # request the next chunk while the current one executes
../../lists/example-synthetic.yaml   # both methods, two repeats per layout (eight trials total)
../../local/synthetic.yaml           # empty station: no devices, services or model paths
```

With Python 3.11 or 3.12 and uv, run `uv sync --locked --no-dev` in the repo root.
Open two terminals there. Start RoboGUI first, without `--demo`:

```bash
uv run --locked --no-dev manimux-robogui --robot yam --host 127.0.0.1 --port 8086
```

Start Runtime in the second terminal:

```bash
uv run --locked --no-dev manimux run --config-list manimux/configs/lists/example-synthetic.yaml
```

Open **http://127.0.0.1:8086/**. Empty camera panes marked **Waiting** are expected
because this example has no sensors. Under **Trial setup**, choose **Prepare Run**
for practice without scoring. Use **Start rollout** in **Run controls**. Finish
manually or let the 600-step budget run out (about six seconds at 100 Hz).

For a scored trial, choose an entry and layout, then **Prepare Experiment**,
**Start rollout** and **Finish**. RoboGUI asks for the score; the trial counter
advances. Recordings go to `data/experiments/example-synthetic/synthetic_reach/<variant>/`
and appear in the recordings panel for replay.

To try one method without counting trials, pass `--config` instead:

```bash
uv run --locked --no-dev manimux run --config manimux/configs/experiments/example-synthetic/demo/serial.yaml
```

`manimux up` and `doctor` do not accept this list or its fake policy. This study has no model
service, so the two commands above are the whole deployment. The RoboGUI and runtime
ports are the defaults (8086, 5568, 5569); stop any other RoboGUI on this machine first.

The synthetic robot is not a kinematic model of any arm; the arms in RoboGUI move but the
poses carry no physical meaning. For a real station, continue with
[example-yam-pi05](../example-yam-pi05/README.md) or
[example-tianji-pi05](../example-tianji-pi05/README.md).
