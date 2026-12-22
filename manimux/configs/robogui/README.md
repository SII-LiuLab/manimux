# RoboGUI display overrides

## Select panels

Set defaults under `policy.visualization` or `agent.visualization` in a recipe.
Override individual fields with `visualization` at the experiment root.

```yaml
visualization:
  trajectory: true
  action_chunks: true
  model_output: true
  harness: false
```

Later declarations win per field, in order from policy to agent to
`robogui.visualization` to experiment root. Without declarations, policies show
trajectories and chunks. RPent and Fast-RUA also show Harness and Model Output.
Harness shows the current step when chunks are absent or disabled.
Free runs hide the layout. Camera, robot state and operator controls stay available.

## Publish model data

Add JSON-compatible rows to `ActionChunk.metadata["panel_messages"]` for accepted
plans. For output without a plan, send a runtime event with `run_dir`, `episode_id`
and `panel_messages` in its metadata. Increase `sequence` from 1 across the episode.
Reuse a `step_id` for consecutive updates to the same step.

```python
chunk.metadata["panel_messages"] = [
    {"sequence": 1, "kind": "model", "turn": 1, "content": "Locate the cube."},
    {"sequence": 2, "kind": "step", "step_id": "1", "record": {
        "turn": 1, "code": "find('cube')",
        "calls": [{"tool": "find", "result": "Found one cube."}],
    }},
]
```

Model rows accept `tool_calls`. Step records accept `output` and `images`
with `caption` and base64 `jpeg`. Keep large artifacts in the agent directory.
See [Fast-RUA](../../agents/fast_rua/visualization.py) and
[RPent](../../agents/rpent/visualization.py) for local readers.

## Select a robot view

| Use | How | Where the file lives |
| --- | --- | --- |
| Normal runs and studies | `--robot <preset>`; experiments name the same preset in `robogui.robot` | [`manimux/robogui/robots/<preset>/robogui.yaml`](../../robogui/robots/README.md) |
| A station-specific view of a preset | `--config <file>` | this folder |

Start with the preset: `python -m manimux.robogui.dashboard --list-robots` lists `yam`,
`tianji`, `franka_fr3_robotiq`, `aloha` and `piper`. Write an override only when this
station needs something the preset does not show, for example other camera panels, a
different table or another Home for display. Copy the preset, edit it here and start the
dashboard with `--config`. Loading a display file never connects hardware.

[`example-yam-manual-cameras.yaml`](example-yam-manual-cameras.yaml) is the published
example: a YAM view with `camera_mode: manual`, which shows the three RealSense
streams as fixed panels instead of following the images the policy consumes.

```bash
python -m manimux.robogui.dashboard --config manimux/configs/robogui/example-yam-manual-cameras.yaml \
  --host 127.0.0.1 --port 8086
```

Only `example-*.yaml` and this README are published; other files in this folder stay local.
Model references (`model:`) resolve beside the file, so keep overrides in this folder or
adjust the relative path.
