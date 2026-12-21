# SAPolicy on YAM

SAPolicy is served by its XPolicyLab adapter in the model's own environment. Keep
the upstream architecture and sampling implementation in that framework; ManiMux
provides observation/action adaptation, scheduling, execution and recording.

## Private checkpoint recipe

Create a private recipe for the operator's checkpoint and normalization artifacts.
Declare explicit `robot_action_dim_info`, `num_envs`, the trained camera mapping,
state/action semantics, action horizon and interval. Bind artifact storage through
the station's `paths` roots. Training-run names, selected epochs, dataset lists,
weight digests and measured deployment results belong to that private recipe and
its local records.

Validate the model's deployed representation before selecting a runtime adapter.
Relative EE actions must be restored against this request's observation and use the
checkpoint's frame and gripper definitions. Do not interpret them as absolute
joints, or normalize them using another checkpoint's statistics.

## Sampling and launch

Use only the sampling modes advertised by the loaded backend. A method name,
training option or historical experiment is not evidence of a sampler hook.
Validate the resolved experiment with `manimux inspect` and each applicable service
`--check` mode. Follow the [shared launch guide](../../../../guideline.html#launch)
for camera, model, RoboGUI and runtime ownership. Robot connection and motion
require explicit permission. Keep actual-weight timing and physical trial results
separate from disconnected contract checks.
