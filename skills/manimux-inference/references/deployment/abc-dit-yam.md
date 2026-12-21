# ABC-DiT on YAM

ABC-DiT runs through its XPolicyLab adapter. The public
`manimux/configs/policy/abc_dit/yam/put-bottles/pretrained-200k.yaml` selects the
upstream pretrained profile; installation-specific model paths, calibration and
trial settings belong to a private station and experiment.

## Action and sampling contract

Preserve the official model's state/action layout, camera order, normalization,
horizon and native interval. Use the loaded adapter's declared representation
before selecting a ManiMux action adapter. Physical frame compensation, when
required by an installation, must be explicit and validated in that coordinate
boundary rather than hidden in the inference algorithm.

ABC's trained action-prefix sampler and inference-time Pi-guided RTC are distinct
algorithms. Select the matching runtime request and check the live HELLO modes.
A trained prefix is not PAINT's three-pass initial-noise repainting algorithm.
The current adapter exposes its trained-prefix path as `train_time_rtc`; do not
infer support from a historical experiment label.

## Installation workflow

Use `manimux inspect` and the camera/model `--check` modes before launch. Follow the
[shared launch guide](../../../../guideline.html#launch) for separate camera, model,
RoboGUI and runtime services. Robot connection, Home and motion require explicit
operator permission. Keep mounting measurements, concrete trial configurations,
latency records and operator observations in ignored local records.
