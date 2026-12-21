# Xiaomi Robotics 1 on YAM

Use `configs/policy/xiaomi-xr1/yam/base.yaml` as the public model template and bind
the actual checkpoint, processor and statistics through a private station. Dataset
projection statistics are operator-owned artifacts, not bundled public defaults.
For a finetuned checkpoint, retain its own paired normalization and model identity.

## Architecture and action contract

The framework owns native state/action conversion and sampling. The ManiMux adapter
provides the declared camera/state representation, request-observation anchoring,
FK/IK and gripper mapping. Preserve the checkpoint's action horizon, denoising steps,
native interval and frame conventions; do not change horizon to match another model.

Select chunk or step IK explicitly. They have different latency and execution
behavior and must not be interchanged inside an algorithm comparison. Both consume
the shared IK failure policy. Runtime and backend clocks remain distinct from
measured hardware feedback.

## Sampling and installation

Use only the specialized sampling modes advertised by the loaded server. Validate
RTC's padding-mask choice, condition units and observation anchor. AutoHorizon
selects an adaptive source prefix; it is not a fixed-window method. Preserve model,
cameras, executor and IK settings when comparing algorithms unless the comparison
explicitly changes them.

Inspect the experiment and private station and run applicable service `--check`
modes before the [shared launch workflow](../../../../guideline.html#launch).
Camera, model, RoboGUI and runtime remain separate services. Robot connection and
motion require explicit permission. Store local task protocols, checkpoint choices,
trial scoring and timing results in ignored local records.
