# Xiaomi Robotics 1 on Tianji with TacCap

The [public recipe template](../../../../manimux/configs/policy/xiaomi-xr1/tianji/pass_ball/example.yaml)
defines the model-side layout and observation/action profile. Supply checkpoint,
normalization, training identity and processor artifacts through a private recipe
and station. It does not select a particular post-training run.

## Representation

The profile uses two wrist inputs and the declared ego-view mode. Keep the trained
camera behavior, image processing and gripper convention. Model anchor-relative
deltas are restored against the current request's observation to absolute per-arm
base TCP targets. RTC conditions follow the inverse transformation; runtime
feedback taken later must not replace that observation anchor.

The ManiMux adapter owns FK, IK, tool mapping and the shared IK failure policy.
Runtime owns timeline alignment and physical execution. Preserve the full decoded
horizon before the configured runtime crop. The backend's `rtc_mask_padding`
setting is part of its action contract and must be recorded when comparing methods.

## Installation workflow

Create a private experiment using the installed Tianji assembly and station. Inspect
it with `manimux inspect` and run model/camera `--check` modes. The model, camera,
RoboGUI and runtime remain separate services under the
[shared launch guide](../../../../guideline.html#launch). Obtain explicit permission
before robot connection or motion. Keep selected checkpoint steps, local paths,
latency reports and trial observations in local records.
