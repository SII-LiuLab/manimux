# GR00T on YAM

GR00T is loaded by the XPolicyLab adapter in its model environment. Use
`manimux/configs/policy/groot/yam/finetune.yaml` as the public recipe template and
bind operator-owned artifacts through a private station. Preserve the checkpoint's
modality layout, normalization, embodiment tag, horizon and native action interval.

## Observation and action contract

The model recipe declares the arm/gripper dimensions and camera/state feature
names expected by the checkpoint. Convert predictions through the shared grouped
action representation and the appropriate ManiMux adapter. Do not reinterpret
relative or end-effector output as absolute joints.

The backend owns sampling and training. ManiMux owns timing, trajectory adaptation,
execution, recording and lifecycle. Select RTC, PAINT or multi-sample requests only
when the loaded backend advertises the corresponding hook; ordinary sampling
success alone does not qualify a specialized algorithm.

## Validation and launch

Use the model framework's installation instructions for its isolated environment.
Resolve the experiment and station with `manimux inspect` and applicable service
`--check` modes before loading weights. Follow the
[shared launch guide](../../../../guideline.html#launch) for camera, model, RoboGUI
and runtime services. Connection and motion require explicit operator permission.

Use disconnected observations and a command sink for software qualification. Keep
actual-checkpoint timings, compilation records, dataset selections and operator
trial observations in private records. Source support and finite fake outputs do
not establish task performance.
