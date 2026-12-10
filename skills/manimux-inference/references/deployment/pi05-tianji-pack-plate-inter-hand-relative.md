# Pi05 inter-hand-relative state on Tianji

Use the public [inter-hand-relative recipe template](../../../../manimux/configs/policy/pi05/tianji/pack_plate/inter-hand-relative.yaml)
with a private experiment and station. Supply the matching model export, training
profile, normalization and calibration. No training-run selection or held-out
validation result is published by this template.

## State and action contract

For common-frame TCP transforms `T_R` and `T_L`, the state encodes
`inv(T_L) @ T_R` for the right hand and `inv(T_R) @ T_L` for the left hand, with
the checkpoint's rotation representation, hand order and gripper convention.
Resolve `state_base_to_common` from the actual assembly and checkpoint calibration.
It is a model configuration input, independent of the RoboGUI display frame.

The observation's original per-arm TCP poses remain action anchors. State
conversion uses a copy and must not mutate those anchors. Predictions and RTC
conditions are converted against the same request observation. Absolute TCP
targets passed to IK remain in each arm's own base frame.

Use the configured execution-reference IK seed without replacing measured model
input. The shared failure policy covers arm and gripper together. Preserve horizon,
timing, frame, tool geometry and normalization when comparing inference methods.

## Installation workflow

Start with the [Tianji example study](../../../../manimux/configs/experiments/example-tianji-pi05/README.md).
Put device mappings, service endpoints and artifact roots in a private station;
put model selection and execution settings in its private experiment. Inspect the
resolved configuration and applicable service checks before launch. Follow the
[shared launch guide](../../../../guideline.html#launch); obtain explicit permission
before robot connection, Home or execution. Retain local trial evidence separately.
