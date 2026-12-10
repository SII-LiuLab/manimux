# OpenWAM through XPolicyLab

The policy and trainer live in `third_party/XPolicyLab/policy/OpenWAM`; ManiMux
owns observations, action adaptation, scheduling, execution, recording and RoboGUI.
The framework's existing loader and preprocessor run in the model environment.
Use `configs/policy/openwam/yam/finetune.yaml` as a template and bind the operator's
export, training configuration and normalization through a private station.

## Representation

The YAM profile consumes RGB and per-arm TCP poses in their own base frames.
Gripper opening is normalized. The model converts its native representation to
the declared shared absolute pose contract; ManiMux owns the configured IK path.
Do not borrow a simulator's calibration or another checkpoint's normalization.
Preserve the native action horizon, interval and observation history.

The shared `execution.ik.failure_policy` covers arm and gripper together in inline,
process and step conversion. `hold_last_valid` preserves the full valid command
at a failed point and retries later targets; `reject` rejects the plan. Malformed
successful solver output remains an error.

## Inference and compilation

Ordinary, RTC, PAINT, AutoHorizon and trained continuation have separate backend
contracts. The loaded service's sampling modes decide availability. Compilation,
precision, DiT caching and attention capture are separate settings; check support
in the selected implementation. Do not silently enable cache reuse for a sampler
that forbids it. Prefix repair is an explicit non-default continuation option,
not part of inference-time guidance.

Inspect the resolved private experiment and use camera/model `--check` modes before
the [shared launch workflow](../../../../guideline.html#launch). Keep model and
robot environments separate. Obtain explicit permission before robot connection or
motion, and retain actual-weight timing and trial evidence in ignored local files.
