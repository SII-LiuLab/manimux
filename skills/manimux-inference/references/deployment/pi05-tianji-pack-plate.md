# Pi05 pack-plate profile on Tianji

The [public example](../../../../manimux/configs/experiments/example-tianji-pi05/README.md)
selects a wrist-camera EE profile through the
[wrist-only recipe template](../../../../manimux/configs/policy/pi05/tianji/pack_plate/wrist-only.yaml).
Bind the operator's matching model export and normalization through a private
station. Concrete checkpoint steps, local training directories and installation
receipts are not part of this public recipe.

## Contract

Preserve the checkpoint's state encoding, action horizon, native interval, wrist
camera order and per-arm TCP frame. The backend restores anchor-relative model
actions to the shared absolute TCP representation; the ManiMux adapter owns FK,
IK and gripper mapping. RTC conditions use the same observation anchors and units.

The assembly owns tool geometry, controller configuration and Home behavior.
The public assembly contains offline geometry only; select a private assembly
with installation-specific Home targets and measured tool loads before connection.
Execution-time choices such as differential IK, dense substeps, blending or waypoint
handoff belong to the experiment and must satisfy the shared runtime contract.
Keep device bindings, calibration and deployment-specific tuning in private files.

For another state representation, see the
[inter-hand-relative profile](pi05-tianji-pack-plate-inter-hand-relative.md).
Use `manimux inspect` and applicable service `--check` modes before the
[shared launch workflow](../../../../guideline.html#launch). Robot connection and
motion require explicit operator authorization. Offline configuration and fake-data
checks do not establish real-model timing or physical task success.
