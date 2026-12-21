# Executor presets

`executor.type` selects `direct`, `smooth` or `mpc`. Other fields contain the
existing smoothing, motion-limit and command-limit settings. Shared collection
and deployment control profiles retain their merge rules.

Executor selection is independent of `inference.algorithm`. Changing RTC to AAC
does not also change the filter or arm/gripper limits. Joint angles use radians,
timing uses seconds, and gripper values retain the embodiment's convention.

[`position_lead.yaml`](position_lead.yaml) is a disabled template for velocity
feedforward on radian arm joints. Copy the block under `executor` and retain the
motion limits and command profile. See the [calibration guide](../../../guideline.html#position-lead)
for required units, delay estimation and recorded signals. It also works on
ordinary complete joint chunks without RTC or sigmoid smoothing.
