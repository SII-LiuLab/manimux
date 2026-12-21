# LingBot-VLA2 on YAM

LingBot-VLA2 runs in XPolicyLab's model environment. ManiMux owns observations,
action adaptation, scheduling, execution and recording. Use the public
`configs/policy/lingbot-vla2/yam/{base,finetune}.yaml` templates and supply matching
checkpoint, processor, training configuration, robot configuration and statistics
through a private station and recipe. Relative checkpoints require the
`LingBotVLA2YamAdapter`; absolute joint checkpoints use the matching joint contract.

## Artifact and action contract

Keep the checkpoint's horizon, native frequency, joint order, action meaning and
normalization together. A foundation model with projection statistics from another
dataset is not a matched post-training deployment. Statistics must be supplied by
the operator; no installation's dataset-derived statistics ship in this repository.
`scripts/datasets/prepare_lingbot_vla2_base_assets.py` requires an explicit `--stats`
file and prepares an offline asset bundle without starting a model or robot.

The experiment must use `action_dt_s = 1 / native_hz` and the checkpoint's full
horizon. Resolve all artifacts with `manimux inspect` and the model service's
`--check` mode before loading weights. Use the selected backend's official
installation instructions for its environment and pinned sources.

## Sampling and compilation

The current adapter supports ordinary sampling, AAC, PAINT and AutoHorizon under
their declared model contracts. RTC is not exposed by this adapter. The running
server's HELLO capabilities are authoritative. Attention capture, compilation,
precision and caching are separate settings. Confirm the chosen sampler's compile
support in the loaded implementation and record its effective configuration.

PAINT and AutoHorizon use the existing sampler hooks; model implementation stays in
XPolicyLab. Warmup must exercise the selected specialized mode and acknowledge
reset before formal requests. Keep cold-call and steady-state timings separate in
private experiment records.

For camera, model, RoboGUI and runtime service ownership, follow the
[shared launch guide](../../../../guideline.html#launch). Robot connection and
motion require explicit operator authorization; leave Prepare, Warmup, Start and
Finish with the operator. Software checks do not establish physical task success.
