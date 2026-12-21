# Diffusion Policy on YAM

The XPolicyLab DP adapter loads the operator's exported workspace, architecture,
EMA selection and normalization. Keep the checkpoint and digest in a private model
recipe below the station's artifact root. ManiMux runtime does not import the
training implementation.

## Observation and action contract

Use the checkpoint's actual observation count, camera order and frequency. The
history adapter gathers distinct measured frames and aligned state; repeated polls
must not become duplicate historical observations. Model `_t0`/`_t1` camera aliases
are temporal inputs, not separate physical streams in RoboGUI.

DP's output offset is `n_obs_steps - 1`; the usable action horizon follows its
trained observation/action window. Preserve that offset instead of stretching a
short prediction to match another model's horizon. Declare absolute or relative
joint/EE output explicitly, including pose frame, units and gripper convention.
The adapter uses the shared IK failure policy when EE conversion is required.

## Sampling and operation

Ordinary DDPM/DDIM inference, flow-policy RTC and a trained hard-prefix sampler
are different paths. Select only the mode supported by the loaded checkpoint and
live HELLO capabilities. Diffusion-specific guidance is an explicit adaptation;
do not present it as an unchanged flow-model implementation.

Inspect the private experiment and station, then run applicable camera/model
`--check` modes. Follow the [shared launch guide](../../../../guideline.html#launch)
for separate camera, model, RoboGUI and runtime services. Robot connection and
motion require explicit permission. Keep checkpoint steps, concrete task studies,
timings and trial observations in local records.
