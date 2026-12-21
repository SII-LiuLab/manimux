# PAINT on Pi05 Reproduction Record

Public source contracts and integration semantics. Station-specific results,
model selections and measurement reports are retained only in local records.

## 2. Paper Algorithm

For an observation `o`, old action chunk `A_old`, execution index `s`, inference delay `d`, horizon
`H` and `N` flow steps, PAINT performs:

1. Sample `x_free` from the normal prior.
2. Run the unmodified policy from `x_free` to obtain `x_naive`.
3. Construct `x_target = concat(A_old[s:s+d], x_naive[d:])`.
4. Starting at the target endpoint, evaluate the same velocity network for `N` backward-Euler steps.
5. Retain the inverted initial-noise prefix and restore `x_free[d:]` as the suffix.
6. Run the unmodified forward sampler once more from the repainted noise.

The total is `3N` velocity evaluations and no VJP or gradient. Repainting changes the **prefix of
initial noise**; it does not replace the suffix with new noise and does not overwrite the final
action chunk after generation.

## 3. Pi05 Time Convention

The paper writes noise at flow time `0` and actions at `1`. The vendored OpenPI Pi05 sampler explicitly
uses the opposite convention:

```text
Pi05 time 1: noise
Pi05 time 0: clean action
```

The equivalent discrete updates are therefore:

```text
forward: x <- x - (1/N) * v(x, o, t),  t: 1 -> 0
inverse: x <- x + (1/N) * v(x, o, t),  t: 0 -> 1
```

This is a coordinate reversal, not a changed algorithm. Both loops execute exactly `N` velocity
calls and use the same `predict_velocity` closure, observation tokens, KV cache and official Pi05
action head.

## 4. Normalization and Action Semantics

The runtime prefix is in YAM robot units:

```text
left 6 joint radians + left gripper
+ right 6 joint radians + right gripper
```

`third_party/XPolicyLab/policy/Pi_05/model.py` pads the `d` prefix rows to the model horizon only so the unchanged
OpenPI input transform can process a full action tensor. `Policy.infer` places that tensor under the
official `actions` transform key. The resulting normalized/padded model tensor becomes
`paint_action_condition`; only the first `d` rows participate in Algorithm 1.

The sampled result then passes through the unchanged official output transform. PAINT does not use
AAC EE statistics, does not change checkpoint norm stats, and does not convert the generated joint
trajectory to EE space.

## 5. Ownership Boundaries

### XPolicy / Pi05 sampler

`third_party/XPolicyLab/policy/Pi_05/openpi/src/openpi/models/pi0.py` owns:

- fresh Gaussian noise;
- the naive forward pass;
- target endpoint construction;
- backward-Euler inversion;
- prefix-only noise repainting;
- the final ordinary forward pass.

`third_party/XPolicyLab/policy/Pi_05/openpi/src/openpi/policies/policy.py` owns the official input/output
transforms and passes the normalized condition into the sampler.

### XPolicy adapter and wire

`third_party/XPolicyLab/policy/Pi_05/model.py` exposes `get_action_paint` and validates `d x native_action_dim`.
The WebSocket server advertises `paint` only when that method exists. The request payload is:

```text
mode: paint
action_prefix: A_old[s:s+d]
delay_steps: d
```

### ManiMux runtime

`manimux/runtime/paint.py` owns only deployment timing:

- wait until the old chunk has reached `s`;
- forecast `d` from completed request latency;
- copy exactly `A_old[s:s+d]`;
- submit asynchronously while the old chunk continues;
- let `ActionTimeline.commit` trim the generated prefix that elapsed during inference;
- use the remaining suffix even if more rows elapsed than forecast, subject to
  the normal freshness, reference and horizon checks.

PAINT submits at the configured execution step even when the old chunk cannot
cover the forecast delay. The condition contains the available old suffix plus
repetitions of its terminal target (including gripper); the shared runtime holds
the last command after execution coverage ends. Timestamp-aligned combinations
use the owning timeline plan's terminal target and never revive a superseded plan.
If no future row remains, the timeline rejects the chunk. A late reply with
usable rows requires no fallback sampler or smaller execution window.

Only a forecast consuming the entire *new* chunk (`d >= H`) is a fatal timing
failure: there would be no future action after latency trimming. Model deadlines,
camera faults and hardware faults retain their existing handling. Accepted-plan
metadata records forecast and elapsed terminal-hold policy steps (an estimate
from policy timing, not independently measured mechanical stillness).

PAINT configs require `blend_policy_steps: 0`. Otherwise Timeline would rewrite the old chunk at commit,
while the next PAINT request still conditions on its pre-blend values. Smooth/MPC execution limits and
Safety remain explicit outer hardware layers; their effect must be reported separately from PAINT's
chunk-space prefix consistency.

RobotBase, SensorBase, Smooth/MPC Executor, Safety, Recorder and RoboGUI remain unchanged.

## 6. Delay Forecast Adaptation

The paper defines `d = floor(delta / action_dt)` from inference wall time. A live request cannot know
its own final `delta` before it finishes. ManiMux therefore supplies the method's required `d` using
the maximum of a bounded history, initialized from config. This forecast is infrastructure around
Algorithm 1, not a modification of its inverse-flow computation.

The initial configuration must satisfy `d <= s <= H - d`. During rollout the
forecast sizes the prefix, with terminal padding when needed. The timeline
starts at the first non-past row. An accepted conditioned request contributes
one `time_trimmed_steps` sample, excluding intentional handoff skips. If the
plan fails after preparation, record the full wait through the handoff check
once. Before preparation only worker timing is available.

## 9. Non-Regression Contract

- Requests without `paint_action_prefix` use the existing single-sample callable.
- RTC uses its existing action condition, weights and VJP branch.
- AAC uses its existing multi-sample branch.
- ACT temporal ensembling remains runtime-only.
- PAINT and RTC/AAC are mutually exclusive in one request.
- The base checkpoint, norm stats, camera contract, joint order, gripper semantics, horizon and action
  period are not changed.
