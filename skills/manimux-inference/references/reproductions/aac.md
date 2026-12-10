# Adaptive Action Chunking Reproduction Record

Public source contracts and integration semantics. Station-specific results,
model selections and measurement reports are retained only in local records.

## 1. Upstream Pin

Two upstream repositories define the executable method:

| Role | Repository | Pinned commit | Relevant files |
|---|---|---|---|
| Multi-sample policy | `Adaptive-Action-Chunking/gr00t-multi-sample` | `11e926b0f34cf6acfcb92c0fe6127a1bdc7b856a` | GR00T action head and policy inference |
| Client selection | `Adaptive-Action-Chunking/robocasa` | `fed3e6b5eb348160dd0570f326f726758fee9056` | `robocasa/demos/action_optimization/action_entropy_v2.py`, `action_sampler.py`, `inference_client_action_entropy.py`, `help_function.py` |

The upstream executable setup is GR00T N1.5, one observation, `N=20` stochastic samples, a
16-step 7D action and RoboCasa/LIBERO end-effector control. The action fields are:

```text
action.end_effector_position[3]
action.end_effector_rotation[3]
action.gripper_close[1]
```

The official client sends each 7D action directly to the RoboCasa robot action vector. The official
method therefore scores the same end-effector action representation that the simulator executes.

## 2. Official Multi-Sample Generation

Official AAC does not run the visual backbone 20 independent times. For one observation it:

1. runs the backbone and state encoder once;
2. expands the resulting features from batch `1` to batch `N`;
3. samples independent Gaussian initial action noise for each expanded batch item;
4. runs the unchanged denoising loop in one batched action-head call;
5. decodes all `N` normalized chunks to their environment action fields.

The required invariant is that feature expansion happens **after** the expensive observation backbone
and **before** initial action noise. Expanding images before the backbone would reproduce the output
distribution but not the intended compute path.

## 3. Official Chunk-Length Formula

For candidate `n`, time `t`, normalized position `p`, normalized rotation `r` and decoded binary
gripper `g`, official code computes separate sample entropies:

```text
H_pos(t)  = 0.5 * (3 * log(2*pi*e) + logdet(cov_n(p[n,t]) + eps*I))
H_rot(t)  = 0.5 * (3 * log(2*pi*e) + logdet(cov_n(r[n,t]) + eps*I))
H_grip(t) = -q*log(q) - (1-q)*log(1-q), q = mean_n(g[n,t])
H(t)      = H_pos(t) + H_rot(t) + H_grip(t)
C(k)      = mean(H(0:k))
```

The executable elbow indexing is:

```text
entropy_elbow = max(argmax(diff(C)) + 1, 2)
```

For candidate `0`, official motion uses **decoded, unnormalized** actions:

```text
M(k) = ||sum(delta_position[0:k])||
     + ||compose_left(delta_rotation[0:k])||
     + 0.2 * any(gripper toggles in 0:k)

motion_floor = first k in [2, H] where M(k) > move_th, else H
chunk_size   = max(entropy_elbow, motion_floor)
```

`compose_left` initializes identity and updates `R_total = R_delta * R_total`. The official default is
`move_th=3.0` in its RoboCasa controller-action scale.

## 4. Official Candidate Selection

The default selector is candidate `0`. Two optional selectors are present upstream:

- `mean`: flatten every candidate's complete normalized `H x 7` chunk, compute the population mean,
  and select the candidate with minimum whole-vector L2 distance;
- `backward`: retain the **entire previous candidate batch**, compare each current candidate with the
  unexecuted suffix of the same previous candidate index, calculate per-step L2 distances and apply
  normalized weights `beta**t`, with `beta=0.99`.

The chunk-size computation always uses candidate `0` for motion, independent of the final selector.

## 5. ManiMux Target Contract

The current model contract differs from the official experiment:

```text
GR00T N1.7 YAM checkpoint
  input: 3 RGB + current 14D dual-arm joint state + instruction
  output: N x 16 x 14 absolute joint positions
  order: left 6 joints + gripper, right 6 joints + gripper
  policy dt: 1/30 s
```

AAC is split across two ownership boundaries:

```text
XPolicy
  official GR00T N1.7 observation processing
  -> one backbone forward
  -> N-way feature expansion
  -> unchanged official denoise
  -> N native absolute-joint chunks

ManiMux XPolicy bridge
  native chunks + measured YAM state
  -> YAM FK
  -> incremental dual-arm EE actions
  -> fixed min-max normalization
  -> official AAC selection equations
  -> truncate selected native joint chunk only

ManiMux runtime
  -> ActionChunk -> Timeline -> SmoothExecutor -> Safety -> YAM driver
```

No EE value is sent to IK. FK and EE normalization are scoring-only; the exact selected joint values
remain the commands decoded by the normal XPolicy adapter.

## 6. Joint-to-Incremental-EE Adaptation

For each candidate and each arm, YAM FK produces absolute grasp-site poses `T[t]`. Let `T[-1]` be the
measured pose at inference time. The per-step feature is:

```text
delta_p[t] = p[t] - p[t-1]                         # arm-base frame
delta_R[t] = R[t] @ R[t-1].T                       # official left action convention
delta_r[t] = RotationLog(delta_R[t])                # rotation vector
feature[t] = concat(delta_p[t], delta_r[t], grip[t])
```

This is intentionally not “every future pose relative to the observation pose.” Using one fixed anchor
would make later entries cumulative poses instead of the official per-control-step action sequence.

Each arm is scored independently with the official single-arm formula. The final scalar entropy,
motion and selector distance are the arithmetic mean of the two arm scalars. Dual-arm averaging is an
explicit embodiment adaptation requested for YAM; it is not in the single-arm official client.

## 9. Implementation Walkthrough

### 9.1 XPolicy sampler hook

| File | Change | Invariant |
|---|---|---|
| `third_party/XPolicyLab/policy/GR00T_N17/gr00t_n17/gr00t/model/gr00t_n1d7/gr00t_n1d7.py` | Accept `options.n_samples`, expand post-backbone features and alternate-model masks | Denoising equations and step count unchanged |
| `third_party/XPolicyLab/policy/GR00T_N17/gr00t_n17/gr00t/policy/gr00t_policy.py` | Pass options and repeat state batch only for decoding | One observation only |
| `third_party/XPolicyLab/policy/GR00T_N17/model.py` | Add `get_action_aac`, return `N` native action-step sequences | No entropy or robot FK inside model package |
| `third_party/XPolicyLab/client_server/ws/model_server.py` | Advertise and dispatch `aac` capability | Non-AAC models cannot claim support |
| `third_party/XPolicyLab/tests/unit/test_ws_infer_sampling.py` | Cover capability and dispatch | Wire behavior remains explicit |

Only `mode=aac` and `num_samples=N` cross the WebSocket boundary. Motion threshold, normalization and
selectors are ManiMux concerns and are not sent to the model server.

### 9.2 ManiMux selection and runtime

| File | Responsibility |
|---|---|
| `manimux/policies/xpolicylab/aac.py` | FK, incremental EE features, min-max, entropy, motion, selectors and truncation |
| `manimux/policies/xpolicylab/client.py` | Capability request, stats loading/cache and candidate selection |
| `manimux/policies/xpolicylab/ws_client.py` | Preserve the structured candidate response |
| `manimux/runtime/aac.py` | Official synchronous query cadence and selected-chunk metadata |
| `manimux/runtime/aac.py` and `runtime/__init__.py` | Plain AAC parameters and required stats validation |
| `scripts/datasets/compute_yam_aac_ee_stats.py` | Reproducible embodiment stats and motion calibration |
| `scripts/validation/xpolicylab_yam_forward_probe.py` | Hardware-free AAC request and selected-horizon report |

AAC waits until the selected chunk ends before submitting the next observation, matching the official
synchronous rollout cadence. During model latency, the robot holds; AAC is not RTC.

## 10. Configuration

Select a matching model/adapter and supply dataset-matched EE-increment statistics
through `inference.aac.ee_stats_path`. The sample count, candidate selector, motion
threshold and backward weight are explicit algorithm parameters. Keep the original
full candidate horizon for scoring and decoding before selecting its prefix.
Store the concrete checkpoint, dataset statistics and parameter comparison results
in a private recipe and local experiment record.

## 11. Fidelity Matrix

| Item | Official | Current GR00T/YAM | Status |
|---|---|---|---|
| Candidate count | 20 | 20 | exact |
| Backbone reuse | expand post-backbone features | same placement | exact by code inspection; GPU pending |
| Denoise loop | unchanged GR00T N1.5 loop | unchanged N1.7 loop | equivalent adaptation |
| Native policy action | 7D EE delta | 14D absolute joint | different |
| Scoring action | native EE delta | joint → FK → incremental EE | equivalent geometric adaptation |
| Entropy normalization | checkpoint EE min-max | fixed matched-data EE min-max | equivalent adaptation |
| Gaussian/Bernoulli equations | official source | same equations | exact |
| Elbow indexing | `max(argmax(diff)+1,2)` | same | exact |
| Motion composition | sum translation, left-compose rotation | same | exact |
| Motion threshold | 3.0 RoboCasa units | 0.2 YAM physical units | different, calibrated |
| Default selector | candidate 0 | candidate 0 | exact |
| Mean selector | whole normalized chunk L2 | per-arm whole-chunk L2 then mean | dual-arm adaptation |
| Backward history | full candidate batch | full candidate batch | exact structure; dual-arm distance adaptation |
| Arms | single | dual, scalar mean | different by design |
| Model | GR00T N1.5 | GR00T N1.7 YAM finetune | different |
| Runtime cadence | synchronous | synchronous | exact |
| Final execution | EE simulator action | selected original joint chunk | embodiment adaptation |

## 13. Known Differences and Open Questions

1. GR00T N1.7 is not the official GR00T N1.5 policy and may produce a different candidate distribution.
2. Joint→FK reproduces EE geometry but cannot turn a joint-trained checkpoint into an EE-trained policy.
3. Dual-arm averaging may hide high uncertainty on only one arm; max or weighted fusion would be a new
   method and is deliberately not introduced before baseline testing.
4. `motion_threshold=0.2` is data-calibrated but not task-validated.
5. Synchronous AAC may hold during the larger `N=20` action-head latency.
6. SmoothExecutor/Safety can alter the final issued command after selection; recorder evidence must
   distinguish selected reference from issued command.
7. Real GPU memory, real latency and hardware behavior remain unverified until the gates above run.
