# AAC on Pi05 Reproduction Record

Public source contracts and integration semantics. Station-specific results,
model selections and measurement reports are retained only in local records.

## 1. Upstream Boundary

The Pi05 model is the vendored Physical Intelligence OpenPI implementation under
`third_party/XPolicyLab/policy/Pi_05/openpi/`, captured by XPolicyLab revision
`9fff42bf2681379e2b6673c79893db14f13fec0b`. The official OpenPI entry points retained here are:

| Responsibility | File |
|---|---|
| policy transforms and output unnormalization | `openpi/src/openpi/policies/policy.py` |
| Pi0/Pi05 prefix encoding and flow denoising | `openpi/src/openpi/models/pi0.py` |
| checkpoint/data/action transforms | `openpi/src/openpi/policies/policy_config.py` and training config |

The model input transforms, RGB handling, state normalization, action unnormalization, absolute/delta
repacking, flow velocity prediction, Euler update and `num_steps` are unchanged. AAC adds one explicit
multi-sample hook; it does not replace the official inference algorithm.

## 2. Pi05 Multi-Sample Hook

For one transformed observation and `N > 1`:

```text
official preprocess_observation
  -> official embed_prefix once
  -> official prefix KV cache once
  -> repeat transformed observation batch N times
  -> repeat prefix mask on batch axis
  -> repeat KV cache on its batch axis
  -> draw N independent Gaussian action-noise tensors
  -> unchanged official flow denoise loop
  -> official output transforms/unnormalization for all N samples
```

The expensive image/language prefix is therefore evaluated once. The action suffix and denoising
batch are evaluated with size `N`, matching AAC's shared-backbone multi-sample requirement. The JAX
call treats `num_samples` as a static argument because it changes array shapes; changing `N` causes a
new JIT compilation.

The hook refuses:

- `num_samples <= 0`;
- multi-sample inference with more than one input observation;
- multi-sample inference combined with RTC conditioning;
- PyTorch Pi0/Pi05 checkpoints, which do not yet implement this hook;
- returned candidate tensors whose shape or finiteness does not match the checkpoint contract.

Normal `Policy.infer(...)`, Pi-guided RTC and ACT temporal ensembling do not pass `num_samples`; they
continue through the original single-sample callable.

## 3. XPolicy Contract

`third_party/XPolicyLab/policy/Pi_05/model.py::get_action_aac` accepts only:

```json
{"mode": "aac", "num_samples": 20}
```

It invokes the OpenPI policy once and returns `N` native candidate chunks. Each candidate is decoded
with the same `unpack_robot_state` path used by normal Pi05 inference. Entropy, FK, motion threshold,
candidate selection and truncation stay outside the model in ManiMux.

The WebSocket capability is advertised only because `get_action_aac` exists. This makes an AAC config
fail during capability negotiation rather than silently fall back to ordinary inference.

## 5. YAM Scoring Adaptation

An absolute-joint Pi05 checkpoint differs from official AAC's 7D incremental EE action space.
ManiMux therefore applies the same adaptation documented for GR00T:

```text
N native absolute-joint chunks
  -> YAM FK for left/right arms
  -> measured-to-first and action-to-next EE increments
  -> fixed YAM min-max for entropy/selectors
  -> official entropy elbow + motion floor + candidate selector
  -> execute the selected original joint prefix
```

No IK result replaces model output. Compute statistics from the selected dataset
and choose a motion threshold in that physical representation. Neither another
installation's statistics nor a preset threshold establishes model qualification.

## 6. Isolation Matrix

| Pi05 experiment | Server | Runtime request | Changed by this hook |
|---|---|---|---|
| ManiMux | same matching checkpoint | `mode=default` | no |
| ACT temporal ensemble | same matching checkpoint | repeated `mode=default` | no |
| Pi-guided RTC | same matching checkpoint | `mode=rtc` with condition | no |
| AAC | same matching checkpoint | `mode=aac`, `num_samples=N` | yes, isolated branch |

Switching algorithms requires only the matching infra config. It does not rename or duplicate the
Pi05 server config.
