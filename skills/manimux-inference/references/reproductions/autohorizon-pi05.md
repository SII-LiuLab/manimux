# AutoHorizon on Pi05/YAM Reproduction Record

Public source contracts and integration semantics. Station-specific results,
model selections and measurement reports are retained only in local records.

## 2. Official Algorithm and Source Audit

The official code was read at the pinned commit from:

- `src/openpi/models_pytorch/pi0_pytorch.py`: third-denoising-step attention capture, layer/head
  reduction and `bidir_soft_pointer`;
- `src/openpi/models_pytorch/gemma_pytorch.py`: expert attention transport;
- `src/openpi/models_pytorch/transformers_replace/models/gemma/modeling_gemma.py`: post-softmax
  attention return;
- `src/openpi/policies/policy.py`: `actions` plus `e_steps` wire output;
- `examples/libero/main.py`: synchronous `action_chunk[:e_steps]` execution.

For a prediction horizon `p`, AutoHorizon uses the action-to-action post-softmax attention matrix
`S in R^(p x p)`. The official implementation:

1. reads all action-expert layers and heads at the third Euler denoising step;
2. averages layer, batch and head axes into one `p x p` matrix;
3. row-normalizes the matrix;
4. computes a monotone forward soft pointer and its first reliable plateau;
5. repeats the same operation after reversing both attention axes;
6. returns the full horizon when forward and backward coverage meet, otherwise the forward horizon;
7. executes exactly the returned prefix and synchronously queries again when it is exhausted.

Official defaults are fixed in this integration:

| Parameter | Value | Meaning |
|---|---:|---|
| attention sampling step | `3` | Third denoising step, one-based |
| `hold_thr` | `0.3` | Pointer-increment plateau threshold |
| `max_entropy_q` | `0.9` | Reliable-row entropy quantile |
| `run_len` | `1` | Required consecutive plateau rows |
| pointer | bidirectional | Official active code path |

These are the official defaults. Explicit server-side AutoHorizon options are
validated separately; changing them creates a non-default algorithm configuration.

## 3. JAX Attention Equivalence

The current Pi05/YAM deployment uses the original JAX checkpoint. Converting it to PyTorch would add a
derived checkpoint and a separate Transformers-patched execution path. Instead, this integration
exposes the corresponding tensor directly from the JAX Gemma action expert:

```text
official PyTorch: [layer, batch, head, action_query, prefix+action_key]
JAX port:         [layer, batch, head, action_query, prefix+action_key]
```

Both paths use:

- the action expert, not PaliGemma vision-language attention;
- post-mask, post-softmax attention probabilities;
- all expert layers and all query heads;
- only the final `p` action-key columns;
- the third denoising step;
- a mean over layer, batch and head axes;
- the official soft-pointer logic with the official defaults.

The expected framework difference is numerical only: JAX and PyTorch may produce slightly different
floating-point values. Because AutoHorizon contains a hard plateau threshold, a matrix close to the
threshold may yield a different horizon by one or more steps. Until a converted PyTorch checkpoint is
run on identical observations and noise, framework parity remains unverified and must not be claimed.

## 4. Ownership Boundaries

### XPolicy Pi05 sampler

- `openpi/models/gemma.py` optionally returns post-softmax attention without changing its ordinary
  output path.
- `openpi/models/pi0.py` captures the third-step action-to-action matrix only when
  `return_attention=True`.
- `openpi/models_pytorch/autohorizon_official.py` holds the pinned official soft-pointer logic.
- `openpi/policies/policy.py` calculates `execution_steps` before applying ordinary output transforms.
- `third_party/XPolicyLab/policy/Pi_05/model.py` exposes `get_action_autohorizon` and returns the full decoded
  `50 x 14` YAM joint chunk plus method metadata.

Default, RTC, AAC and PAINT continue calling the existing sampler paths and do not request attention.

### XPolicy WebSocket

The server advertises `autohorizon` only when the loaded model provides the method. One request is:

```yaml
sampling:
  mode: autohorizon
```

The response contains the full action chunk and:

```yaml
autohorizon:
  execution_steps: 1..50
  attention_step: 3
  forward_horizon: 1..50
  backward_horizon: 1..50
  method: bidir_soft_pointer
  framework: jax_attention_port
  upstream_commit: c7504f1756109103f2cfcc2e23f1b1a23841c885
```

### ManiMux Runtime

`manimux/runtime/autohorizon.py` owns only official execution cadence:

- wait until the previous selected prefix is exhausted;
- request one new full chunk from the latest observation;
- reject missing or out-of-range `execution_steps`;
- retain exactly `chunk[:execution_steps]`;
- execute that prefix through the configured Executor and RobotBase;
- query again only after the prefix ends.

There is no asynchronous prefetch, temporal ensemble or seam blend. `blend_policy_steps` must be zero.
Smooth/MPC limits and Safety remain explicit outer real-robot layers and are not part of the paper.

## 8. Reviewer Checklist

- [ ] Official commit remains pinned and upstream changes are reviewed explicitly.
- [ ] Ordinary Pi05 output is unchanged when attention is not requested.
- [ ] Attention comes from the action expert and retains all layers and heads.
- [ ] Only action-key columns are passed to the selector.
- [ ] The selected sampling step is the official third denoising step.
- [ ] `hold_thr=0.3`, `max_entropy_q=0.9`, `run_len=1` and the bidirectional pointer remain unchanged.
- [ ] XPolicy returns a full chunk; ManiMux alone truncates it for execution.
- [ ] Runtime remains synchronous and does not prefetch from a stale observation.
- [ ] `blend_policy_steps=0` and no other inference method is composed implicitly.
- [ ] GPU and hardware claims remain separate from unit-contract claims.
