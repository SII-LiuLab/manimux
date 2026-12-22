# Inference implementation contract

For supported schedules, parameters, constraints and YAML examples, use the
[public inference guide](../../../guideline.html#algorithms).
The [model sampling matrix](inference-matrix.md) records backend capabilities;
the running server's advertised sampling modes remain authoritative.

## Ownership and entry points

| Responsibility | Implementation |
| --- | --- |
| Algorithm registry and strategy factory | `manimux/runtime/inference.py` |
| Request admission, refill, rate cap and serial completion | `manimux/runtime/scheduling.py` |
| Config normalization and compatibility validation | `manimux/runtime/__init__.py` |
| Canonical action clock, trimming and handoff | `manimux/runtime/timeline.py` |
| ACT query cadence and opt-in fusion | `manimux/runtime/temporal_ensemble.py` |
| BID backward candidate selection | `manimux/runtime/bid.py` |
| Shared candidate decoding and timestamp interpolation | `manimux/runtime/candidates.py` |
| AAC selection and adaptive execution | `manimux/runtime/aac.py` |
| AutoHorizon selected-prefix execution | `manimux/runtime/autohorizon.py` |
| RTC and PAINT request conditions and acceptance | `manimux/runtime/rtc/strategy.py`, `manimux/runtime/paint.py` |

`serial` and `async` share `DefaultChunkStrategy`. Main removed the old `manimux`
selector. Do not reintroduce a second request scheduler inside an algorithm.
Adapters preserve request sampling fields and own conversion to canonical absolute
joint targets; model frameworks own sampling, normalization and native output.

## Optional algorithm composition

The factory wraps a supported base strategy with `EnsembleStrategy`. Candidate
selection and preparation share the final timeline handoff timestamp. The inline
`decode_strategy_action` hook is also used during warmup; ordinary decoding remains
unchanged. Candidate paths require an adapter declaring `supports_candidate_decoding`
and complete, untrimmed absolute-joint rows. See the
[runtime integration contract](../../manimux-development/references/runtime-config.md).

- Fixed BID retains its full selected, unfused prediction only after acceptance.
  Serial scoring shifts it by the executed prefix, matching the supplied reference.
  Async scoring interpolates overlapping future timestamps without extrapolation or
  expired leading rows. K counts future rows; optional AAC length instead caps source rows.
- ACT retains the original exponential weighting. Rejection restores the previous
  time origin, interval, contribution counts and prediction history. Composed paths
  interpolate at exact action times. RTC/PAINT receive the accepted fused plan
  for subsequent conditioning. BID's own reference remains unfused.
- Serial ACT retains its explicit `act_temporal_ensemble` strategy identity. It fuses
  full predictions before cropping K rows and holds the last row for one interval.
  Its reference origin is the actual commit time, including inference gaps.
- Async AAC/AutoHorizon and BID + AAC retain the selected source prefix; latency
  consumes that prefix instead of extending its end. An entirely expired prefix is
  rejected. AAC's async backward selector uses aligned accepted candidate history;
  plain serial AAC uses inline decoding and client selection with accepted history
  supplied by the runtime. Failed decoding, stale plans and other rejections
  cannot advance that history. AAC and AutoHorizon hold their terminal selected row
  for a complete policy interval, including when an adapter supplies dense samples.
- RTC + ACT and PAINT streaming/composition sample conditions on the observation's
  exact time grid. Missing required prefixes fall back to unconditioned sampling;
  replies based on replaced plans are rejected. Existing standalone paths remain intact.
  A PAINT forecast sets the conditioning prefix length. All schedules let the
  timeline discard elapsed rows even when more rows elapsed than forecast.
  A valid suffix can take over. Each accepted conditioned reply contributes its
  latency crop once, excluding intentional handoff skips.

Pause, Home and rollout/reset transitions clear strategy and ensemble history.
Standalone ACT, PAINT and serial AutoHorizon invalidate pre-pause requests and
wait for fresh input on Resume. Warmup maps negative transport sequences back
to preview IDs on both the response and any embedded canonical action chunk.
The decoded sequence must match the response before ensemble preparation.
Prepare alone does not run warmup: the current GUI requires Activate Warmup.
Start drains warmup and waits for acknowledged backend reset before formal requests.
Warmup previews never seed accepted-plan history.

## Validation and provenance

Use synthetic timestamps to check fractional-grid overlap, latency trimming, fixed
versus adaptive prefixes, stale-plan rejection and lifecycle resets. Exercise the
actual wire path with fake servers and validate configurations through `load_config`.
The [reproduction records](reproductions/README.md) separate reference formulas,
local adaptations and real-model/robot evidence. Runtime compatibility and offline
checks alone do not establish hardware performance.

### Train-time RTC

Pi05 continuation can opt into `train_time_rtc.horizon_selection: autohorizon`
or `ahs` (default `fixed`). This composition uses a fixed trained prefix and
single-inflight, inline joint14 H50 Direct execution. The live backend must
advertise the selected method in `model.adaptive_horizons`. The wire mode remains
`train_time_rtc`: AutoHorizon reads the third denoising step's attention on the
conditioned prediction; AHS reads its raw network velocity trace and decoded
absolute joints. No inference-time RTC guidance is added.

With the default `train_time_rtc.horizon_schedule: source_progress`, both selectors
inspect the complete source prediction, including the hard-prefix
rows. K replaces the fixed source-progress request threshold; it does not crop
the action buffer. Progress includes latency-trimmed rows, and the previous
prediction continues during inference. The request boundary is clamped to
`[prefix_steps, H - prefix_steps]` to preserve the prefix overlap. Record
`selected_horizon_steps`, `request_boundary_policy_steps` and
`horizon_boundary_clipped`; these are distinct from actual executed steps.
AHS uses its existing frozen selector and defaults, optionally configured through
`train_time_rtc.ahs_options`. Only accepted responses commit its posterior;
only submitted source rows enter its history. Reset clears both. Ordinary fixed
TT-RTC is unchanged. This is a local composition, not a claim of an official
TT-RTC + adaptive-horizon method or real-robot qualification.

`horizon_schedule: fixed_overlap` supports AHS and AutoHorizon. K counts
executable suffix rows. For prefix d, request after K-d policy intervals and
condition on exactly the last d rows of that execution segment. Buffer an early
response until K; if late, hold the final old target without executing the old tail.
For AHS, crop d rows from both the new actions and velocity trace, then select the next K.
The first prediction and recovery after a missed request boundary are unconditioned
and use offset zero. A missed boundary finishes the current budget before recovery;
it never reuses already executed actions as a fresh prefix.

This mode requires `action_start_mode: first_step_when_ready`, zero blending/skip,
`min_execute_policy_steps: null` and a positive trained prefix with d+1 <= H-d.
AHS additionally requires d smaller than the minimum candidate and candidates no
larger than H-d. Timeline playback retimes the
selected suffix at acceptance; the request's observation timestamp is preserved.
The shared rollout/warmup response gate enforces the K boundary. Only accepted
plans advance the selector posterior; holds do not add history rows. Record
`horizon_schedule`, `discarded_prefix_steps`, `request_boundary_policy_steps`,
`planned_handoff_time_ns`, `late_handoff_ms` and `missed_overlap_trigger`.
This fixed-boundary variant differs from original ChunkTrust's first-ready handoff.
Local `pi05-trainrtc-ahs-prefix4` configurations use d=4 and candidates 10/20/30/40,
with a new variant identity rather than changing the existing prefix6 study.

AutoHorizon retains its model-side full-prediction attention selector. Its source
endpoint N is converted to `K = max(d+1, N-offset)`, where offset is d on a
conditioned response and zero on bootstrap/recovery. This is a scheduler floor,
not another attention selection or a suffix-attention reproduction. Both the
unchanged source decision and effective budget are recorded as
`source_horizon_steps`, `requested_suffix_steps`, `minimum_overlap_budget_steps`
and `horizon_floor_applied`. With d=4, the minimum execution budget is five rows;
even a short selection advances one row before requesting its next four-row overlap.
Local `pi05-trainrtc-autohorizon-prefix4` provides separate variants for five tasks.
The earlier AHS inference timings do not establish this AutoHorizon path's latency.


### Ordinary Pi05 with adaptive fixed overlap

`algorithm: async_ahs` and `algorithm: async_autohorizon` use the same fixed
execution boundary as the TT-RTC compositions above, with ordinary Pi05 weights
and no old-action conditioning. Select `single_inflight`, `request_trigger:
algorithm`, `first_step_when_ready`, Direct execution and zero blending/skip.
`async_horizon.overlap_policy_steps` sets d (default 4). These are local scheduling
compositions, distinct from serial AHS/AutoHorizon and refill-triggered Async.

For an accepted K-row segment, request at K-d and keep executing to K. Buffer an
early response; if late, hold the terminal old target. Discard the new prediction's
first d rows and retime its selected suffix at acceptance. Bootstrap and recovery
after a missed trigger use offset zero. Late results discard the fixed overlap,
not extra wall-clock latency; record the resulting hold duration explicitly.

AHS evaluates the suffix of both decoded actions and raw velocity trace, using
only submitted old source rows as history. Require d < min(candidates) and
max(candidates) <= H-d. AutoHorizon keeps its full-prediction attention decision N
and executes K=max(d+1,N-offset). Record N, K, the floor, overlap, discarded rows,
planned boundary and actual late handoff. `prefix_steps=0` and `conditioned=false`
on every request distinguish this temporal overlap from TT-RTC conditioning.

The supported profile is ordinary Pi05 JAX joint14/H50 with inline decoding. The
current trace-enabled Pi05 server advertises default sampling only, so AHS and
AutoHorizon require separate manual model/runtime launches. Do not add automatic
model replacement or weaken HELLO checks to combine their menus. Offline fake-device
validation covers the shared rollout and warmup paths; real-weight timing and task
outcomes remain separate evidence.

`inference.train_time_rtc.repair_prefix` defaults to `false`. For the Pi05
train-time RTC backend, `true` restores the binary conditioned prefix after
sampling and physical action output transforms, before grouping/latency trimming:
`actions[:prefix_steps] = action_condition[:prefix_steps]`. The target is the
request-aligned remainder of the previous chunk, not its original first rows.
The unconditioned first request and suffix are unchanged. Runtime forwards this
flag per request and records it in submission events. Startup checks that the
backend advertises `model_metadata.continuation.repair_prefix: true` in HELLO or
uses a verified XPolicyLab TrainRTC adapter from `736e88c` or `19927d7`. An explicit
negative capability takes precedence over the revision. Restart the runtime
and model after installing this code.
Use new variant IDs when comparing repaired and unrepaired runs.

`algorithm: train_time_rtc` uses a prefix-trained sampler instead of inference-time
PiGDM/soft-inpaint guidance. `TrainTimeRtcInferenceStrategy` reuses RTC scheduling
and accepted-plan feedback. The pack-plate preset selects
`train_time_rtc.delay_estimator: fixed` and `fixed_prefix_steps: 5`. Every conditioned
request fixes exactly five action rows, regardless of model/decode latency or
warmup samples; the initial-delay and E2E-window settings do not change this count.
First requests, reset and unavailable committed prefixes still use unconditioned
sampling (`prefix_steps: 0`). Submission and acceptance events record
`prefix_delay_estimator: fixed` and `configured_prefix_steps: 5`, alongside the
actual `prefix_steps` on submissions and measured latency on acceptance. A late
response can have some or all fixed rows trimmed at commit; fixing the mask does
not guarantee latency coverage. The configured count must satisfy `2*prefix <= H`
for the RTC scheduler's feasibility constraint.

For dynamic operation, `train_time_rtc.delay_estimator: decode_max` (the generic default)
uses the ordinary ManiMux process-decode forecast (`decode_forecast_size: 10`,
`decode_forecast_mode: max`, bounded below by `expected_decode_s`). Only decode
latencies enter this maximum. At submission, the prefix forecast is:

`ceil(max(0, current_observation_age + last_model_trip + decode_forecast + handoff_margin - first_action_offset) / action_dt)`.

Here `last_model_trip` runs from the previous accepted request's submission to
worker completion, including preparation, queueing, transport and inference, but
excluding IK. This is a causal estimate: ordinary waypoint handoff knows the
current model latency after receiving its response, whereas trained-prefix
sampling needs its prefix before inference starts. One long model request affects
the next prediction; it is not retained for ten predictions. The first-action
offset (or explicit `adapter.execution_offset_s`) aligns the count to source row
0, as in the old waypoint join-row analysis. Neither the prefix length nor the
predicted switch time is a guarantee that inference will finish on time.

`initial_delay_policy_steps` defaults to 5 until a model-trip sample is available;
it is not a clamp or a permanent lower bound. Reset clears model-trip history.
An aggregate warmup E2E duration cannot seed this split estimator. The explicit
`delay_estimator: end_to_end_max` retains the previous behavior, including E2E
warmup calibration and `train_time_rtc.delay_buffer_size` (default 10); that window
setting has no effect in `decode_max` mode. `chunk_policy_steps` keeps RTC's
minimum-query-window meaning and the existing feasibility check.

Submission and acceptance events record `prefix_delay_estimator`, the observation
age, model/decode forecasts, margin, action offset and `predicted_prefix_steps`.
Acceptance also records `request_to_model_ms` and `measured_prefix_steps` from the
same source-row origin. The existing `measured_delay` / `rtc_delay_ms` remain E2E
diagnostics; they do not feed the `decode_max` prefix predictor.

The UMI trained-prefix history strategy reads the committed execution reference
(including dense IK samples) at each new model target timestamp. It never
interpolates the binary mask or extrapolates missing commands. An incomplete
prefix falls back to unconditioned sampling with a recorded reason. First chunks
and reset also have no prefix. Training support such as `[0, 4, 5]` is metadata,
not a clamp on dynamic inference lengths; submission events record
`prefix_in_training_support` when the checkpoint provides this metadata.

The initial integration requires `blend_policy_steps: 0`, `handoff_skip_steps: 0`
and `action_start_mode: drop_infer_latency`. The timeline trims elapsed rows once;
there is no additional crop by prefix length. Waypoint handoff remains an explicit
execution choice. See the [pack-plate deployment example](deployment/umi-dp-tianji-taccap.md#pack-plate-train-time-rtc).
