---
name: manimux-inference
description: Select, configure or verify ManiMux model recipes, action adapters, and real-time inference algorithms (with recommended defaults). Use as Stages 2 and 3 of any demo or study.
---

# ManiMux Inference (Stages 2 & 3: Model & Inference Strategy)

## Safety & semi-interactive rules

- **Never touch hardware without explicit permission:** Do not connect controllers, start hardware services, or cause motion. Keep all verification disconnected until the operator launches the 4 services manually.
- **Confirm choices transparently:** Follow [`AGENTS.md`](../../AGENTS.md#model-deployment-and-experiment-switching) — switching tasks/strategies within one loaded model happens in RoboGUI, whereas changing checkpoints or model init settings uses explicit manual `Model` + `Runtime` commands with matching `--experiment-id` (never enable `policy_switching: on_demand` unless explicitly requested).

## Stage 2 — Select & confirm the model / agent contract

1. **Match the deployment runbook:** Locate the requested model, omni-action engine, agent (`RPent` / `Fast-RUA` / `Ora`), or hosted Cloud API (`Dream-1` / `WALL-OSS` / `Poke-Aurora`) under [`references/deployment/`](references/deployment/). If the model architecture has no ManiMux client/adapter yet, tell the user and route to [manimux-development](../manimux-development/SKILL.md).
2. **Verify artifacts & action contract with the user:**
   - Confirm checkpoint & normalization paths under `${paths.checkpoints}` in `station.yaml` (never substitute another installation's normalization stats), or confirm the API key env var name for hosted APIs (user exports it in their terminal — never write keys to files).
   - Trace the experiment → policy recipe → `PolicyAdapter` → backend to confirm camera view order (`camera_map`), state/action representation (joint vs. EEF pose), action rate, and chunk horizon $H$. All models must follow the [shared integration contract](../manimux-development/references/policies.md#mandatory-shared-contract-for-every-model-and-backend).

## Stage 3 — Recommend & confirm the inference strategy

Check actual backend support in [`references/inference-matrix.md`](references/inference-matrix.md) and the server's authoritative `HELLO.capabilities.sampling_modes` (unsupported modes must fail explicitly rather than silently falling back).

When the user has not chosen an inference strategy (or asks what to use), **propose the matching default below, explain it in one sentence, and confirm with the user**:

1. **Brand-new / unverified checkpoint or adapter first test → `serial`**
   Verify action direction, camera mapping, and kinematics cleanly before enabling asynchronous overlap.
2. **Prefix-conditioned checkpoints (`π0.5-TrainRTC`, `OpenWAM-TrainRTC`, `ABC-DiT`) → `train_time_rtc` + adaptive horizon (`chunktrust` AHS or `autohorizon`)** *(Primary recommended real-robot default)*
   Eliminates handoff seams with negligible latency overhead while adapting open-loop horizon length online for smooth motion and strong dynamic-task performance.
3. **Standard flow / diffusion checkpoints without prefix training (`π0.5` base, `MolmoAct2`, `XR-1`, `OpenWAM`, `DP`) → `rtc` (or `async` with `progress` trigger)**
   Use `rtc` when the backend exposes a verified guidance hook (`HELLO.capabilities.sampling_modes`); otherwise use `async` (`progress` trigger, which is also the default for hosted Cloud APIs and native streaming models such as `Ora`).
4. **High-dynamic tasks or unevenly paced teleop / UMI policies → `rtc_retime` (`Flash UMI / ReClock`) + arm-only `sigmoid` / `command_cosine` handoff + `position_lead`**
   Compresses hesitant low-motion dead time while protecting gripper timing, matching chunk handoffs by geometric pose progress, and compensating servo tracking lag.

## Generating multi-method comparison configs (for Scaled Studies)

When building a multi-strategy comparison from a verified base config, use `scripts/experiments/build_inference_matrix.py` (starts no services or robots) and consult [algorithm settings](../../guideline.html#algorithms) and [scheduling contracts](references/inference.md):

- **`chunk_policy_steps` semantics:** Under `async` `progress`, it sets the source-progress request trigger (including latency-trimmed rows) while retaining the full horizon; under `async` `refill`, it caps the source prefix to $K$. Choose `--async-trigger` explicitly.
- **Compositions & special flags:** Configure `temporal_ensemble.enabled` (`ACT` ensembling) or `BID` (`bid-backward`) via [supported compositions](../../guideline.html#optional-algorithm-composition); `AAC` requires embodiment-matched EE-increment `--aac-stats` and `inline` decoding. `PAINT` requires $0 < d \le K$ and $K + d \le H$. Do not mix compiled and eager runs inside one study variant.

## Warmup must use the selected configuration

Warmup is a dry run of the exact resolved runtime configuration (same scheduler, strategy request, adapter, IK mode, executor, precision, compile/cache flags, and isolated preview timeline) — never a shortcut sampler or fabricated held pose. On an explicitly authorized connected station, commands are discarded at the hardware boundary; without robot authorization, run offline against recorded/synthetic observations and label it **offline verification**.

Once Stages 2 and 3 are confirmed, continue to **Stage 4 & 5**: [manimux-deploy](../manimux-deploy/SKILL.md) for a Demo or [manimux-experiments](../manimux-experiments/SKILL.md) for a Scaled Study, ending with disconnected checks and the four [manual launch commands](../manimux-experiments/SKILL.md#manual-launch-commands).
