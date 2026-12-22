---
name: manimux-development
description: Implement or review new ManiMux robot/sensor drivers, model adapters, agent bridges, inference strategies, execution and RoboGUI features when configuration alone cannot supply the requested behavior.
---

# ManiMux Development (Extending Hardware, Models & Runtime)

## Safety & semi-interactive rules

- **Never touch hardware without explicit permission:** Do not connect controllers, start hardware services, enable actuators, or trigger `Prepare`, `Warmup`, `Start`, `Home`, or release to test code changes. Use fake devices and disconnected command sinks offline, keep the human informed of your edit scope and test evidence, and leave physical motion to the operator in RoboGUI.
- Read the [repository guide](references/agent-guide.md) before editing. If existing drivers and adapters already support the user's request, do not write new code — route to [manimux-station-setup](../manimux-station-setup/SKILL.md), [manimux-inference](../manimux-inference/SKILL.md), [manimux-deploy](../manimux-deploy/SKILL.md), or [manimux-experiments](../manimux-experiments/SKILL.md).

## Leave context in independent work directories

When creating a separate scratch directory, checkout, or Git worktree, immediately write a local git-excluded `WORKSPACE.md` at its root recording why it was created, branch/base commit/merge target, owned entry points, completed offline vs. hardware checks, next step, and cleanup condition (never store credentials). Read and update `WORKSPACE.md` when resuming or finishing work.

## Choose the owning layer

Trace the YAML → loader → protocol → implementation before editing, and read the specific reference:

| Extension target | Owning layer & reference |
|---|---|
| New robot arm, gripper, camera, SDK, or kinematics | `manimux/embodiments/` — [Components](references/components.md) |
| New model client, framework bridge, or `PolicyAdapter` | `manimux/policies/` & `manimux/policy_adapter/` — [Policies](references/policies.md) |
| Robot-use agent / Harness bridge (`RPent`, `Fast-RUA`, etc.) | `manimux/agents/<framework>/` — [Agent boundaries](references/agent-guide.md#harness-frameworks) & [RPent](references/rpent.md) |
| Scheduling, `ActionTimeline`, executors, IK, or RoboGUI | `manimux/runtime/` & `manimux/robogui/` — [Runtime](references/runtime-config.md) & [Execution](references/execution.md) |
| Sampler hooks or model-strategy compatibility | `third_party/<framework>/` + capability handshake — [Inference](../manimux-inference/SKILL.md) |
| Timing jitter, CAN sent-command traces, or Tianji control | [Control timing](references/control-timing.md) · [Sent commands](references/sent-command-recording.md) · [Tianji](references/tianji-control.md) |

## Core implementation contracts

- **Shared representation & capability checks:** Every model/API/framework must follow the [shared model contract](references/policies.md#mandatory-shared-contract-for-every-model-and-backend), converting outputs into canonical grouped joint/pose actions (never add a backend-specific `native` bypass without explicit user approval). Keep upstream model weights/networks in pinned `third_party/<project>/` submodules. Resolve known embodiment geometry and station calibration from code/files rather than asking users to re-measure.
- **Embodiment & agent isolation:** Device SDK quirks stay inside their component ([component layout](references/components.md#new-embodiment-layout)), never in robot-name `if` branches in runtime callers. Agent motion and VLA skill calls must share the single runtime lifecycle and safety bounds.
- **Unified IK failure handling & Warmup parity:** All chunk/step and inline/process IK paths must honor `execution.ik.failure_policy` (`hold_last_valid` holds arm *and* gripper together; `reject` aborts before dispatch — [IK contract](references/runtime-config.md#chunk-ik-and-execution-time-ik)). Warmup must run the exact resolved rollout pipeline with only hardware dispatch suppressed ([Warmup contract](../manimux-inference/SKILL.md#warmup-must-use-the-selected-configuration)).

## Keep experiments and development debugging separate

Experiment recording (`EpisodeRecorder` archiving observations, raw/rejected provider responses, plans, commands, timings, and rubrics) is core product functionality — preserve it intact. Put temporary probes, fake responses, and ad-hoc benchmarks in `tests/` or `scripts/validation/`, never behind debug flags inside production modules.

## Physical hardware safety review

Before modifying robot lifecycle, cleanup, Home, or fault handling, review the [hardware exit contract](references/components.md#hardware-exit-safety) across all affected embodiments and strategies:
- Distinguish activation, position hold, gravity compensation, Home interpolation vs. **measured arrival**, and torque release.
- Faults or Home failures must **never** fall through into automatic torque release; retain holding control, block new `Prepare`, and require explicit operator confirmation of physical arm/payload support in RoboGUI before releasing drives. Test lifecycle faults with fake devices first.

### Deployment handoff requires a complete run without hardware commands

Before handing any new or modified model/adapter integration to an operator:
1. Exercise representative observations through encoding → real provider → response validation (persisting raw accepted *and* rejected provider responses with credentials redacted) → configured `PolicyAdapter` → async scheduler/timeline → executor into a **demonstrably disconnected command sink** (zero hardware connection or actuator sends, including Prepare/Home/cleanup).
2. Run multiple consecutive requests, diagnose and fix shape/range/timeout errors without silent clipping, and report software check results separately from physical hardware validation. Then hand off via the four [manual launch commands](../manimux-experiments/SKILL.md#manual-launch-commands), updating `guideline.html` and owning references as needed. Commit/push only when requested.
