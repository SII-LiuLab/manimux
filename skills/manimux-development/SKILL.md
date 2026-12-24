---
name: manimux-development
description: Implement or review ManiMux drivers, policy adapters, agent bridges, scheduling, execution or RoboGUI.
---

# Extend ManiMux

Never start hardware services, connect a robot or cause motion without explicit permission.
Use fake devices and disconnected command sinks. Check existing configuration support
before introducing code. Read the relevant [engineering guidance](references/agent-guide.md)
and follow local instructions in the component you edit.

## Choose the owning layer

| Change | Reference |
| --- | --- |
| Arm, gripper, camera, SDK or kinematics | [Components](references/components.md) |
| Model client, sampler or action adapter | [Shared contract](references/policies.md#mandatory-shared-contract-for-every-model-and-backend) |
| Agent integration | [Harnesses](references/agent-guide.md#harness-frameworks) · [RPent](references/rpent.md) |
| Scheduling, IK, executor or RoboGUI | [Runtime](references/runtime-config.md) · [Execution](references/execution.md) |
| Timing or hardware diagnostics | [Timing](references/control-timing.md) · [Sent commands](references/sent-command-recording.md) · [Tianji](references/tianji-control.md) |

Trace the YAML through its loader to the implementation. Keep SDK quirks in the
component and model implementations upstream. Share adapters, command validation
and one device lifecycle across policy and agent execution. Preserve IK failure
handling, warmup parity, pause and finish semantics. Before changing cleanup or
Home, review [hardware exit safety](references/components.md#hardware-exit-safety).
Test faults offline. Failed Home must never trigger automatic torque release.

## Deployment handoff requires a complete run without hardware commands

For a new or changed model or adapter, send representative observations through
the real provider, response validation, adapter, configured scheduler, timeline
and executor into a disconnected sink. Verify zero hardware connections and sends
through setup, execution and cleanup. Exercise consecutive requests, retain
redacted accepted and rejected responses, and fix shape, range and timeout errors.
Report unavailable checks and distinguish software evidence from physical validation.

## Keep experiments and development debugging separate

Preserve rollout evidence including rejected responses and timings. Keep temporary
fixtures and checks outside production code. Follow the [contribution checks](../../.github/CONTRIBUTING.md).
Commit or push only when requested.

## Leave context in independent work directories

Keep a Git-excluded `WORKSPACE.md` in each new scratch checkout or worktree.
Record purpose, branch, base, target, scope, validation, next step and cleanup
conditions. Update it when resuming or handing off. Exclude credentials.
