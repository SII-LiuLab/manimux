"""Side-effect-free timeline plan construction and sampling."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from manimux.policy_adapter.pose_output import POSE_SPACE, interpolate_pose
from manimux.types import ActionChunk, GroupTrajectory, GroupVector, copy_group_vector


def first_future_step(observation_time_ns: int, dt_ns: int, now_ns: int) -> int:
    """First source row on or after the handoff time, rounding up on the row grid."""
    age_ns = max(0, now_ns - observation_time_ns)
    return (age_ns + dt_ns - 1) // dt_ns


@dataclass(slots=True)
class _CommandBlend:
    start_ns: int
    end_ns: int
    position: GroupVector
    velocity: GroupVector
    gripper_indices: dict[str, int]


@dataclass(slots=True)
class _ActivePlan:
    plan_id: str
    request_seq: int
    start_time_ns: int
    dt_ns: int
    groups: GroupTrajectory
    hold_from_step: dict[str, int] = field(default_factory=dict)
    unblended_groups: GroupTrajectory | None = None
    observation_time_ns: int | None = None
    observation_capture_time_ns: int | None = None
    hold_last_step: bool = False
    retain_terminal_target: bool = False

    command_blend: _CommandBlend | None = None
    action_space: str = "joint_position"
    source_plan: _ActivePlan | None = None
    executor_groups: GroupTrajectory | None = None

    def cursor(self, now_ns: int) -> int:
        position = (now_ns - self.start_time_ns) // self.dt_ns
        return min(max(0, int(position)), self.horizon_steps)

    @property
    def activation_time_ns(self) -> int:
        return self.start_time_ns if self.command_blend is None else self.command_blend.start_ns

    @property
    def horizon_steps(self) -> int:
        return int(next(iter(self.groups.values())).shape[0])

    @property
    def end_time_ns(self) -> int:
        # Dense sampling must retain the terminal policy interval.
        if self.hold_last_step and self.source_plan is not None:
            return self.source_plan.end_time_ns
        intervals = self.horizon_steps if self.hold_last_step else self.horizon_steps - 1
        return self.start_time_ns + intervals * self.dt_ns


def _sample_plan(
    plan: _ActivePlan, time_ns: int, *, for_executor: bool = False,
) -> GroupVector | None:
    if plan.retain_terminal_target and time_ns >= plan.end_time_ns:
        return {name: values[-1].copy() for name, values in plan.groups.items()}
    blend = plan.command_blend
    if blend is not None and blend.start_ns <= time_ns < blend.end_ns:
        duration = (blend.end_ns - blend.start_ns) / 1e9
        u = (time_ns - blend.start_ns) / (blend.end_ns - blend.start_ns)
        end_index = int(round((blend.end_ns - plan.start_time_ns) / plan.dt_ns))
        result = {}
        for name, rows in plan.groups.items():
            target = rows[end_index]
            end_velocity = (
                (rows[end_index + 1] - target) / (plan.dt_ns / 1e9)
                if end_index + 1 < len(rows) else np.zeros_like(target)
            )
            value = ((2*u**3 - 3*u**2 + 1) * blend.position[name]
                     + (u**3 - 2*u**2 + u) * duration * blend.velocity[name]
                     + (-2*u**3 + 3*u**2) * target
                     + (u**3 - u**2) * duration * end_velocity)
            if name in blend.gripper_indices:
                index = blend.gripper_indices[name]
                # Apertures use a monotone transition, without cubic overshoot.
                weight = u*u*(3 - 2*u)
                value[index] = (1-weight)*blend.position[name][index] + weight*target[index]
            result[name] = value
        return result
    if not plan.activation_time_ns <= time_ns <= plan.end_time_ns:
        return None
    if plan.hold_last_step and time_ns >= plan.end_time_ns:
        return None
    groups = (
        plan.executor_groups if for_executor and plan.executor_groups is not None else plan.groups
    )
    position = (time_ns - plan.start_time_ns) / plan.dt_ns
    lower = min(int(np.floor(position)), plan.horizon_steps - 1)
    upper = min(lower + 1, plan.horizon_steps - 1)
    alpha = min(position - lower, 1.0)
    return {
        name: (interpolate_pose(values[lower], values[upper], alpha)
               if plan.action_space == POSE_SPACE else
               (1.0 - alpha) * values[lower] + alpha * values[upper])
        for name, values in groups.items()
    }


@dataclass(frozen=True, slots=True)
class PlanWindow:
    start_time_ns: int
    trimmed_steps: int
    end: int
    time_trimmed_steps: int
    handoff_skipped_steps: int
    starts_at_commit: bool


def plan_window(
    chunk: ActionChunk, *, now_ns: int, starts_at_commit: bool, has_active: bool,
    max_source_steps: int | None, handoff_skip_steps: int,
) -> PlanWindow | None:
    earliest_ns = now_ns
    # First source row whose timestamp is not earlier than earliest_ns.
    # An exact row boundary keeps that row; a start between rows discards
    # the earlier row instead of retiming an already-expired target.
    source_cursor = first_future_step(chunk.observation_time_ns, chunk.dt_ns, earliest_ns)
    # Rows to remove from this chunk, excluding rows already removed upstream.
    time_trimmed_steps = (
        0 if starts_at_commit else max(0, source_cursor - chunk.source_offset_steps)
    )
    clock_trimmed_steps = time_trimmed_steps
    # Skip source actions without moving the time at which the new plan starts.
    # The first plan has no outgoing chunk to hand off from.
    handoff_skipped_steps = handoff_skip_steps if has_active else 0
    # All adapters finish decoding before the execution-only crop is applied.
    handoff_skipped_steps = max(-time_trimmed_steps, handoff_skipped_steps)
    row_skip_steps = handoff_skipped_steps
    trimmed_steps = time_trimmed_steps + row_skip_steps
    end = chunk.horizon_steps
    if max_source_steps is not None:
        end = min(end, max_source_steps - chunk.source_offset_steps)
    if trimmed_steps >= end:
        return None

    # Time trim determines the handoff instant. The intentional skip changes
    # only which source row occupies that instant, not the handoff clock.
    first_time_step = chunk.source_offset_steps + clock_trimmed_steps
    start_time_ns = (
        earliest_ns
        if starts_at_commit
        else chunk.observation_time_ns + first_time_step * chunk.dt_ns
    )

    return PlanWindow(
        start_time_ns, trimmed_steps, end, time_trimmed_steps,
        handoff_skipped_steps, starts_at_commit,
    )


def build_source_plan(
    chunk: ActionChunk, window: PlanWindow, *, now_ns: int,
    current_command: GroupVector, blend_steps: int, blend_mode: str,
    hold_last_step: bool, retain_terminal_target: bool,
    command_velocity: GroupVector | None, gripper_indices: dict[str, int],
) -> _ActivePlan | str:
    trimmed_steps, end = window.trimmed_steps, window.end
    start_time_ns = window.start_time_ns
    runtime = chunk.runtime_trajectory
    if window.starts_at_commit and hold_last_step and runtime is not None:
        # Dense IK can start with substeps leading to source target zero. Play them
        # from commit and preserve the source grid's offset from the first sample.
        first_target_ns = chunk.observation_time_ns + chunk.source_offset_steps * chunk.dt_ns
        start_time_ns += max(0, first_target_ns - runtime.start_time_ns)
    groups = {name: values[trimmed_steps:end].copy() for name, values in chunk.groups.items()}
    unblended_groups = {name: values.copy() for name, values in groups.items()}
    hold_from_step = {
        name: max(0, step - trimmed_steps)
        for name, step in chunk.hold_from_step.items()
        if step < end
    }
    actual_blend_steps = min(blend_steps, next(iter(groups.values())).shape[0])
    if actual_blend_steps and blend_mode == "linear":
        current = copy_group_vector(current_command)
        for name, values in groups.items():
            for index in range(actual_blend_steps):
                alpha = (index + 1) / actual_blend_steps
                values[index] = (interpolate_pose(current[name], values[index], alpha)
                                 if chunk.action_space == POSE_SPACE else
                                 (1.0 - alpha) * current[name] + alpha * values[index])

    new_plan = _ActivePlan(
        plan_id=chunk.plan_id,
        request_seq=chunk.request_seq,
        start_time_ns=start_time_ns,
        dt_ns=chunk.dt_ns,
        groups=groups,
        hold_from_step=hold_from_step,
        unblended_groups=unblended_groups,
        observation_time_ns=chunk.observation_time_ns,
        hold_last_step=hold_last_step,
        retain_terminal_target=retain_terminal_target,
        action_space=chunk.action_space,
    )

    if blend_mode == "command_cubic" and blend_steps:
        if runtime is not None or chunk.handoff is not None or hold_last_step:
            raise ValueError("command_cubic requires an ordinary continuous joint timeline")
        if actual_blend_steps < 2:
            return "insufficient_blend_horizon"
        velocity = command_velocity or {
            name: np.zeros_like(q) for name, q in current_command.items()
        }
        if set(velocity) != set(current_command) or any(
            velocity[name].shape != current_command[name].shape
            or not np.isfinite(velocity[name]).all() for name in current_command
        ):
            raise ValueError("invalid command velocity")
        new_plan.command_blend = _CommandBlend(
            now_ns, start_time_ns + (actual_blend_steps - 1) * chunk.dt_ns,
            copy_group_vector(current_command), copy_group_vector(velocity),
            gripper_indices,
        )

    return new_plan


def build_runtime_plan(
    chunk: ActionChunk, new_plan: _ActivePlan, window: PlanWindow, *,
    now_ns: int, current_command: GroupVector, blend_steps: int,
) -> _ActivePlan | str:
    runtime = chunk.runtime_trajectory
    if runtime is None:
        return new_plan
    trimmed_steps, end = window.trimmed_steps, window.end
    start_time_ns = new_plan.start_time_ns
    starts_at_commit = window.starts_at_commit
    earliest_ns = now_ns
    row_skip_steps = window.handoff_skipped_steps
    actual_blend_steps = min(blend_steps, new_plan.horizon_steps)
    # Crop on the original grid, before retiming. Latency must not consume a
    # commit-time prefix, and the terminal interval must not play the next target.
    source_end_time_ns = (
        chunk.observation_time_ns + (chunk.source_offset_steps + end - 1) * chunk.dt_ns
    )
    runtime_end_index = min(
        runtime.horizon_steps,
        (source_end_time_ns - runtime.start_time_ns) // runtime.dt_ns + 1,
    )
    if starts_at_commit:
        runtime_time_index = 0
        runtime_start_time_ns = earliest_ns
    else:
        runtime_age_ns = max(0, earliest_ns - runtime.start_time_ns)
        runtime_time_index = int(
            (runtime_age_ns + runtime.dt_ns - 1) // runtime.dt_ns
            if runtime_age_ns
            else 0
        )
        runtime_start_time_ns = (
            runtime.start_time_ns + runtime_time_index * runtime.dt_ns
        )
    runtime_skip_steps = round(row_skip_steps * chunk.dt_ns / runtime.dt_ns)
    runtime_start_index = runtime_time_index + runtime_skip_steps
    if runtime_start_index >= runtime_end_index:
        return "no_future_runtime_horizon"

    runtime_groups = {
        name: values[runtime_start_index:runtime_end_index].copy()
        for name, values in runtime.groups.items()
    }
    unblended_runtime_groups = {
        name: values.copy() for name, values in runtime_groups.items()
    }
    executor_groups = None if runtime.executor_groups is None else {
        name: rows[runtime_start_index:runtime_end_index].copy()
        for name, rows in runtime.executor_groups.items()
    }
    # A capped or serial trajectory may hold an interior row indefinitely.
    if executor_groups is not None and (
        new_plan.hold_last_step or runtime_end_index < runtime.horizon_steps
    ):
        for name in executor_groups:
            executor_groups[name][-1] = runtime_groups[name][-1]
    if actual_blend_steps:
        blend_duration_ns = actual_blend_steps * chunk.dt_ns
        current = copy_group_vector(current_command)
        for name, values in runtime_groups.items():
            for index in range(len(values)):
                row_time_ns = runtime_start_time_ns + index * runtime.dt_ns
                alpha = np.clip(
                    (row_time_ns - start_time_ns + chunk.dt_ns) / blend_duration_ns,
                    0.0,
                    1.0,
                )
                if alpha >= 1.0:
                    break
                values[index] = (1.0 - alpha) * current[name] + alpha * values[index]
                if executor_groups is not None:
                    rows = executor_groups[name]
                    rows[index] = (1.0 - alpha) * current[name] + alpha * rows[index]

    runtime_hold_from_step = {}
    for name, step in chunk.hold_from_step.items():
        # A failed first retained target invalidates its entire dense lead-in.
        if step <= trimmed_steps:
            runtime_hold_from_step[name] = 0
            continue
        invalid_time_ns = (
            start_time_ns + (step - trimmed_steps) * chunk.dt_ns
            if starts_at_commit
            else chunk.observation_time_ns
            + (chunk.source_offset_steps + step - row_skip_steps) * chunk.dt_ns
        )
        relative_ns = invalid_time_ns - runtime_start_time_ns
        first_invalid = max(
            0,
            int((relative_ns + runtime.dt_ns - 1) // runtime.dt_ns),
        )
        if first_invalid < len(next(iter(runtime_groups.values()))):
            runtime_hold_from_step[name] = first_invalid

    runtime_plan = _ActivePlan(
        plan_id=chunk.plan_id,
        request_seq=chunk.request_seq,
        start_time_ns=runtime_start_time_ns,
        dt_ns=runtime.dt_ns,
        groups=runtime_groups,
        hold_from_step=runtime_hold_from_step,
        unblended_groups=unblended_runtime_groups,
        observation_time_ns=chunk.observation_time_ns,
        hold_last_step=new_plan.hold_last_step,
        action_space=chunk.action_space,
        source_plan=new_plan,
        executor_groups=executor_groups,
    )
    return runtime_plan
