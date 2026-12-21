"""Compose reference conversion and joint execution without owning the timeline."""

import time
from dataclasses import dataclass, replace

from manimux.kinematics.failure import failed_ik_command
from manimux.runtime.executors import DirectExecutor, MPCExecutor, SmoothExecutor
from manimux.runtime.ik import StepIKResolver, ik_parameters
from manimux.runtime.pose_limits import PoseSpeedLimiter
from manimux.timing import stage
from manimux.types import ActionHorizon, RobotCommand, RobotState, copy_group_vector


def build_executor(config, control_dt_s, *, command_limits, gripper_indices):
    """Construct the configured joint executor independently of policy scheduling."""
    kind = config["type"]
    if kind == "direct":
        return DirectExecutor(
            config["motion_limits"], control_dt_s, gripper_indices=gripper_indices,
        )
    if kind == "smooth":
        return SmoothExecutor(config["smooth"], control_dt_s, command_limits=command_limits)
    if kind == "mpc":
        if config["motion_limits"] is not None:
            raise ValueError("shared motion_limits currently support direct and smooth, not mpc")
        return MPCExecutor(config["mpc"], control_dt_s)
    raise ValueError(f"unknown executor type: {kind!r}")


@dataclass(slots=True)
class ExecutionResult:
    reference: ActionHorizon
    command: RobotCommand
    ik_status: dict | None = None


class ExecutionPipeline:
    """One active-tick entry point; scheduling, safety and hardware remain outside.

    The same joint executor is reused by runtime lifecycle/hold handling. Pose
    limiting and IK are optional stages, constructed once, never per tick.
    """

    def __init__(self, executor, *, kinematics, ik_options, control_dt_ns):
        self.executor = executor
        options = ik_parameters(**(ik_options or {}))
        self.ik_failure_policy = options["failure_policy"]
        self.resolver = None
        self.pose_limiter = None
        if options["mode"] == "step":
            self.resolver = StepIKResolver(
                kinematics,
                budget_ms=options["budget_ms"] or control_dt_ns / 2e6,
                differential=options["differential"],
                control_dt_s=control_dt_ns / 1e9,
            )
            if options["pose_speed_limit"] is not None:
                self.pose_limiter = PoseSpeedLimiter(kinematics, options["pose_speed_limit"])

    @property
    def horizon_steps(self):
        return 1 if self.resolver is not None else self.executor.horizon_steps

    def warmup(self, measured):
        if self.resolver is not None:
            self.resolver.warmup(measured)

    def reference_from_joints(self, groups):
        """Convert the Timeline handoff anchor into its configured reference space."""
        return self.resolver.poses_from_joints(groups) if self.resolver is not None else groups

    def hold(self, now_ns, state, *, last_command, plan_id):
        """Retain the sent target through a gap, including Smooth's deceleration."""
        held = RobotState(copy_group_vector(last_command), now_ns, state.sequence)
        if isinstance(self.executor, SmoothExecutor):
            with stage("executor_hold"):
                command = self.executor.hold(now_ns, held)
            command.plan_id = plan_id
            return command
        self.executor.reset(held)
        return RobotCommand(copy_group_vector(held.groups), now_ns, plan_id)

    def step(self, now_ns, state, reference, *, last_command):
        ik_status = None
        if self.resolver is not None:
            # Preserve one shared budget for pose limiting and both arm solves.
            with stage("step_ik"):
                started = time.monotonic_ns()
                deadline = started + self.resolver.budget_ns
                limited_groups = {}
                target = reference
                if self.pose_limiter is not None:
                    target, limited_groups = self.pose_limiter.apply(reference, last_command)
                resolved = self.resolver.resolve(
                    target, state.groups, deadline_ns=deadline, previous=last_command
                )
                ik_status = {
                    **self.resolver.last_result,
                    "elapsed_ms": (time.monotonic_ns() - started) / 1e6,
                    "pose_speed_limited": limited_groups,
                }
            if resolved is None:
                return self._failed_step(now_ns, state, reference, last_command, ik_status)
            reference = resolved
        if reference.action_space != "joint_position":
            raise ValueError("joint executor requires a joint_position reference")
        with stage("executor_step"):
            command = self.executor.step(now_ns, state, reference)
        if self.resolver is not None:
            violation = self.resolver.command_violation(command.groups)
            if violation is not None:
                ik_status.update(success=False, reason=violation)
                self.resolver.reset()
                return self._failed_step(now_ns, state, reference, last_command, ik_status)
        return ExecutionResult(reference, command, ik_status)

    def _failed_step(self, now_ns, state, reference, last_command, ik_status):
        # Atomic hold belongs to execution, not to the mathematical IK solver.
        held = {
            name: failed_ik_command(q, policy=self.ik_failure_policy, reason=ik_status["reason"])
            for name, q in last_command.items()
        }
        ik_status["failure_policy"] = self.ik_failure_policy
        with stage("executor_step"):
            self.executor.reset(RobotState(held, now_ns, state.sequence))
            command = RobotCommand(copy_group_vector(held), now_ns, reference.plan_id)
        reference = replace(
            reference,
            groups={g: q[None, :] for g, q in held.items()},
            action_space="joint_position",
            tracking_groups=None,
            hold_groups=(),
        )
        return ExecutionResult(reference, command, ik_status)
