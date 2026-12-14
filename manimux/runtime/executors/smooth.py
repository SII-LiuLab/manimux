from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from manimux.runtime.executors.limits import (
    ScalarLimits,
    bounded_step,
    decelerate_velocity,
    limit_step,
    limit_velocity,
    tracking_step,
)
from manimux.types import (
    ActionHorizon,
    GroupVector,
    RobotCommand,
    RobotState,
    copy_group_vector,
)


@dataclass
class _GripperEvent:
    target: np.ndarray
    plan_id: str
    kind: str = "release"
    phase: str = "approach"
    stable_since_ns: int | None = None
    stable_aperture: float | None = None
    completed_ns: int | None = None
    phase_started_ns: int | None = None
    failed_ns: int | None = None
    failure_reason: str | None = None


class SmoothExecutor:
    def __init__(
        self, config: dict, control_dt_s: float, *, command_limits: dict | None = None,
    ) -> None:
        self._dt_s = control_dt_s
        # Optional resolved snapshot from SafetyGuard.execution_limits().
        self._command_limits = command_limits or {}
        rc = 1.0 / (2.0 * math.pi * config["cutoff_hz"])
        self._alpha = control_dt_s / (rc + control_dt_s)
        self._limits = ScalarLimits(
            max_velocity=config["max_velocity"],
            max_acceleration=config["max_acceleration"],
            position_limit_abs=config["position_limit_abs"],
            mode=config["mode"],
            max_step_dt_s=config["max_step_dt_s"],
        )
        self._gripper = config["gripper"]
        self._release_guard = config["release_guard"]
        self._grasp_guard = config["grasp_guard"]
        self._tracking_kinematics = None
        if config["release_guard"] is not None:
            from manimux.kinematics import build_kinematics

            self._tracking_kinematics = build_kinematics(
                config["release_guard"]["kinematics"],
                **config["release_guard"]["kinematics_options"],
            )
        self.braking_tracking = config["tracking_mode"] == "braking"
        self._previous: GroupVector | None = None
        self._previous_velocity: GroupVector | None = None
        self._gripper_closed: dict[str, bool] = {}
        self._gripper_closed_since_ns: dict[str, int | None] = {}
        self._gripper_open_candidate_ns: dict[str, int | None] = {}
        self._plunge_sync_started_ns: dict[str, int | None] = {}
        self.gripper_diagnostics: dict[str, dict[str, object]] = {}
        self._gripper_events: dict[str, _GripperEvent] = {}
        self._release_armed: dict[str, bool] = {}
        self._grasp_armed: dict[str, bool] = {}
        self._grasp_bypassed: set[str] = set()
        self._release_bypassed: set[str] = set()
        self._rc = rc

    @property
    def uses_close_latch(self) -> bool:
        return self._gripper is not None and self._gripper["mode"] == "close_latch"

    @property
    def uses_continuous_gripper(self) -> bool:
        return self._gripper is not None and self._gripper["mode"] in {
            "continuous",
            "curve",
        }

    @property
    def horizon_steps(self) -> int:
        return 2

    def set_control_period(self, control_dt_s: float) -> None:
        """Retain filter/limit history and events while changing the sample period."""
        if not math.isfinite(control_dt_s) or control_dt_s <= 0:
            raise ValueError("control_dt_s must be finite and positive")
        self._dt_s = control_dt_s
        self._alpha = control_dt_s / (self._rc + control_dt_s)

    def hold(self, now_ns: int, state: RobotState) -> RobotCommand:
        """Reanchor motion during an inference gap, retaining a close latch.

        Arms follow the caller's hold state. A close-latch gripper keeps its
        last command, so contact feedback cannot remove the commanded squeeze.
        Shared bounds require deceleration with consistent command history.
        """
        groups = copy_group_vector(state.groups)
        if self.uses_close_latch and self._previous is not None:
            for name, index in self._gripper["group_indices"].items():
                groups[name][index] = self._previous[name][index]
        velocities = {}
        if self._previous is not None:
            self._bound_commands(groups, velocities)
        self.reset(
            RobotState(groups, now_ns, state.sequence),
            preserve_gripper_latch=True,
        )
        self._previous_velocity.update(velocities)
        return RobotCommand(groups, now_ns, plan_id=None)

    def reset(self, state: RobotState, *, preserve_gripper_latch: bool = False) -> None:
        # Only inference holds preserve the logical state. Explicit reset,
        # Pause and Home start unlatched, independently of measured aperture.
        for name, lower in self._command_limits.get("position_lower", {}).items():
            upper = self._command_limits["position_upper"][name]
            values = state.groups[name]
            if not np.isfinite(values).all() or np.any(values < lower) or np.any(values > upper):
                raise ValueError(f"{name}: measured/reset state is outside command bounds")
        latched = self._gripper_closed if preserve_gripper_latch and self.uses_close_latch else {}
        closed_since = self._gripper_closed_since_ns
        self._command_history = deque(
            [(state.monotonic_ns, copy_group_vector(state.groups))], maxlen=32
        )
        self._previous = copy_group_vector(state.groups)
        self._previous_velocity = {
            name: np.zeros_like(value) for name, value in state.groups.items()
        }
        self._gripper_closed = {}
        self._gripper_closed_since_ns = {}
        self._gripper_open_candidate_ns = {}
        self._plunge_sync_started_ns = {}
        self.gripper_diagnostics = {}
        self._gripper_events = {}
        self._release_armed = {}
        self._grasp_armed = {}
        self._grasp_bypassed = set()
        self._release_bypassed = set()
        if self._gripper is None:
            return
        for name, index in self._gripper["group_indices"].items():
            if name not in state.groups:
                raise ValueError(f"smooth gripper group {name!r} is absent from robot state")
            if index >= len(state.groups[name]):
                raise ValueError(
                    f"smooth gripper index {index} is outside group {name!r} "
                    f"with dimension {len(state.groups[name])}"
                )
            close_threshold = self._gripper.get("close_threshold", 0.35)
            open_threshold = self._gripper.get("open_threshold", 0.85)
            closed = latched.get(name, False) if self.uses_close_latch else False
            if self._gripper["mode"] == "hysteresis":
                closed = bool(state.groups[name][index] <= close_threshold)
            self._gripper_closed[name] = closed
            self._release_armed[name] = bool(
                state.groups[name][index] <= close_threshold
            )
            self._grasp_armed[name] = bool(
                state.groups[name][index] >= open_threshold
            )
            self._gripper_closed_since_ns[name] = state.monotonic_ns if closed else None
            if closed and self.uses_close_latch:
                self._gripper_closed_since_ns[name] = closed_since.get(name, state.monotonic_ns)
            self._gripper_open_candidate_ns[name] = None
            self._plunge_sync_started_ns[name] = None

    def _bound_commands(self, output: GroupVector, velocities: GroupVector) -> None:
        """Apply resolved safety limits after shaping, before advancing history."""
        shared = self._command_limits
        for name, lower in shared.get("position_lower", {}).items():
            count = len(output[name])
            speed = self._limits.velocity_bound(self._dt_s)
            vmax = np.full(count, np.inf if speed is None else speed)
            amax = np.full(count, self._limits.max_acceleration or np.inf)
            if self._gripper is not None and name in self._gripper["group_indices"]:
                index = self._gripper["group_indices"][name]
                vmax[index] = self._gripper["max_velocity"] or np.inf
                amax[index] = self._gripper["max_acceleration"] or np.inf
            vmax = np.minimum(vmax, shared.get("max_velocity", {}).get(name, np.inf))
            amax = np.minimum(amax, shared.get("max_acceleration", {}).get(name, np.inf))
            output[name], velocities[name] = bounded_step(
                output[name], self._previous[name], self._previous_velocity[name],
                dt_s=self._dt_s,
                lower=np.asarray(lower), upper=np.asarray(shared["position_upper"][name]),
                max_velocity=vmax, max_acceleration=amax, group=name,
            )
            diagnostics = self.gripper_diagnostics.get(name, {})
            if "command_aperture" in diagnostics:
                index = self._gripper["group_indices"][name]
                diagnostics["command_aperture"] = float(output[name][index])

    def _shape_grippers(
        self,
        now_ns: int,
        reference: ActionHorizon,
        output: GroupVector,
        velocities: GroupVector,
        state: RobotState,
    ) -> None:
        if self._gripper is None:
            return
        min_closed_ns = int(self._gripper.get("min_closed_s", 0.0) * 1_000_000_000)
        open_confirm_ns = int(self._gripper.get("open_confirm_s", 0.0) * 1_000_000_000)
        plunge_tol = self._gripper.get("plunge_close_sync_tol_rad")
        plunge_max_hold_ns = int(
            self._gripper.get("plunge_close_max_hold_s", 0.54) * 1_000_000_000
        )
        for name, index in self._gripper["group_indices"].items():
            if name in reference.hold_groups:
                output[name][index] = self._previous[name][index]
                velocities[name][index] = 0.0
                if self.uses_close_latch:
                    self._gripper_open_candidate_ns[name] = None
                event = self._gripper_events.get(name)
                if event is None or event.phase != "await_replan":
                    self.gripper_diagnostics[name] = {
                        "release_blocked": True,
                        "reason": "ik_hold",
                    }
                continue
            desired = float(reference.groups[name][0, index])
            event = self._gripper_events.get(name)
            if event is not None:
                if event.phase == "approach":
                    output[name][index] = self._previous[name][index]
                    velocities[name][index] = 0.0
                    continue
                desired = float(event.target[index])
            closed = self._gripper_closed[name]
            plunge_holding = False
            arm_lag_rad = 0.0
            if self.uses_continuous_gripper:
                # Curve mode has already transformed the model aperture before IK.
                # Both stateless modes execute the resolved normalized target here.
                goal = float(np.clip(desired, 0.0, 1.0))
            else:
                close_requested = (
                    desired < self._gripper["close_threshold"]
                    if self.uses_close_latch
                    else desired <= self._gripper["close_threshold"]
                )
                if not closed and close_requested:
                    if self.uses_close_latch and plunge_tol is not None:
                        arm_mask = np.ones(len(output[name]), dtype=bool)
                        arm_mask[index] = False
                        if np.any(arm_mask):
                            arm_lag_rad = float(
                                np.max(
                                    np.abs(
                                        reference.groups[name][0, arm_mask]
                                        - output[name][arm_mask]
                                    )
                                )
                            )
                        if arm_lag_rad > plunge_tol:
                            started_ns = self._plunge_sync_started_ns.get(name)
                            if started_ns is None:
                                started_ns = now_ns
                                self._plunge_sync_started_ns[name] = now_ns
                            if now_ns - started_ns < plunge_max_hold_ns:
                                plunge_holding = True
                    if not plunge_holding:
                        closed = True
                        self._gripper_closed[name] = True
                        self._gripper_closed_since_ns[name] = now_ns
                        self._gripper_open_candidate_ns[name] = None
                        self._plunge_sync_started_ns[name] = None
                elif closed:
                    self._plunge_sync_started_ns[name] = None
                    closed_since = self._gripper_closed_since_ns[name]
                    hold_elapsed = (
                        closed_since is not None and now_ns - closed_since >= min_closed_ns
                    )
                    if hold_elapsed and desired >= self._gripper["open_threshold"]:
                        candidate = self._gripper_open_candidate_ns[name]
                        if candidate is None:
                            self._gripper_open_candidate_ns[name] = now_ns
                        if (candidate is not None and now_ns - candidate >= open_confirm_ns) or (
                            self.uses_close_latch and open_confirm_ns == 0
                        ):
                            closed = False
                            self._gripper_closed[name] = False
                            self._gripper_closed_since_ns[name] = None
                            self._gripper_open_candidate_ns[name] = None
                    else:
                        self._gripper_open_candidate_ns[name] = None
                else:
                    self._plunge_sync_started_ns[name] = None

                if plunge_holding:
                    prev_aperture = float(self._previous[name][index])
                    goal = min(
                        float(self._gripper["open_value"]),
                        max(prev_aperture, float(self._gripper["close_threshold"]) + 0.08),
                    )
                else:
                    goal = (
                        self._gripper["closed_value"]
                        if closed
                        else desired
                        if self.uses_close_latch
                        else self._gripper["open_value"]
                    )
            previous = float(self._previous[name][index])
            previous_velocity = float(self._previous_velocity[name][index])
            velocity = float(
                limit_velocity(
                    np.asarray((goal - previous) / self._dt_s),
                    np.asarray(previous_velocity),
                    self._dt_s,
                    self._gripper["max_velocity"],
                    self._gripper["max_acceleration"],
                    self._gripper["max_closing_velocity"],
                )
            )
            command = previous + velocity * self._dt_s
            output[name][index] = float(
                np.clip(
                    command,
                    # A close setpoint is not a mechanical lower bound. Starting
                    # below it must still respect the velocity/acceleration limits.
                    0.0
                    if self.uses_close_latch or self.uses_continuous_gripper
                    else self._gripper["closed_value"],
                    1.0
                    if self.uses_continuous_gripper
                    else self._gripper["open_value"],
                )
            )
            velocities[name][index] = velocity
            if self.uses_close_latch:
                diag: dict[str, object] = {
                    "mode": "close_latch",
                    "latched_closed": closed,
                    "desired_aperture": desired,
                    "target_aperture": goal,
                    "command_aperture": float(output[name][index]),
                }
                if plunge_tol is not None:
                    diag["plunge_sync_holding"] = plunge_holding
                    diag["arm_lag_rad"] = arm_lag_rad
                self.gripper_diagnostics[name] = diag

    @staticmethod
    def _rotation_error(actual: np.ndarray, target: np.ndarray) -> float:
        cosine = (np.trace(actual[:3, :3].T @ target[:3, :3]) - 1.0) / 2.0
        return float(np.arccos(np.clip(cosine, -1.0, 1.0)))

    def _gripper_reference(
        self,
        now_ns: int,
        state: RobotState,
        reference: ActionHorizon,
    ) -> ActionHorizon:
        """Finish a grasp/release at its captured pose, then await a fresh observation."""
        if self._release_guard is None:
            return reference
        assert self._gripper is not None and self._previous is not None
        if reference.tracking_groups is None:
            raise ValueError("latched release requires an unblended tracking reference")
        groups = {name: rows.copy() for name, rows in reference.groups.items()}
        tracking = copy_group_vector(reference.tracking_groups)
        holds = set(reference.hold_groups)
        kin = self._tracking_kinematics
        for name, index in self._gripper["group_indices"].items():
            measured = state.groups[name]
            close_threshold = self._gripper.get("close_threshold", 0.35)
            open_threshold = self._gripper.get("open_threshold", 0.85)
            closed_value = self._gripper.get("closed_value", 0.0)
            open_value = self._gripper.get("open_value", 1.0)
            if index != kin.num_arm_joints or len(measured) != kin.state_dim:
                raise ValueError(
                    "gripper pose tracking requires packed arm joints followed by gripper"
                )
            event = self._gripper_events.get(name)
            if (
                event is not None
                and event.phase == "await_replan"
                and reference.observation_time_ns is not None
                and reference.observation_time_ns > event.failed_ns
                and name not in holds
            ):
                # A timeout is not a completed event. Resume only from a valid
                # post-timeout observation, without latching this arm again.
                del self._gripper_events[name]
                if event.kind == "grasp":
                    self._grasp_armed[name] = False
                else:
                    self._release_armed[name] = False
                event = None
            if (
                event is not None
                and event.phase == "await_observation"
                and reference.observation_time_ns is not None
                and reference.observation_time_ns > event.completed_ns
            ):
                del self._gripper_events[name]
                self._release_armed[name] = event.kind == "grasp"
                self._grasp_armed[name] = event.kind == "release"
                event = None
            if event is None:
                if self._previous[name][index] <= close_threshold:
                    self._release_armed[name] = True
                if (
                    self._previous[name][index] >= open_threshold
                    and measured[index] >= open_threshold
                ):
                    self._grasp_armed[name] = True
                signal = float(tracking[name][index])
                if (
                    self._release_armed.get(name, False)
                    and name not in holds
                    and name not in self._release_bypassed
                    and signal >= open_threshold
                ):
                    target = tracking[name].copy()
                    target[index] = open_value
                    event = _GripperEvent(target, reference.plan_id, phase_started_ns=int(now_ns))
                    self._gripper_events[name] = event
                    self._release_armed[name] = False
                elif (
                    self._grasp_guard is not None
                    and self._grasp_armed.get(name, False)
                    and name not in self._grasp_bypassed
                    and name not in holds
                    and signal < open_threshold
                ):
                    # Capture closure onset, not the late fully-closed waypoint
                    # that may already belong to the model's lifting trajectory.
                    target = tracking[name].copy()
                    target[index] = closed_value
                    event = _GripperEvent(
                        target, reference.plan_id, kind="grasp", phase_started_ns=int(now_ns)
                    )
                    self._gripper_events[name] = event
                    self._grasp_armed[name] = False
            if event is None:
                self.gripper_diagnostics[name] = {
                    "release_phase": "idle",
                    "release_blocked": False,
                    "grasp_phase": "idle",
                    "grasp_guard_bypassed": name in self._grasp_bypassed,
                    "release_guard_bypassed": name in self._release_bypassed,
                    "desired_aperture": float(reference.groups[name][0, index]),
                }
                continue
            actual_pose = kin.fk(measured[:index], float(measured[index]))
            target_pose = kin.fk(event.target[:index], float(event.target[index]))
            error = float(np.linalg.norm(actual_pose[:3, 3] - target_pose[:3, 3]))
            rotation_error = None
            if event.kind == "grasp":
                guard = self._grasp_guard
                assert guard is not None
                command_pose = kin.fk(
                    self._previous[name][:index], float(self._previous[name][index])
                )
                rotation_error = self._rotation_error(actual_pose, target_pose)
                arrived = (
                    error <= guard["position_tolerance_m"]
                    and rotation_error <= guard["rotation_tolerance_rad"]
                    and np.linalg.norm(command_pose[:3, 3] - target_pose[:3, 3])
                    <= guard["position_tolerance_m"]
                    and self._rotation_error(command_pose, target_pose)
                    <= guard["rotation_tolerance_rad"]
                    and np.max(np.abs(self._previous_velocity[name][:index])) <= 0.1
                )
                if event.phase == "approach" and arrived:
                    event.phase = "closing"
                    event.phase_started_ns = int(now_ns)
                if event.phase == "closing":
                    # A bottle prevents the measured aperture reaching zero.
                    # Wait for the close command and stable measured aperture;
                    # this confirms motion completion, not object detection.
                    ready = (
                        arrived
                        and self._previous[name][index] <= closed_value + 0.02
                        and measured[index] < open_threshold - 0.05
                    )
                    aperture = float(measured[index])
                    if not ready:
                        event.stable_since_ns = None
                        event.stable_aperture = None
                    elif (
                        event.stable_aperture is None
                        or abs(aperture - event.stable_aperture) > guard["aperture_stability"]
                    ):
                        event.stable_since_ns = int(now_ns)
                        event.stable_aperture = aperture
                    elif now_ns - event.stable_since_ns >= guard["settle_s"] * 1e9:
                        event.phase = "await_observation"
                        event.completed_ns = int(now_ns)
                timeout_s = guard["phase_timeout_s"]
            else:
                if (
                    event.phase == "approach"
                    and error <= self._release_guard["position_tolerance_m"]
                ):
                    event.phase = "opening"
                    event.phase_started_ns = int(now_ns)
                if (
                    event.phase == "opening"
                    and self._previous[name][index] >= open_value - 0.02
                    and measured[index] >= open_value - 0.05
                ):
                    event.phase = "await_observation"
                    event.completed_ns = int(now_ns)
                timeout_s = self._release_guard["phase_timeout_s"]
            if (
                event.phase in {"approach", "closing", "opening"}
                and event.phase_started_ns is not None
                and now_ns - event.phase_started_ns >= timeout_s * 1e9
            ):
                event.failure_reason = f"{event.phase}_timeout"
                event.failed_ns = int(now_ns)
                event.phase = "await_replan"
                bypassed = self._grasp_bypassed if event.kind == "grasp" else self._release_bypassed
                bypassed.add(name)
            # Keep a static arm target (zero reference velocity) through the event.
            if event.phase == "await_replan":
                # Brake existing command velocity and freeze aperture while
                # waiting for fresh inference, rather than continuing the old pose.
                groups[name][:] = self._previous[name]
                tracking[name] = self._previous[name].copy()
                holds.add(name)
            else:
                groups[name][:] = event.target
                tracking[name] = event.target.copy()
                holds.discard(name)
            self.gripper_diagnostics[name] = {
                "release_phase": event.phase if event.kind == "release" else "idle",
                "grasp_phase": event.phase if event.kind == "grasp" else "idle",
                "release_blocked": event.kind == "release" and event.phase == "approach",
                "grasp_blocked": event.kind == "grasp" and event.phase == "approach",
                "event_kind": event.kind,
                f"{event.kind}_plan_id": event.plan_id,
                f"{event.kind}_target": event.target.tolist(),
                "tracking_position_error_m": error,
                "tracking_rotation_error_rad": rotation_error,
                "desired_aperture": float(reference.groups[name][0, index]),
                "completed_ns": event.completed_ns,
                "failed_ns": event.failed_ns,
                "failure_reason": event.failure_reason,
                "grasp_guard_bypassed": name in self._grasp_bypassed,
                "release_guard_bypassed": name in self._release_bypassed,
            }
        return ActionHorizon(
            reference.start_time_ns,
            reference.dt_ns,
            reference.plan_id,
            groups,
            hold_groups=tuple(sorted(holds)),
            tracking_groups=tracking,
            observation_time_ns=reference.observation_time_ns,
        )

    def predict_commands(self, *, timeline, origin_ns, dt_ns, steps, group_order, now_ns):
        """Forecast held-plan commands without mutating the live filter.

        Uses recent issued commands before the forecast origin and the same
        nominal control cadence/step implementation afterwards. Feedback-driven
        gripper guards cannot be forecast and are explicitly unsupported.
        """
        if (self._release_guard is not None or self._grasp_guard is not None
                or (self._gripper is not None and not self.uses_continuous_gripper)):
            raise ValueError(
                "command prediction requires a stateless continuous gripper without guards"
            )
        if self._previous is None:
            return np.zeros(steps, dtype=bool), None
        clone = copy.deepcopy(self)
        history = list(self._command_history)
        control_ns = round(self._dt_s * 1e9)
        end_ns = origin_ns + (steps-1)*dt_ns
        tick_ns = max(now_ns, history[-1][0] + control_ns)
        while history[-1][0] < end_ns:
            reference = timeline.reference_horizon(
                now_ns=tick_ns, dt_ns=control_ns, horizon_steps=clone.horizon_steps,
            )
            if reference is None:
                break
            command = clone.step(tick_ns, RobotState(clone._previous, tick_ns, 0), reference)
            history.append((tick_ns, command.groups))
            tick_ns += control_ns
        times = np.asarray([entry[0] for entry in history], dtype=np.int64)
        targets = origin_ns + np.arange(steps, dtype=np.int64)*dt_ns
        valid = (targets >= times[0]) & (targets <= times[-1])
        rows = np.zeros((steps, sum(len(self._previous[name]) for name in group_order)))
        packed = np.stack([np.concatenate([q[name] for name in group_order]) for _, q in history])
        for column in range(rows.shape[1]):
            # Subtract epoch before interpolation to preserve sub-tick precision.
            rows[valid, column] = np.interp(
                targets[valid]-times[0], times-times[0], packed[:, column]
            )
        return valid, rows

    def step(
        self,
        now_ns: int,
        state: RobotState,
        reference: ActionHorizon,
    ) -> RobotCommand:
        if self._previous is None or self._previous_velocity is None:
            self.reset(state)
        reference = self._gripper_reference(now_ns, state, reference)
        if reference.hold_groups and not self.braking_tracking:
            raise ValueError("per-group hold requires braking tracking")
        if self.braking_tracking:
            target = {name: values[0] for name, values in reference.groups.items()}
            target_velocity = {
                name: (
                    (values[1] - values[0]) / (reference.dt_ns / 1e9)
                    if len(values) > 1
                    else np.zeros_like(values[0])
                )
                for name, values in reference.groups.items()
            }
            output, velocities = {}, {}
            for name in target:
                limits = self._limits
                approach_limited = False
                if (
                    self._grasp_guard is not None
                    and self._grasp_guard["approach_max_velocity"] is not None
                    and self._gripper is not None
                    and name in self._gripper["group_indices"]
                ):
                    event = self._gripper_events.get(name)
                    index = self._gripper["group_indices"][name]
                    approach_limited = (
                        event is not None
                        and event.kind == "grasp"
                        and event.phase in {"approach", "closing"}
                    ) or (
                        event is None
                        and self._previous[name][index]
                        > self._gripper.get("close_threshold", 0.35)
                    )
                    if approach_limited:
                        approach_velocity = self._grasp_guard["approach_max_velocity"]
                        limits = ScalarLimits(
                            approach_velocity
                            if limits.max_velocity is None
                            else min(limits.max_velocity, approach_velocity),
                            limits.max_acceleration,
                            limits.position_limit_abs,
                            limits.mode,
                            limits.max_step_dt_s,
                        )
                    self.gripper_diagnostics.setdefault(name, {}).update(
                        {
                            "approach_speed_limited": bool(approach_limited),
                            "arm_velocity_limit_rad_s": limits.max_velocity,
                        }
                    )
                group_output, group_velocity = tracking_step(
                    {name: target[name]},
                    {name: target_velocity[name]},
                    {name: self._previous[name]},
                    {name: self._previous_velocity[name]},
                    dt_s=self._dt_s,
                    position_gain=self._alpha / self._dt_s,
                    limits=limits,
                    gripper_indices=self._gripper["group_indices"] if self._gripper else None,
                )
                output.update(group_output)
                velocities.update(group_velocity)
        else:
            target = {
                name: self._previous[name] + self._alpha * (values[0] - self._previous[name])
                for name, values in reference.groups.items()
            }
            output, velocities = limit_step(
                target,
                self._previous,
                self._previous_velocity,
                dt_s=self._dt_s,
                limits=self._limits,
                gripper_indices=self._gripper["group_indices"] if self._gripper else None,
            )
        for name in reference.hold_groups:
            velocity = self._previous_velocity[name]
            velocities[name] = decelerate_velocity(
                velocity,
                self._limits.max_acceleration,
                self._dt_s,
                mode=self._limits.mode,
                independent_index=(
                    self._gripper["group_indices"].get(name) if self._gripper else None
                ),
            )
            output[name] = self._previous[name] + velocities[name] * self._dt_s
        self._shape_grippers(now_ns, reference, output, velocities, state)
        self._bound_commands(output, velocities)
        self._command_history.append((now_ns, copy_group_vector(output)))
        self._previous = copy_group_vector(output)
        self._previous_velocity = copy_group_vector(velocities)
        return RobotCommand(groups=output, monotonic_ns=now_ns, plan_id=reference.plan_id)


def gripper_hysteresis_parameters(**options) -> dict:
    """Validate one tagged gripper mode without retaining another mode's fields."""

    mode = options.get("mode", "hysteresis")
    common = {
        "mode": mode,
        "max_velocity": options.get("max_velocity", 3.0),
        "max_acceleration": options.get("max_acceleration", 12.0),
        "max_closing_velocity": options.get("max_closing_velocity"),
    }
    if "group_indices" in options:
        common["group_indices"] = options["group_indices"]
    common_fields = set(common)
    discrete_fields = {
        "close_threshold",
        "open_threshold",
        "min_closed_s",
        "open_confirm_s",
        "closed_value",
        "open_value",
    }
    close_latch_fields = {"plunge_close_sync_tol_rad", "plunge_close_max_hold_s"}
    curve_fields = {"deadzone", "exponent"}

    if mode == "continuous":
        invalid = set(options) - common_fields
        if invalid:
            raise ValueError(f"continuous gripper mode does not accept {sorted(invalid)}")
        values = common
    elif mode == "curve":
        invalid = set(options) - common_fields - curve_fields
        if invalid:
            raise ValueError(f"curve gripper mode does not accept {sorted(invalid)}")
        if not curve_fields.issubset(options):
            raise ValueError("curve gripper mode requires deadzone and exponent")
        deadzone = float(options["deadzone"])
        exponent = float(options["exponent"])
        if not math.isfinite(deadzone) or not 0.0 <= deadzone < 1.0:
            raise ValueError("curve gripper deadzone must be finite and in [0, 1)")
        if not math.isfinite(exponent) or exponent <= 0.0:
            raise ValueError("curve gripper exponent must be finite and positive")
        values = {**common, "deadzone": deadzone, "exponent": exponent}
    elif mode in {"hysteresis", "close_latch"}:
        allowed_fields = discrete_fields | (close_latch_fields if mode == "close_latch" else set())
        invalid = set(options) - common_fields - allowed_fields
        if invalid:
            raise ValueError(f"{mode} gripper mode does not accept {sorted(invalid)}")
        defaults: dict[str, object] = {
            "close_threshold": 0.35,
            "open_threshold": 0.85,
            "min_closed_s": 0.0,
            "open_confirm_s": 0.0,
            "closed_value": 0.0,
            "open_value": 1.0,
        }
        if mode == "close_latch":
            defaults["plunge_close_sync_tol_rad"] = None
            defaults["plunge_close_max_hold_s"] = 0.54
        values = {
            **common,
            **defaults,
            **{key: options[key] for key in allowed_fields if key in options},
        }
    else:
        raise ValueError(
            "gripper mode must be 'continuous', 'curve', 'hysteresis', or 'close_latch'"
        )

    if "group_indices" not in values:
        raise ValueError("gripper group_indices are required")
    if any((not name or index < 0 for name, index in values["group_indices"].items())):
        raise ValueError("gripper group_indices must map non-empty names to non-negative indices")
    for key in ("max_velocity", "max_acceleration", "max_closing_velocity"):
        value = values[key]
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"gripper {key} must be finite and positive or null")
    if mode in {"hysteresis", "close_latch"}:
        if values["close_threshold"] >= values["open_threshold"]:
            raise ValueError("gripper close_threshold must be below open_threshold")
        if values["closed_value"] >= values["open_value"]:
            raise ValueError("gripper closed_value must be below open_value")
        if mode == "close_latch":
            if (
                not values["closed_value"]
                < values["close_threshold"]
                < values["open_threshold"]
                <= values["open_value"]
            ):
                raise ValueError(
                    "close_latch requires closed_value < close_threshold "
                    "< open_threshold <= open_value"
                )
            tol = values["plunge_close_sync_tol_rad"]
            if tol is not None:
                tol_val = float(tol)
                if isinstance(tol, bool) or not math.isfinite(tol_val) or tol_val < 0.0:
                    raise ValueError(
                        "close_latch plunge_close_sync_tol_rad must be non-negative or null"
                    )
                values["plunge_close_sync_tol_rad"] = tol_val
            hold_s = values["plunge_close_max_hold_s"]
            if isinstance(hold_s, bool) or not math.isfinite(float(hold_s)) or float(hold_s) < 0.0:
                raise ValueError("close_latch plunge_close_max_hold_s must be non-negative")
            values["plunge_close_max_hold_s"] = float(hold_s)
    return values


def gripper_release_guard_parameters(**options) -> dict:
    """Preserve pose tolerances and timeout for executors enabling the release guard."""

    values = {
        "mode": "latched_release",
        "kinematics": "yam",
        "kinematics_options": {},
        "position_tolerance_m": 0.02,
        "phase_timeout_s": 2.0,
        **options,
    }
    return values


def gripper_grasp_guard_parameters(**options) -> dict:
    """Preserve grasp stability conditions to avoid motion before the gripper closes."""

    values = {
        "position_tolerance_m": 0.02,
        "rotation_tolerance_rad": 0.0872664626,
        "settle_s": 0.15,
        "aperture_stability": 0.01,
        "phase_timeout_s": 2.0,
        "approach_max_velocity": None,
        **options,
    }
    return values


def smooth_parameters(**options) -> dict:
    """Preserve smoothing parameters; the experiment entry point merges explicit shared limits."""

    values = {
        "max_velocity": 2.0,
        "max_acceleration": 8.0,
        "position_limit_abs": 3.14,
        "mode": "per_joint",
        "max_step_dt_s": None,
        "cutoff_hz": 8.0,
        "tracking_mode": "legacy",
        "gripper": None,
        "release_guard": None,
        "grasp_guard": None,
        **options,
    }
    if values.get("gripper") is not None:
        values["gripper"] = gripper_hysteresis_parameters(**values["gripper"])
    if values.get("release_guard") is not None:
        values["release_guard"] = gripper_release_guard_parameters(**values["release_guard"])
    if values.get("grasp_guard") is not None:
        values["grasp_guard"] = gripper_grasp_guard_parameters(**values["grasp_guard"])
    if values["grasp_guard"] and values["release_guard"] is None:
        raise ValueError("grasp_guard requires release_guard for shared pose tracking")
    if values["release_guard"] and (
        values["gripper"] is None
        or values["gripper"]["mode"] not in {"continuous", "curve"}
    ):
        raise ValueError("release_guard requires a continuous or curve gripper")
    if values["release_guard"] and values["tracking_mode"] != "braking":
        raise ValueError("latched_release requires braking tracking")
    return values
