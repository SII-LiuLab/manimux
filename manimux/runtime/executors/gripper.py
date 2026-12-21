"""Gripper shaping and feedback-driven grasp/release state for smooth execution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from manimux.runtime.executors.dwell import advance_stationary_dwell, stale_open_hold
from manimux.runtime.executors.limits import ScalarLimits, limit_velocity
from manimux.types import ActionHorizon, GroupVector, RobotState, copy_group_vector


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


class GripperController:
    """Own latch, event and diagnostic state independently from arm filtering."""

    def __init__(self, settings: dict | None, release_guard: dict | None, grasp_guard: dict | None) -> None:
        self.settings = settings
        self._release_guard = release_guard
        self._grasp_guard = grasp_guard
        self._tracking_kinematics = None
        if release_guard is not None:
            from manimux.kinematics import build_kinematics

            self._tracking_kinematics = build_kinematics(
                release_guard["kinematics"],
                **release_guard["kinematics_options"],
            )
        self._gripper_closed: dict[str, bool] = {}
        self._gripper_closed_since_ns: dict[str, int | None] = {}
        self._gripper_open_candidate_ns: dict[str, int | None] = {}
        self._close_wait_ns: dict[str, int] = {}
        self._stationary_since_ns: dict[str, int] = {}
        self._last_open_ns: dict[str, int] = {}
        self.diagnostics: dict[str, dict[str, object]] = {}
        self._gripper_events: dict[str, _GripperEvent] = {}
        self._release_armed: dict[str, bool] = {}
        self._grasp_armed: dict[str, bool] = {}
        self._grasp_bypassed: set[str] = set()
        self._release_bypassed: set[str] = set()

    @property
    def uses_close_latch(self) -> bool:
        return self.settings is not None and self.settings["mode"] == "close_latch"

    @property
    def uses_continuous_gripper(self) -> bool:
        return self.settings is not None and self.settings["mode"] in {
            "continuous",
            "curve",
        }

    @property
    def needs_arm_command(self) -> bool:
        return bool(self.settings and (
            self.settings.get("stationary_release_dwell_s")
            or (self.settings.get("plunge_close_sync_tol_rad") is not None
                and self.settings.get("plunge_close_sync_source", "command") == "command")
        ))

    @property
    def supports_prediction(self) -> bool:
        return self._release_guard is None and self._grasp_guard is None and (
            self.settings is None or self.uses_continuous_gripper
        )

    def reset(self, state: RobotState, *, preserve_gripper_latch: bool = False) -> None:
        latched = self._gripper_closed if preserve_gripper_latch and self.uses_close_latch else {}
        closed_since = self._gripper_closed_since_ns
        self._gripper_closed = {}
        self._gripper_closed_since_ns = {}
        self._gripper_open_candidate_ns = {}
        self._close_wait_ns.clear()
        self._stationary_since_ns.clear()
        if not preserve_gripper_latch:
            self._last_open_ns.clear()
        self.diagnostics = {}
        self._gripper_events = {}
        self._release_armed = {}
        self._grasp_armed = {}
        self._grasp_bypassed = set()
        self._release_bypassed = set()
        if self.settings is None:
            return
        for name, index in self.settings["group_indices"].items():
            if name not in state.groups:
                raise ValueError(f"smooth gripper group {name!r} is absent from robot state")
            if index >= len(state.groups[name]):
                raise ValueError(
                    f"smooth gripper index {index} is outside group {name!r} "
                    f"with dimension {len(state.groups[name])}"
                )
            close_threshold = self.settings.get("close_threshold", 0.35)
            open_threshold = self.settings.get("open_threshold", 0.85)
            closed = latched.get(name, False) if self.uses_close_latch else False
            if self.settings["mode"] == "hysteresis":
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

    def _wait_for_arm(
        self, name: str, index: int, now_ns: int, reference: ActionHorizon,
        arm_command: GroupVector, measured: GroupVector, diagnostics: dict[str, object],
    ) -> bool:
        assert self.settings is not None
        tolerance = self.settings.get("plunge_close_sync_tol_rad")
        if tolerance is None:
            return False
        source = self.settings.get("plunge_close_sync_source", "command")
        position = measured[name] if source == "measured" else arm_command[name]
        error = np.abs(reference.groups[name][0] - position)
        error[index] = 0.0
        lag = float(np.max(error))
        started = self._close_wait_ns.setdefault(name, now_ns)
        limit = self.settings["plunge_close_max_hold_s"]
        expired = limit is not None and now_ns - started >= int(limit * 1e9)
        waiting = lag > tolerance and not expired
        diagnostics.update(
            plunge_sync_holding=waiting, arm_lag_rad=lag, plunge_close_sync_source=source,
            plunge_sync_timed_out=lag > tolerance and expired,
        )
        return waiting

    def _stationary_release_ready(
        self, name: str, index: int, now_ns: int, arm_command: GroupVector,
        previous_groups: GroupVector, dt_s: float, diagnostics: dict[str, object],
    ) -> bool:
        assert self.settings is not None
        dwell_s = self.settings.get("stationary_release_dwell_s", 0.0)
        if not dwell_s:
            return True
        delta = arm_command[name] - previous_groups[name]
        delta[index] = 0.0
        speed = float(np.max(np.abs(delta))) / dt_s
        since_ns = self._stationary_since_ns.setdefault(name, now_ns)
        ready, _ = advance_stationary_dwell(
            arm_closed=True, open_intent=True, arm_speed_rad_s=speed,
            dt_s=(now_ns - since_ns) / 1e9, current_dwell_s=0.0, dwell_s=dwell_s,
            max_arm_speed_rad_s=self.settings.get("stationary_release_max_speed_rad_s", 0.25),
        )
        if speed > self.settings.get("stationary_release_max_speed_rad_s", 0.25):
            self._stationary_since_ns.pop(name, None)
        diagnostics.update(arm_speed_rad_s=speed, stationary_release_waiting=not ready)
        return ready

    def shape(
        self,
        now_ns: int,
        reference: ActionHorizon,
        output: GroupVector,
        velocities: GroupVector,
        *,
        arm_command: GroupVector,
        measured: GroupVector,
        previous_groups: GroupVector,
        previous_velocity_groups: GroupVector,
        dt_s: float,
    ) -> None:
        if self.settings is None:
            return
        min_closed_ns = int(self.settings.get("min_closed_s", 0.0) * 1_000_000_000)
        open_confirm_ns = int(self.settings.get("open_confirm_s", 0.0) * 1_000_000_000)
        for name, index in self.settings["group_indices"].items():
            timing: dict[str, object] = {}
            if name in reference.hold_groups:
                self._close_wait_ns.pop(name, None)
                self._stationary_since_ns.pop(name, None)
                output[name][index] = previous_groups[name][index]
                velocities[name][index] = 0.0
                if self.uses_close_latch:
                    self._gripper_open_candidate_ns[name] = None
                event = self._gripper_events.get(name)
                if event is None or event.phase != "await_replan":
                    self.diagnostics[name] = {
                        "release_blocked": True,
                        "reason": "ik_hold",
                    }
                continue
            desired = float(reference.groups[name][0, index])
            event = self._gripper_events.get(name)
            if event is not None:
                if event.phase == "approach":
                    output[name][index] = previous_groups[name][index]
                    velocities[name][index] = 0.0
                    continue
                desired = float(event.target[index])
            closed = self._gripper_closed[name]
            if self.uses_continuous_gripper:
                # Curve mode has already transformed the model aperture before IK.
                # Both stateless modes execute the resolved normalized target here.
                goal = float(np.clip(desired, 0.0, 1.0))
            else:
                close_requested = (
                    desired < self.settings["close_threshold"]
                    if self.uses_close_latch
                    else desired <= self.settings["close_threshold"]
                )
                stale = False
                if not closed and name in self._last_open_ns:
                    capture = reference.observation_capture_time_ns
                    stale = stale_open_hold(
                        plan_observation_ns=(
                            reference.observation_time_ns if capture is None else capture
                        ),
                        last_open_ns=self._last_open_ns[name], now_ns=now_ns,
                        hold_window_ns=int(self.settings["stale_open_hold_s"] * 1e9),
                    )
                    if stale:
                        timing["stale_open_hold"] = True
                closing = not closed and close_requested and not stale
                waiting = closing and self._wait_for_arm(
                    name, index, now_ns, reference, arm_command, measured, timing,
                )
                if not waiting:
                    self._close_wait_ns.pop(name, None)
                if closing and not waiting:
                    closed = True
                    self._gripper_closed[name] = True
                    self._gripper_closed_since_ns[name] = now_ns
                    self._gripper_open_candidate_ns[name] = None
                elif closed:
                    closed_since = self._gripper_closed_since_ns[name]
                    hold_elapsed = (
                        closed_since is not None and now_ns - closed_since >= min_closed_ns
                    )
                    if hold_elapsed and desired >= self.settings["open_threshold"]:
                        candidate = self._gripper_open_candidate_ns[name]
                        if candidate is None:
                            self._gripper_open_candidate_ns[name] = now_ns
                        ready = self._stationary_release_ready(
                            name, index, now_ns, arm_command, previous_groups, dt_s, timing,
                        )
                        confirmed = (
                            candidate is not None and now_ns - candidate >= open_confirm_ns
                        ) or (self.uses_close_latch and open_confirm_ns == 0)
                        if ready and confirmed:
                            self._stationary_since_ns.pop(name, None)
                            if self.settings.get("stale_open_hold_s"):
                                self._last_open_ns[name] = now_ns
                            closed = False
                            self._gripper_closed[name] = False
                            self._gripper_closed_since_ns[name] = None
                            self._gripper_open_candidate_ns[name] = None
                    else:
                        self._gripper_open_candidate_ns[name] = None
                        self._stationary_since_ns.pop(name, None)

                goal = (
                    self.settings["closed_value"]
                    if closed
                    else desired
                    if self.uses_close_latch
                    else self.settings["open_value"]
                )
                if waiting:
                    goal = min(
                        self.settings["open_value"],
                        max(float(previous_groups[name][index]),
                            self.settings["close_threshold"] + 0.08),
                    )
                elif stale:
                    goal = self.settings["open_value"]
            previous = float(previous_groups[name][index])
            previous_velocity = float(previous_velocity_groups[name][index])
            velocity = float(
                limit_velocity(
                    np.asarray((goal - previous) / dt_s),
                    np.asarray(previous_velocity),
                    dt_s,
                    self.settings["max_velocity"],
                    self.settings["max_acceleration"],
                    self.settings["max_closing_velocity"],
                )
            )
            command = previous + velocity * dt_s
            output[name][index] = float(
                np.clip(
                    command,
                    # A close setpoint is not a mechanical lower bound. Starting
                    # below it must still respect the velocity/acceleration limits.
                    0.0
                    if self.uses_close_latch or self.uses_continuous_gripper
                    else self.settings["closed_value"],
                    1.0
                    if self.uses_continuous_gripper
                    else self.settings["open_value"],
                )
            )
            velocities[name][index] = velocity
            if self.uses_close_latch:
                self.diagnostics[name] = {
                    "mode": "close_latch",
                    "latched_closed": closed,
                    "desired_aperture": desired,
                    "target_aperture": goal,
                    "command_aperture": float(output[name][index]),
                    **timing,
                }

    @staticmethod
    def _rotation_error(actual: np.ndarray, target: np.ndarray) -> float:
        cosine = (np.trace(actual[:3, :3].T @ target[:3, :3]) - 1.0) / 2.0
        return float(np.arccos(np.clip(cosine, -1.0, 1.0)))

    def _capture_event(self, name, now_ns, state, reference, previous):
        index = self.settings["group_indices"][name]
        measured = state.groups[name]
        tracking = reference.tracking_groups
        holds = reference.hold_groups
        close_threshold = self.settings.get("close_threshold", 0.35)
        open_threshold = self.settings.get("open_threshold", 0.85)
        closed_value = self.settings.get("closed_value", 0.0)
        open_value = self.settings.get("open_value", 1.0)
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
            if previous[name][index] <= close_threshold:
                self._release_armed[name] = True
            if (
                previous[name][index] >= open_threshold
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
        return event

    def _advance_event(self, name, event, now_ns, measured, previous, previous_velocity):
        kin = self._tracking_kinematics
        index = self.settings["group_indices"][name]
        closed_value = self.settings.get("closed_value", 0.0)
        open_value = self.settings.get("open_value", 1.0)
        open_threshold = self.settings.get("open_threshold", 0.85)
        actual_pose = kin.fk(measured[:index], float(measured[index]))
        target_pose = kin.fk(event.target[:index], float(event.target[index]))
        error = float(np.linalg.norm(actual_pose[:3, 3] - target_pose[:3, 3]))
        rotation_error = None
        if event.kind == "grasp":
            guard = self._grasp_guard
            assert guard is not None
            command_pose = kin.fk(
                previous[name][:index], float(previous[name][index])
            )
            rotation_error = self._rotation_error(actual_pose, target_pose)
            arrived = (
                error <= guard["position_tolerance_m"]
                and rotation_error <= guard["rotation_tolerance_rad"]
                and np.linalg.norm(command_pose[:3, 3] - target_pose[:3, 3])
                <= guard["position_tolerance_m"]
                and self._rotation_error(command_pose, target_pose)
                <= guard["rotation_tolerance_rad"]
                and np.max(np.abs(previous_velocity[name][:index])) <= 0.1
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
                    and previous[name][index] <= closed_value + 0.02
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
                and previous[name][index] >= open_value - 0.02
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
        return error, rotation_error

    def reference(
        self,
        now_ns: int,
        state: RobotState,
        reference: ActionHorizon,
        *,
        previous: GroupVector,
        previous_velocity: GroupVector,
    ) -> ActionHorizon:
        """Finish a grasp/release at its captured pose, then await a fresh observation."""
        if self._release_guard is None:
            return reference
        assert self.settings is not None
        if reference.tracking_groups is None:
            raise ValueError("latched release requires an unblended tracking reference")
        groups = {name: rows.copy() for name, rows in reference.groups.items()}
        tracking = copy_group_vector(reference.tracking_groups)
        holds = set(reference.hold_groups)
        kin = self._tracking_kinematics
        for name, index in self.settings["group_indices"].items():
            measured = state.groups[name]
            if index != kin.num_arm_joints or len(measured) != kin.state_dim:
                raise ValueError(
                    "gripper pose tracking requires packed arm joints followed by gripper"
                )
            event = self._capture_event(name, now_ns, state, reference, previous)
            if event is None:
                self.diagnostics[name] = {
                    "release_phase": "idle",
                    "release_blocked": False,
                    "grasp_phase": "idle",
                    "grasp_guard_bypassed": name in self._grasp_bypassed,
                    "release_guard_bypassed": name in self._release_bypassed,
                    "desired_aperture": float(reference.groups[name][0, index]),
                }
                continue
            error, rotation_error = self._advance_event(
                name, event, now_ns, measured, previous, previous_velocity,
            )
            # Keep a static arm target (zero reference velocity) through the event.
            if event.phase == "await_replan":
                # Brake existing command velocity and freeze aperture while
                # waiting for fresh inference, rather than continuing the old pose.
                groups[name][:] = previous[name]
                tracking[name] = previous[name].copy()
                holds.add(name)
            else:
                groups[name][:] = event.target
                tracking[name] = event.target.copy()
                holds.discard(name)
            self.diagnostics[name] = {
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

    def arm_limits(self, name: str, limits: ScalarLimits, previous: GroupVector) -> ScalarLimits:
        approach_limited = False
        if (
            self._grasp_guard is not None
            and self._grasp_guard["approach_max_velocity"] is not None
            and self.settings is not None
            and name in self.settings["group_indices"]
        ):
            event = self._gripper_events.get(name)
            index = self.settings["group_indices"][name]
            approach_limited = (
                event is not None
                and event.kind == "grasp"
                and event.phase in {"approach", "closing"}
            ) or (
                event is None
                and previous[name][index]
                > self.settings.get("close_threshold", 0.35)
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
            self.diagnostics.setdefault(name, {}).update(
                {
                    "approach_speed_limited": bool(approach_limited),
                    "arm_velocity_limit_rad_s": limits.max_velocity,
                }
            )
        return limits
