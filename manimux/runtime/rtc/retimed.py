"""RTC over retimed joint paths, with shared progress selection and gap recovery.

Rebuild fixed-size RTC conditions on the observation clock from the accepted
nominal trajectory. Position lead belongs exclusively to the executor grid.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from manimux.kinematics.poses import interpolate_pose_rows, pose_matrix
from manimux.kinematics.retiming import plan_path_timing, rotation_distance
from manimux.policies.base import action_interval_ns
from manimux.runtime.inference import InferenceSubmission
from manimux.runtime.rtc.mask import soft_mask
from manimux.runtime.rtc.request import RtcInferenceRequest
from manimux.runtime.rtc.strategy import RtcInferenceStrategy
from manimux.runtime.safety import RuntimeState
from manimux.types import (
    ActionChunk,
    ActionContext,
    FloatArray,
    GroupTrajectory,
    GroupVector,
    InferenceResponse,
    ObservationSnapshot,
    RuntimeTrajectory,
    copy_group_vector,
)

if TYPE_CHECKING:
    from manimux.kinematics.retiming import RetimedPath
    from manimux.kinematics.robot import RobotKinematics
    from manimux.policy_adapter.base import PolicyAdapter
    from manimux.runtime.feedback import CommandFeedback
    from manimux.runtime.inference import CommitSettings, RequestState
    from manimux.runtime.position_lead import PositionLead
    from manimux.runtime.timeline import ActionTimeline, CommitResult

DEFAULTS = {
    "strength": 0.5,
    "rotation_radius_m": 0.10,
    "stationary_distance_m": 0.0002,
    "gripper_protection": True,
    "gripper_event_delta": 0.08,
    "gripper_motion_delta": 0.005,
    "gripper_protect_before_steps": 0,
    "gripper_transition_steps": 0,
    "min_interval_ratio": 0.35,
    "match_window_s": 0.6,
    "match_progress": True,
    "match_resolution_steps": 0.25,
    "max_position_gap_m": 0.025,
    "max_rotation_gap_rad": 0.30,
    "max_gripper_gap": 0.15,
    "min_direction_cosine": 0.0,
    "direction_window_s": 0.05,
    "direction_min_displacement_m": 0.001,
    "gap_transition_s": 0.20,
    "min_future_s": 0.6,
    "runtime_substeps": 8,
}


def retimed_parameters(options: Mapping[str, Any]) -> dict[str, Any]:
    unknown = set(options) - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"unknown rtc_retime settings: {sorted(unknown)}")
    values = {**DEFAULTS, **options}
    numeric = values.copy()
    if type(numeric.pop("match_progress")) is not bool:
        raise ValueError("rtc_retime.match_progress must be boolean")
    if type(numeric.pop("gripper_protection")) is not bool:
        raise ValueError("rtc_retime.gripper_protection must be boolean")
    for key, value in numeric.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"rtc_retime.{key} must be finite numeric")
    step_options = {"gripper_protect_before_steps", "gripper_transition_steps"}
    for key in numeric.keys() - {"strength", "min_direction_cosine"} - step_options:
        if values[key] <= 0:
            raise ValueError(f"rtc_retime.{key} must be positive")
    if not 0 <= values["strength"] <= 1 or not 0 < values["min_interval_ratio"] <= 1:
        raise ValueError("rtc_retime strength/interval ratio must lie in [0,1]/(0,1]")
    if not -1 <= values["min_direction_cosine"] <= 1:
        raise ValueError("rtc_retime.min_direction_cosine must lie in [-1,1]")
    if not 0.01 <= values["match_resolution_steps"] <= 1:
        raise ValueError("rtc_retime.match_resolution_steps must be in [0.01, 1]")
    if type(values["runtime_substeps"]) is not int or values["runtime_substeps"] < 2:
        raise ValueError("rtc_retime.runtime_substeps must be an integer >= 2")
    for key in step_options:
        if type(values[key]) is not int or values[key] < 0:
            raise ValueError(f"rtc_retime.{key} must be an integer >= 0")
    return values


def interpolate_rows(rows: FloatArray, positions: FloatArray | float) -> FloatArray:
    p = np.clip(np.asarray(positions), 0, len(rows) - 1)
    lo = np.floor(p).astype(int)
    hi = np.minimum(lo + 1, len(rows) - 1)
    fraction = (p - lo)[..., None]
    interpolated: FloatArray = rows[lo] * (1 - fraction) + rows[hi] * fraction
    return interpolated


def recovery_phase_mask(
    poses: FloatArray,
    openings: FloatArray,
    cumulative_distance: FloatArray,
    candidates: FloatArray,
    anchor: float,
    options: dict[str, Any],
) -> NDArray[np.bool_]:
    """Permit rephasing only across quiet rows. A stale press/release is ambiguous."""
    rows = np.arange(len(poses))
    angular = np.r_[0.0, np.cumsum(rotation_distance(poses[:-1, :3, :3], poses[1:, :3, :3]))]
    aperture = np.r_[0.0, np.cumsum(np.abs(np.diff(openings)))]

    def excursion(length: FloatArray) -> FloatArray:
        return np.abs(np.interp(candidates, rows, length) - np.interp(anchor, rows, length))

    quiet = options["stationary_distance_m"]
    mask: NDArray[np.bool_] = (
        (excursion(cumulative_distance) <= quiet)
        & (excursion(angular) * options["rotation_radius_m"] <= quiet)
        & (excursion(aperture) <= options["gripper_motion_delta"])
    )
    # Without a click signal, don't guess whether a significant out-and-back
    # movement or aperture event in the elapsed prefix has already happened.
    until = np.maximum(anchor, candidates)
    for axis in poses[:, :3, 3].T:
        rise = np.maximum.accumulate(axis - np.minimum.accumulate(axis))
        fall = np.maximum.accumulate(np.maximum.accumulate(axis) - axis)
        backtrack = np.minimum(np.interp(until, rows, rise), np.interp(until, rows, fall))
        mask &= backtrack < options["direction_min_displacement_m"]
    opening_span = np.maximum.accumulate(openings) - np.minimum.accumulate(openings)
    mask &= np.interp(until, rows, opening_span) < options["gripper_event_delta"]
    return mask


class HandoffMismatch(ValueError):
    def __init__(self, diagnostics: dict[str, Any]) -> None:
        super().__init__("retimed_handoff_no_compatible_progress")
        self.diagnostics = diagnostics


class RetimedRtcStrategy(RtcInferenceStrategy):
    """Fixed model grid, variable source progress, executable-reference conditions."""

    def __init__(
        self, config: dict[str, Any], *, kinematics: RobotKinematics | None = None
    ) -> None:
        self.options = retimed_parameters(config["inference"].get("rtc_retime") or {})
        if kinematics is None:
            from manimux.embodiments.robot import RobotModel

            kinematics = RobotModel.from_config(config["robot"]["config"]).kinematics
        self.models = kinematics.models
        self.arm_dofs = {
            name: config["robot"]["group_layouts"][name]["arm_dofs"]
            for name in config["robot"]["group_dims"]
        }
        for name, dims in config["robot"]["group_dims"].items():
            if name not in self.models or dims != self.arm_dofs[name] + 1:
                raise ValueError(
                    "retimed RTC requires an FK arm and one normalized gripper per group"
                )
        super().__init__(config)

    @property
    def name(self) -> str:
        return "rtc_retime"

    def reset(self) -> None:
        super().reset()
        self._observed: dict[int, GroupVector] = {}
        self._dispatch_ns: int | None = None
        self._nominal_velocity: GroupVector = {}
        self._issued: GroupVector = {}
        self._gap_attempt_ns: int | None = None
        self._serial_request_seq: int | None = None

    def on_command_feedback(self, feedback: CommandFeedback) -> None:
        """Use only completed submissions, including holds, on this planner's own clock."""
        command = feedback.command
        stamp = command.monotonic_ns
        dt = 0.0 if self._dispatch_ns is None else (stamp - self._dispatch_ns) * 1e-9
        self._nominal_velocity = {
            name: (q - self._issued[name]) / dt if dt > 0 else np.zeros_like(q)
            for name, q in command.groups.items()
        }
        self._dispatch_ns = stamp
        self._issued = copy_group_vector(command.groups)

    def _forget_request(self, request_seq: int) -> None:
        super()._forget_request(request_seq)
        self._observed.pop(request_seq, None)

    def build_submission(
        self,
        *,
        session_id: str,
        request_seq: int,
        now_ns: int,
        snapshot: ObservationSnapshot,
        adapter: PolicyAdapter,
        timeline: ActionTimeline,
        request_state: RequestState,
        runtime_state: RuntimeState,
    ) -> InferenceSubmission | None:
        if runtime_state != RuntimeState.RUNNING:
            return None
        dt = action_interval_ns(self._config["policy"])
        horizon = self._config["policy"]["horizon_policy_steps"]
        delay = max(self._delay_forecast)
        executed = 0
        condition = weights = None
        forecast = 0
        serial_restart = self._gap_attempt_ns is not None
        if self._gap_attempt_ns is not None:
            # The rejection may occur after this tick sampled its state.
            if snapshot.state.monotonic_ns <= self._gap_attempt_ns:
                return None
            self._serial_request_seq = request_seq
        elif self._active_rows is not None:
            executed = self._active_offset + timeline.cursor(now_ns)
            # Both progress and remaining budget refer to the accepted execution clock.
            trigger = self.execution_horizon(len(self._active_rows), delay)
            if executed < trigger and timeline.remaining_ns(now_ns) > (delay + 1) * dt:
                return None
            # Stop at the first gap. Never condition on extrapolated or resurrected plans.
            samples: list[GroupVector] = []
            for i in range(max(0, horizon - delay)):
                sample = timeline.sample_runtime(snapshot.state.monotonic_ns + i * dt)
                if sample is None:
                    break
                samples.append(sample)
            overlap = len(samples)
            if delay <= overlap and delay <= horizon - overlap and overlap > 0:
                width = sum(len(samples[0][g]) for g in self._group_order)
                condition = np.zeros((horizon, width))
                for i, sample in enumerate(samples):
                    condition[i] = np.concatenate([sample[g] for g in self._group_order])
                weights = soft_mask(horizon, horizon - overlap, delay)
                forecast = delay
        request = RtcInferenceRequest(
            session_id=session_id,
            request_seq=request_seq,
            observation_time_ns=snapshot.state.monotonic_ns,
            deadline_ns=now_ns + int(self._config["policy"]["timeout_s"] * 1e9),
            observation=adapter.build_observation(snapshot),
            instruction=self._config["run"]["task_prompt"],
            action_condition=condition,
            condition_weights=weights,
            action_condition_space=timeline.action_space,
            rtc_beta=self._rtc_beta,
        )
        if condition is not None:
            self._conditioned_requests.add(request_seq)
        self._request_started_ns[request_seq] = now_ns
        self._request_observation_ns[request_seq] = snapshot.state.monotonic_ns
        self._request_forecast[request_seq] = forecast
        self._observed[request_seq] = copy_group_vector(snapshot.state.groups)
        return InferenceSubmission(
            request,
            {
                "conditioned": condition is not None,
                "forecast_delay": forecast,
                "executed_steps": executed,
                "runtime_overlap_steps": overlap if condition is not None else 0,
                "condition_source": "serial_restart" if serial_restart else "retimed_runtime",
                "condition_handoff_skip_steps": 0,
            },
        )

    def prepare_chunk(
        self, *, chunk: ActionChunk, response: InferenceResponse, now_ns: int
    ) -> ActionChunk:
        super().prepare_chunk(chunk=chunk, response=response, now_ns=now_ns)
        if chunk.action_space != "joint_position" or chunk.source_offset_steps or chunk.handoff:
            raise ValueError(
                "retimed RTC requires complete predictions in the execution space, "
                "without waypoint handoff"
            )
        if chunk.horizon_steps < 2 or any(
            rows.shape[1] != self.arm_dofs[name] + 1
            or not np.isfinite(rows).all()
            or np.any((rows[:, -1] < 0) | (rows[:, -1] > 1))
            for name, rows in chunk.groups.items()
            if name in self.arm_dofs
        ):
            raise ValueError("Invalid retimed joint path or normalized gripper")
        if abs(chunk.dt_ns - action_interval_ns(self._config["policy"])) > 1:
            raise ValueError("retimed RTC playback grid mismatch")
        if set(chunk.groups) != set(self._group_order):
            raise ValueError("retimed RTC requires all groups")
        if chunk.runtime_trajectory is not None or "pre_ik_knots_s" in chunk.metadata:
            grid = chunk.runtime_trajectory
            if grid is None or chunk.policy_targets is None:
                raise ValueError("Dense retimed RTC requires a timed pre-IK path")
            knots = np.asarray(chunk.metadata.get("pre_ik_knots_s"), dtype=float)
            if (
                knots.shape != (chunk.horizon_steps,)
                or not np.isfinite(knots).all()
                or knots[0] != 0
                or np.any(np.diff(knots) <= 0)
            ):
                raise ValueError("Invalid pre-IK knot clock")
            if knots[-1] * 1e9 > grid.dt_ns * (grid.horizon_steps - 1) + 1:
                raise ValueError("Incomplete dense IK grid")
        return chunk

    def source_expired(self, chunk: ActionChunk, now_ns: int, timeline: ActionTimeline) -> bool:
        """Check the solved source clock before attempting to install a late reply."""
        knots = cast(Sequence[float] | None, chunk.metadata.get("pre_ik_knots_s"))
        duration = (
            round(float(knots[-1]) * 1e9)
            if knots is not None
            else (chunk.horizon_steps - 1) * chunk.dt_ns
        )
        if now_ns <= chunk.observation_time_ns + duration:
            return False
        # An entirely stale reply cannot even be matched. If the previous
        # plan also ended, require a fresh observation for the restart.
        if timeline.accepted_request_seq >= 0 and now_ns > timeline.runtime_end_ns:
            self._gap_attempt_ns = now_ns
        return True

    def _geometry(self, groups: GroupTrajectory) -> GroupTrajectory:
        return {
            name: np.stack([self.models[name].fk(q) for q in rows]) for name, rows in groups.items()
        }

    def prepare_decode_context(self, context: ActionContext) -> ActionContext:
        if context.request_seq == self._serial_request_seq:
            context = replace(context, execution_time_ns=None)
        return replace(
            context,
            tcp_retime_options=self.options,
            rtc_prefix_steps=self._request_forecast.get(context.request_seq, 0),
        )

    def commit_settings(
        self, *, response: InferenceResponse, measured: GroupVector, last_command: GroupVector
    ) -> CommitSettings:
        settings = super().commit_settings(
            response=response,
            measured=measured,
            last_command=last_command,
        )
        if response.request_seq == self._serial_request_seq:
            return replace(settings, source_starts_at_commit=True)
        return settings

    def _retime_path(self, chunk: ActionChunk) -> RetimedPath:
        prefix = self._request_forecast.get(chunk.request_seq, 0)
        knots = chunk.metadata.get("pre_ik_knots_s")
        if knots is not None:
            # The decoder already solved the entire path on this clock.
            if chunk.policy_targets is None or chunk.runtime_trajectory is None:
                raise ValueError("Pre-IK timing requires TCP targets and timed joint samples")
            grid = chunk.runtime_trajectory
            if (
                grid.start_time_ns != chunk.observation_time_ns
                or grid.executor_groups is not None
                or any(len(rows) != chunk.horizon_steps for rows in chunk.policy_targets.values())
            ):
                raise ValueError("Inconsistent timed IK source")
            groups = chunk.policy_targets
            geometry = {
                name: np.stack([pose_matrix(row[:7]) for row in rows])
                for name, rows in groups.items()
            }
            knots = np.asarray(knots, dtype=float)
        else:
            if chunk.metadata.get("ik_backend") or chunk.policy_targets is not None:
                raise ValueError("Retimed IK chunk missing its pre-IK TCP timing")
            groups = chunk.groups
            geometry = self._geometry(groups)
        apertures = {name: rows[:, -1] for name, rows in groups.items()}
        return plan_path_timing(
            geometry, apertures, chunk.dt_ns / 1e9, self.options, prefix, knots=knots
        )

    def _outgoing_progress(
        self,
        chunk: ActionChunk,
        now_ns: int,
        timeline: ActionTimeline,
        measured: GroupVector,
        current_command: GroupVector,
        old: GroupVector | None,
    ) -> tuple[GroupTrajectory, GroupTrajectory, dict[str, float], GroupVector]:
        """Measure traveled distance and recent direction on the outgoing reference."""
        history_times = np.linspace(chunk.observation_time_ns, now_ns, 17).astype(np.int64)
        history = [timeline.sample_runtime(int(t)) for t in history_times]
        observed = self._observed.get(chunk.request_seq, measured)
        current_geo = self._geometry(
            {n: np.asarray([q]) for n, q in measured.items()},
        )
        command_geo = self._geometry(
            {n: np.asarray([q]) for n, q in current_command.items()},
        )
        old_distance, directions = {}, {}
        window_ns = round(self.options["direction_window_s"] * 1e9)
        before = timeline.sample_runtime(now_ns - window_ns) if old is not None else None
        for name in self._group_order:
            points = [self.models[name].fk(s[name])[:3, 3] for s in history if s is not None]
            displacement = current_geo[name][0, :3, 3] - self.models[name].fk(observed[name])[:3, 3]
            old_distance[name] = (
                float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
                if len(points) >= 2
                else float(np.linalg.norm(displacement))
            )
            directions[name] = (
                (self.models[name].fk(old[name])[:3, 3] - self.models[name].fk(before[name])[:3, 3])
                if old is not None and before is not None
                else np.zeros(3)
            )
        return current_geo, command_geo, old_distance, directions

    def _match_progress(
        self,
        chunk: ActionChunk,
        path: RetimedPath,
        now_ns: int,
        elapsed: float,
        timeline: ActionTimeline,
        measured: GroupVector,
        current_command: GroupVector,
    ) -> tuple[float, bool, dict[str, Any]]:
        """Choose one compatible source phase; rejection never changes the timeline."""
        opt, h = self.options, chunk.horizon_steps
        geo, knots = path.geometry, path.knots
        arm_lengths, gripper_events = path.arm_lengths, path.gripper_events
        phase = float(np.interp(elapsed, knots, np.arange(h)))
        old = timeline.sample_runtime(now_ns)
        recovery = old is None
        if not opt["match_progress"] and not recovery:
            return phase, False, {}
        if recovery and timeline.accepted_request_seq < 0:
            return phase, False, {}
        if recovery and now_ns > timeline.runtime_end_ns:
            # Single in-flight. Acceptance clears this before the next submission.
            self._gap_attempt_ns = now_ns
        # Match against the measured arm and the held or moving command anchor.
        current_geo, command_geo, old_distance, directions = self._outgoing_progress(
            chunk,
            now_ns,
            timeline,
            measured,
            current_command,
            old,
        )
        upper = float(
            np.interp(
                min(knots[-1] - opt["min_future_s"], elapsed + opt["match_window_s"]),
                knots,
                np.arange(h),
            )
        )
        if opt["gripper_protection"]:
            events = np.flatnonzero(gripper_events)
            if len(events):
                upper = min(upper, float(events[0]))
            for rows in chunk.groups.values():
                # Gradual aperture travel also limits how far the shared phase can advance.
                aperture_travel = np.r_[0, np.cumsum(np.abs(np.diff(rows[:, -1])))]
                crossings = np.flatnonzero(aperture_travel >= opt["gripper_event_delta"])
                if len(crossings):
                    upper = min(upper, max(0, float(crossings[0] - 1)))
        candidates = np.arange(0, max(0, upper) + 1e-9, opt["match_resolution_steps"])
        candidates = np.unique(np.r_[candidates, min(phase, max(0, upper))])
        # Do not skip actions from a newly observed stationary hold. For an older
        # observation only rephase across a quiet interval around the last covered
        # source time; without a discrete click channel a moving prefix is ambiguous.
        if recovery:
            covered_s = max(0.0, (timeline.runtime_end_ns - chunk.observation_time_ns) * 1e-9)
            anchor_phase = float(np.interp(min(covered_s, elapsed), knots, np.arange(h)))
            if covered_s == 0:
                candidates = np.array([0.0])
            elif anchor_phase <= upper:
                candidates = np.unique(np.r_[candidates, anchor_phase])
        scores = np.zeros(len(candidates))
        diagnostics: dict[str, dict[str, int | float]] = {}
        compatible = np.ones(len(candidates), dtype=bool)
        issued_xyz = {}
        for name in self._group_order:
            q = interpolate_rows(chunk.groups[name], candidates)
            quats = Rotation.from_matrix(geo[name][:, :3, :3]).as_quat()
            pose_rows = np.column_stack((geo[name][:, :3, 3], quats[:, [3, 0, 1, 2]]))
            poses = interpolate_pose_rows(pose_rows, candidates)
            xyz = poses[:, :3]
            rotations = Rotation.from_quat(poses[:, [4, 5, 6, 3]]).as_matrix()
            gap = np.linalg.norm(xyz - current_geo[name][0, :3, 3], axis=1)
            command_gap = np.linalg.norm(xyz - command_geo[name][0, :3, 3], axis=1)
            angle = rotation_distance(rotations, current_geo[name][0, :3, :3])
            opening = q[:, -1]
            grip = np.abs(opening - measured[name][-1])
            times = np.interp(candidates, np.arange(h), knots)
            ahead = np.interp(times + opt["direction_window_s"], knots, np.arange(h))
            tangent = interpolate_rows(geo[name][:, :3, 3], ahead) - xyz
            travel = np.linalg.norm(tangent, axis=1)
            old_travel = np.linalg.norm(directions[name])
            moving = (travel >= opt["direction_min_displacement_m"]) & (
                old_travel >= opt["direction_min_displacement_m"]
            )
            cosine = np.ones(len(candidates))
            np.divide(tangent @ directions[name], travel * old_travel, out=cosine, where=moving)
            gates = {
                "measured_position": gap <= opt["max_position_gap_m"],
                "nominal_position": command_gap <= opt["max_position_gap_m"],
                "rotation": angle <= opt["max_rotation_gap_rad"],
                "opening": grip <= opt["max_gripper_gap"],
                "direction": cosine >= opt["min_direction_cosine"],
            }
            if recovery:
                issued = self._issued.get(name, current_command[name])
                issued_xyz[name] = self.models[name].fk(issued)[:3, 3]
                gates["issued_position"] = (
                    np.linalg.norm(xyz - issued_xyz[name], axis=1) <= opt["max_position_gap_m"]
                )
                gates["held_opening"] = np.abs(q[:, -1] - issued[-1]) <= opt["max_gripper_gap"]
                aperture = chunk.groups[name][:, -1]
                gates["action_phase"] = recovery_phase_mask(
                    geo[name],
                    aperture,
                    arm_lengths[name],
                    candidates,
                    anchor_phase,
                    opt,
                )
            diagnostics[name] = {key: int((~passed).sum()) for key, passed in gates.items()}
            diagnostics[name]["min_measured_gap_mm"] = float(gap.min() * 1000)
            diagnostics[name]["min_nominal_gap_mm"] = float(command_gap.min() * 1000)
            diagnostics[name]["min_rotation_rad"] = float(angle.min())
            diagnostics[name]["min_opening_gap"] = float(grip.min())
            compatible &= np.logical_and.reduce(list(gates.values()))
            progress_error = (
                np.interp(candidates, np.arange(h), arm_lengths[name]) - old_distance[name]
            )
            scores += (gap / opt["max_position_gap_m"]) ** 2 + (
                progress_error / opt["max_position_gap_m"]
            ) ** 2
            scores += (angle / opt["max_rotation_gap_rad"]) ** 2 + (
                grip / opt["max_gripper_gap"]
            ) ** 2
            scores += 0.25 * (1 - cosine)
        scores[~compatible] = np.inf
        best_index = None
        for index in np.argsort(scores):
            if not np.isfinite(scores[index]):
                break
            valid = True
            for name in self._group_order:
                position = candidates[index]
                if "pre_ik_knots_s" in chunk.metadata:
                    sampled = chunk.runtime_trajectory
                    assert sampled is not None
                    elapsed_s = np.interp(position, np.arange(h), knots)
                    row = interpolate_rows(sampled.groups[name], elapsed_s * 1e9 / sampled.dt_ns)
                else:
                    row = interpolate_rows(chunk.groups[name], position)
                pose = self.models[name].fk(row)
                if (
                    np.linalg.norm(pose[:3, 3] - current_geo[name][0, :3, 3])
                    > opt["max_position_gap_m"]
                    or np.linalg.norm(pose[:3, 3] - command_geo[name][0, :3, 3])
                    > opt["max_position_gap_m"]
                    or (
                        recovery
                        and np.linalg.norm(pose[:3, 3] - issued_xyz[name])
                        > opt["max_position_gap_m"]
                    )
                    or rotation_distance(pose[:3, :3], current_geo[name][0, :3, :3])
                    > opt["max_rotation_gap_rad"]
                ):
                    diagnostics[name]["exact_fk"] = diagnostics[name].get("exact_fk", 0) + 1
                    valid = False
                    break
            if valid:
                best_index = int(index)
                break
        if best_index is None:
            raise HandoffMismatch(
                {
                    "recovery": recovery,
                    "candidates": len(candidates),
                    "groups": diagnostics,
                }
            )
        phase = float(candidates[best_index])
        match_info = {
            "gap_recovery": recovery,
            "overlap_reference_distance_m": old_distance,
            "match_score": float(scores[best_index]),
        }
        return phase, True, match_info

    def _validate_positions(self, dense: GroupTrajectory) -> None:
        safety = self._config["executor"]["command_safety"]
        for name, rows in dense.items():
            lower = (safety.get("position_lower") or {}).get(name)
            upper = (safety.get("position_upper") or {}).get(name)
            if (
                not np.isfinite(rows).all()
                or (lower is not None and np.any(rows < lower))
                or (upper is not None and np.any(rows > upper))
            ):
                raise ValueError("retimed_path_outside_joint_bounds")

    def _connect_hold(
        self,
        groups: GroupTrajectory,
        join_rows: int,
        runtime_dt: int,
        current_command: GroupVector,
        command_velocity: GroupVector,
    ) -> GroupTrajectory:
        """Join the held command to the selected first row without consuming any source rows."""
        dt = runtime_dt * 1e-9
        duration = join_rows * dt
        u = np.arange(join_rows) / join_rows
        weight = u**2 * (3 - 2 * u)
        connected = {}
        for name, source in groups.items():
            rows = np.empty((join_rows + 2, source.shape[1]))
            rows[join_rows:] = source[:2]
            start = current_command[name]
            end = source[0]
            v0 = self._nominal_velocity.get(name, command_velocity[name])
            v1 = (rows[join_rows + 1] - end) / dt
            rows[:join_rows] = (
                start
                + weight[:, None] * (end - start)
                + duration * (u * (1 - u) ** 2)[:, None] * v0
                + duration * (u**2 * (u - 1))[:, None] * v1
            )
            # A connector must not synthesize a gripper reversal or click.
            rows[:join_rows, -1] = start[-1] + weight * (end[-1] - start[-1])
            velocity = np.diff(rows[: join_rows + 2], axis=0) / dt
            acceleration = np.diff(velocity, axis=0, prepend=v0[None, :]) / dt
            safety = self._config["executor"]["command_safety"]
            motion = self._config["executor"].get("motion_limits") or {}
            for key, values in (("max_velocity", velocity), ("max_acceleration", acceleration)):
                limit = (safety.get(key) or {}).get(name)
                arm = (motion.get("arm") or {}).get(key)
                grip = (motion.get("gripper") or {}).get(key)
                if (
                    (limit is not None and np.any(np.abs(values) > np.asarray(limit) + 1e-8))
                    or (arm is not None and np.max(np.abs(values[:, :-1])) > arm + 1e-8)
                    or (grip is not None and np.max(np.abs(values[:, -1])) > grip + 1e-8)
                ):
                    raise ValueError(f"retimed_gap_transition_{key}:{name}")
            closing = (motion.get("gripper") or {}).get("max_closing_velocity")
            if closing is not None and np.min(velocity[:, -1]) < -closing - 1e-8:
                raise ValueError(f"retimed_gap_transition_closing_velocity:{name}")
            connected[name] = rows[:join_rows]
        return connected

    def _gap_prefixes(
        self,
        dense: GroupTrajectory,
        executor_groups: GroupTrajectory | None,
        runtime_dt: int,
        current_command: GroupVector,
        command_velocity: GroupVector,
    ) -> tuple[int, GroupTrajectory, GroupTrajectory]:
        """Find a common bounded connector duration for nominal and executor grids."""
        ceiling = int(self.options["gap_transition_s"] * 1e9 / runtime_dt)
        if ceiling < 2:
            raise ValueError("retimed_gap_transition_insufficient_samples")
        servo_dt = 1e9 / self._config["robot"]["control_hz"]
        steps = min(ceiling, max(2, int(np.ceil(servo_dt / runtime_dt))))
        if not self._config["executor"].get("motion_limits"):
            steps = ceiling
        while True:
            try:
                prefix = self._connect_hold(
                    dense,
                    steps,
                    runtime_dt,
                    current_command,
                    command_velocity,
                )
                executor_prefix = self._connect_hold(
                    executor_groups or {}, steps, runtime_dt, current_command, command_velocity
                )
                self._validate_positions(executor_prefix)
                self._validate_positions(prefix)
                return steps, prefix, executor_prefix
            except ValueError:
                if steps >= ceiling:
                    raise
                steps = min(ceiling, steps * 2)

    def _serial_prefix(
        self, groups: GroupTrajectory, runtime_dt: int, current_command: GroupVector
    ) -> GroupTrajectory:
        """Move from the held reference to row zero, with zero speed at both ends."""
        safety = self._config["executor"]["command_safety"]
        motion = self._config["executor"].get("motion_limits") or {}
        duration = 0.0
        anchors = {}
        for name, rows in groups.items():
            start = current_command[name]
            anchors[name] = start
            delta = rows[0] - start
            if np.any(delta):
                arm_accel = (motion.get("arm") or {}).get("max_acceleration")
                baseline = (
                    self.options["gap_transition_s"]
                    if not arm_accel
                    else 2 / self._config["robot"]["control_hz"]
                )
                duration = max(duration, baseline)
            # For cubic smoothstep, peak speed = 1.5*d/T and peak acceleration = 6*d/T².
            for key in ("max_velocity", "max_acceleration"):
                ratios = [0.0]
                limit = (safety.get(key) or {}).get(name)
                if limit is not None:
                    ratios.append(np.max(np.abs(delta) / limit))
                arm = motion.get("arm") or {}
                if arm.get(key) is not None:
                    ratios.append(np.max(np.abs(delta[:-1])) / arm[key])
                grip = motion.get("gripper") or {}
                if grip.get(key) is not None:
                    ratios.append(abs(delta[-1]) / grip[key])
                if key == "max_velocity" and delta[-1] < 0 and grip.get("max_closing_velocity"):
                    ratios.append(-delta[-1] / grip["max_closing_velocity"])
                ratio = max(ratios)
                duration = max(
                    duration, 1.5 * ratio if key == "max_velocity" else np.sqrt(6 * ratio)
                )
        steps = int(np.ceil(duration * 1e9 / runtime_dt))
        u = np.arange(steps) / max(steps, 1)
        w = u**2 * (3 - 2 * u)
        return {
            name: anchors[name] + w[:, None] * (rows[0] - anchors[name])
            for name, rows in groups.items()
        }

    def _handoff_protection_time(
        self, path: RetimedPath, phase_time: float, now_ns: int, ramp_s: float = 0.0
    ) -> int | None:
        """Map the first remaining gripper protection/ramp to the execution clock."""
        protect_from_ns = None
        if self._config["inference"]["handoff"] == "sigmoid_smooth":
            protect = path.gripper_protected.copy()
            if path.transition_weights is not None:
                protect |= path.transition_weights < 1.0
            upcoming = np.flatnonzero(protect & (path.knots[1:] > phase_time))
            if len(upcoming):
                lead = max(0.0, path.knots[upcoming[0]] - phase_time)
                if ramp_s:
                    lead = np.sqrt(2 * ramp_s * lead) if lead < ramp_s / 2 else lead + ramp_s / 2
                protect_from_ns = now_ns + int(lead * 1e9)
        return protect_from_ns

    def prepare_timed_handoff(
        self,
        *,
        chunk: ActionChunk,
        now_ns: int,
        timeline: ActionTimeline,
        measured: GroupVector,
        current_command: GroupVector,
        command_velocity: GroupVector,
        lead: PositionLead | None = None,
    ) -> ActionChunk:
        path = self._retime_path(chunk)
        opt, h, dt = self.options, chunk.horizon_steps, chunk.dt_ns / 1e9
        knots = path.knots
        elapsed = max(0, (now_ns - chunk.observation_time_ns) / 1e9)
        serial_restart = chunk.request_seq == self._serial_request_seq
        if serial_restart:
            phase, matched, match_info = 0.0, False, {"serial_restart": True}
        else:
            phase, matched, match_info = self._match_progress(
                chunk,
                path,
                now_ns,
                elapsed,
                timeline,
                measured,
                current_command,
            )
        phase_time = float(np.interp(phase, np.arange(h), knots))
        remaining = knots[-1] - phase_time
        recovery = match_info.get("gap_recovery", False)
        if not serial_restart and remaining < opt["min_future_s"]:
            raise ValueError("retimed_handoff_insufficient_future")
        # Round the surviving endpoint up to the model playback grid. No second
        # skip is applied. Full-path duration is preserved, removed progress is not
        # stretched back to a full H-step chunk.
        runtime_dt = max(1, chunk.dt_ns // opt["runtime_substeps"])
        ramp_s = opt["gap_transition_s"] if serial_restart else 0.0

        def playback_time(seconds: FloatArray) -> FloatArray:
            if not ramp_s:
                return seconds
            # Integrate a linear speed ramp from rest to the normal retimed speed.
            return np.minimum(seconds, ramp_s) ** 2 / (2 * ramp_s) + np.maximum(
                0.0, seconds - ramp_s
            )

        # Include the final source target even when commit falls between playback ticks.
        path_duration = remaining + ramp_s / 2 + (runtime_dt * 1e-9 if serial_restart else 0.0)
        count = int(np.ceil((elapsed + path_duration) / dt)) + 1
        end_ns = chunk.observation_time_ns + (count - 1) * chunk.dt_ns
        # Reserve one playback interval for endpoint rounding after the prefix is sized.
        dense_count = (
            end_ns - now_ns + (chunk.dt_ns if recovery or serial_restart else 0)
        ) // runtime_dt + 1
        path_times = playback_time(np.arange(dense_count) * runtime_dt / 1e9)
        join_ns = 0
        source_phase = np.interp(phase_time + path_times, knots, np.arange(h))
        solved = chunk.runtime_trajectory
        if solved is not None:
            positions = (phase_time + path_times) * 1e9 / solved.dt_ns
            dense = {
                name: interpolate_rows(rows, positions) for name, rows in solved.groups.items()
            }
        else:
            dense = {
                name: interpolate_rows(rows, source_phase) for name, rows in chunk.groups.items()
            }
            if lead is not None:
                # Differentiate the whole retimed joint path, including the discarded prefix.
                times = np.arange(int(np.ceil(knots[-1] * 1e9 / runtime_dt)) + 1) * runtime_dt / 1e9
                phase_grid = np.interp(times, knots, np.arange(h))
                solved = RuntimeTrajectory(
                    chunk.observation_time_ns,
                    runtime_dt,
                    {
                        name: interpolate_rows(rows, phase_grid)
                        for name, rows in chunk.groups.items()
                    },
                )
                positions = (phase_time + path_times) * 1e9 / runtime_dt
        self._validate_positions(dense)
        executor_groups = None
        lead_metadata = {}
        if lead is not None:
            assert solved is not None
            lead_metadata["position_lead_dt_ns"] = solved.dt_ns
            executor_groups = lead.shape(
                solved.groups,
                solved.dt_ns,
                reference=dense,
                positions=positions,
            )
        if recovery or serial_restart:
            if serial_restart:
                if executor_groups:
                    # Introduce lead as playback gains speed; the two row-zero targets coincide.
                    speed = np.minimum(1.0, np.arange(dense_count) * runtime_dt * 1e-9 / ramp_s)
                    for name, rows in executor_groups.items():
                        rows[:] = dense[name] + speed[:, None] * (rows - dense[name])
                prefix = self._serial_prefix(dense, runtime_dt, current_command)
                steps = len(next(iter(prefix.values())))
                executor_prefix = prefix
            else:
                steps, prefix, executor_prefix = self._gap_prefixes(
                    dense,
                    executor_groups,
                    runtime_dt,
                    current_command,
                    command_velocity,
                )
            join_ns = steps * runtime_dt
            count = int(np.ceil((elapsed + path_duration + join_ns * 1e-9) / dt)) + 1
            end_ns = chunk.observation_time_ns + (count - 1) * chunk.dt_ns
            n = (end_ns - now_ns) // runtime_dt + 1
            dense = {
                name: np.vstack((prefix[name], rows[: n - steps])) for name, rows in dense.items()
            }
            if executor_groups:
                assert lead is not None
                executor_groups = {
                    name: np.vstack((executor_prefix[name], rows[: n - steps]))
                    for name, rows in executor_groups.items()
                }
                self._validate_positions(executor_groups)
                # Endpoint velocity matching can overshoot a bounded lead even
                # with both endpoint offsets inside the cap. Reject that join.
                if any(
                    np.any(np.abs(rows[:steps] - prefix[name]) > lead.cap + 1e-12)
                    for name, rows in executor_groups.items()
                ):
                    raise ValueError("retimed_gap_transition_position_lead")
            self._validate_positions(dense)
        available = (end_ns - now_ns) / 1e9
        # Canonical execution rows mirror the dense executable path, rather than
        # retaining stale pre-retiming rows for the next RTC request.
        times = chunk.observation_time_ns + np.arange(count, dtype=np.int64) * chunk.dt_ns
        groups = {
            name: interpolate_rows(rows, (times - now_ns) / runtime_dt)
            for name, rows in dense.items()
        }
        mapping = np.interp(
            phase_time + playback_time(np.maximum(0, (times - now_ns - join_ns) / 1e9)),
            knots,
            np.arange(h),
        )
        protect_from_ns = self._handoff_protection_time(
            path,
            phase_time,
            now_ns + join_ns,
            ramp_s,
        )
        metadata = {
            **chunk.metadata,
            **lead_metadata,
            "rtc_retime": {
                "schema": "rtc-retime-v2",
                "strength": opt["strength"],
                "base_playback_hz": 1 / dt,
                "gripper_protection": opt["gripper_protection"],
                "gripper_protected_intervals": np.flatnonzero(path.gripper_protected).tolist(),
                "gripper_protect_before_steps": opt["gripper_protect_before_steps"],
                "gripper_transition_steps": opt["gripper_transition_steps"],
                "gripper_transition_weights": (
                    path.transition_weights.tolist()
                    if path.transition_weights is not None
                    else None
                ),
                "native_speed_ratio": float(self._config["policy"]["action_dt_s"] / dt),
                "source_knots_s": knots.tolist(),
                "source_phase_at_execution_rows": mapping.tolist(),
                "matched_source_phase": phase,
                "matched": matched,
                "protected_prefix_steps": path.prefix,
                "original_horizon": h,
                "execution_horizon": count,
                "gap_transition_s": join_ns * 1e-9,
                "startup_speed_ramp_s": ramp_s,
                "match_progress": opt["match_progress"],
                "handoff": self._config["inference"]["handoff"],
                "handoff_protect_from_ns": protect_from_ns,
                "handoff_time_ns": now_ns,
                "remaining_s": available,
                **match_info,
            },
        }
        return replace(
            chunk,
            groups=groups,
            runtime_trajectory=RuntimeTrajectory(now_ns, runtime_dt, dense, executor_groups),
            handoff_protect_from_ns=protect_from_ns,
            metadata=metadata,
        )

    def on_plan_accepted(
        self, *, chunk: ActionChunk, result: CommitResult, response: InferenceResponse, now_ns: int
    ) -> dict[str, object]:
        events = super().on_plan_accepted(
            chunk=chunk, result=result, response=response, now_ns=now_ns
        )
        self._observed.pop(response.request_seq, None)
        serial_restart = response.request_seq == self._serial_request_seq
        if serial_restart:
            # Rows padding observation-to-commit time never executed in this restart.
            trim = result.time_trimmed_steps
            assert self._active_rows is not None
            self._active_rows = self._active_rows[trim:]
            self._active_offset = 0
            events.update(
                rtc_effective_horizon=len(self._active_rows), rtc_executed_steps_at_commit=0
            )
        self._gap_attempt_ns = self._serial_request_seq = None
        return {
            **events,
            "rtc_condition_source": "serial_restart" if serial_restart else "retimed_runtime",
        }
