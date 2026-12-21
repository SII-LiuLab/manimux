from __future__ import annotations

import copy
import math
from collections import deque

import numpy as np

from manimux.runtime.executors.gripper import GripperController
from manimux.runtime.executors.limits import (
    ScalarLimits,
    bounded_step,
    decelerate_velocity,
    limit_step,
    tracking_step,
)
from manimux.types import (
    ActionHorizon,
    GroupVector,
    RobotCommand,
    RobotState,
    copy_group_vector,
)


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
        self._grippers = GripperController(
            config["gripper"], config["release_guard"], config["grasp_guard"],
        )
        self.braking_tracking = config["tracking_mode"] == "braking"
        self._previous: GroupVector | None = None
        self._previous_velocity: GroupVector | None = None
        self._rc = rc

    @property
    def uses_close_latch(self) -> bool:
        return self._grippers.uses_close_latch

    @property
    def uses_continuous_gripper(self) -> bool:
        return self._grippers.uses_continuous_gripper

    @property
    def gripper_diagnostics(self) -> dict[str, dict[str, object]]:
        return self._grippers.diagnostics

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
            for name, index in self._grippers.settings["group_indices"].items():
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
        self._command_history = deque(
            [(state.monotonic_ns, copy_group_vector(state.groups))], maxlen=32
        )
        self._previous = copy_group_vector(state.groups)
        self._previous_velocity = {
            name: np.zeros_like(value) for name, value in state.groups.items()
        }
        self._grippers.reset(state, preserve_gripper_latch=preserve_gripper_latch)

    def _bound_commands(
        self, output: GroupVector, velocities: GroupVector, *, preview: bool = False,
    ) -> None:
        """Apply resolved safety limits after shaping, before advancing history."""
        shared = self._command_limits
        for name, lower in shared.get("position_lower", {}).items():
            count = len(output[name])
            speed = self._limits.velocity_bound(self._dt_s)
            vmax = np.full(count, np.inf if speed is None else speed)
            amax = np.full(count, self._limits.max_acceleration or np.inf)
            if self._grippers.settings is not None and name in self._grippers.settings["group_indices"]:
                index = self._grippers.settings["group_indices"][name]
                vmax[index] = self._grippers.settings["max_velocity"] or np.inf
                amax[index] = self._grippers.settings["max_acceleration"] or np.inf
            vmax = np.minimum(vmax, shared.get("max_velocity", {}).get(name, np.inf))
            amax = np.minimum(amax, shared.get("max_acceleration", {}).get(name, np.inf))
            output[name], velocities[name] = bounded_step(
                output[name], self._previous[name], self._previous_velocity[name],
                dt_s=self._dt_s,
                lower=np.asarray(lower), upper=np.asarray(shared["position_upper"][name]),
                max_velocity=vmax, max_acceleration=amax, group=name,
            )
            if preview:
                continue
            diagnostics = self.gripper_diagnostics.get(name, {})
            if "command_aperture" in diagnostics:
                index = self._grippers.settings["group_indices"][name]
                diagnostics["command_aperture"] = float(output[name][index])

    def predict_commands(self, *, timeline, origin_ns, dt_ns, steps, group_order, now_ns):
        """Forecast held-plan commands without mutating the live filter.

        Uses recent issued commands before the forecast origin and the same
        nominal control cadence/step implementation afterwards. Feedback-driven
        gripper guards cannot be forecast and are explicitly unsupported.
        """
        if not self._grippers.supports_prediction:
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
        reference = self._grippers.reference(
            now_ns, state, reference,
            previous=self._previous, previous_velocity=self._previous_velocity,
        )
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
                limits = self._grippers.arm_limits(name, self._limits, self._previous)
                group_output, group_velocity = tracking_step(
                    {name: target[name]},
                    {name: target_velocity[name]},
                    {name: self._previous[name]},
                    {name: self._previous_velocity[name]},
                    dt_s=self._dt_s,
                    position_gain=self._alpha / self._dt_s,
                    limits=limits,
                    gripper_indices=self._grippers.settings["group_indices"] if self._grippers.settings else None,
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
                gripper_indices=self._grippers.settings["group_indices"] if self._grippers.settings else None,
            )
        for name in reference.hold_groups:
            velocity = self._previous_velocity[name]
            velocities[name] = decelerate_velocity(
                velocity,
                self._limits.max_acceleration,
                self._dt_s,
                mode=self._limits.mode,
                independent_index=(
                    self._grippers.settings["group_indices"].get(name) if self._grippers.settings else None
                ),
            )
            output[name] = self._previous[name] + velocities[name] * self._dt_s
        # Shared limits are coordinate-wise. Preview arm coordinates from the same
        # command history, then apply all bounds once the gripper goal is known.
        arm_command = output
        if self._command_limits and self._grippers.needs_arm_command:
            arm_command = dict(output)
            self._bound_commands(arm_command, {}, preview=True)
        self._grippers.shape(
            now_ns, reference, output, velocities,
            arm_command=arm_command, measured=state.groups,
            previous_groups=self._previous,
            previous_velocity_groups=self._previous_velocity, dt_s=self._dt_s,
        )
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
    if mode == "close_latch":
        discrete_fields.update({
            "stationary_release_dwell_s", "stationary_release_max_speed_rad_s",
            "stale_open_hold_s", "plunge_close_sync_tol_rad",
            "plunge_close_sync_source", "plunge_close_max_hold_s",
        })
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
        invalid = set(options) - common_fields - discrete_fields
        if invalid:
            raise ValueError(f"{mode} gripper mode does not accept {sorted(invalid)}")
        values = {
            **common,
            "close_threshold": 0.35,
            "open_threshold": 0.85,
            "min_closed_s": 0.0,
            "open_confirm_s": 0.0,
            "closed_value": 0.0,
            "open_value": 1.0,
            **{key: options[key] for key in discrete_fields if key in options},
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
        if mode == "close_latch" and (
            not values["closed_value"]
            < values["close_threshold"]
            < values["open_threshold"]
            <= values["open_value"]
        ):
            raise ValueError(
                "close_latch requires closed_value < close_threshold < open_threshold <= open_value"
            )
    if mode == "close_latch":
        if values.get("plunge_close_sync_source", "command") not in ("command", "measured"):
            raise ValueError("plunge_close_sync_source must be command or measured")
        if values.get("plunge_close_sync_tol_rad") is None and (
            "plunge_close_sync_source" in values or "plunge_close_max_hold_s" in values
        ):
            raise ValueError("close sync options require plunge_close_sync_tol_rad")
        if values.get("plunge_close_sync_tol_rad") is not None:
            values.setdefault("plunge_close_sync_source", "command")
            values.setdefault("plunge_close_max_hold_s", 0.54)
        for key in (
            "stationary_release_dwell_s", "stationary_release_max_speed_rad_s",
            "stale_open_hold_s", "plunge_close_sync_tol_rad", "plunge_close_max_hold_s",
        ):
            if key not in values:
                continue
            value = values[key]
            if value is None and key in ("plunge_close_sync_tol_rad", "plunge_close_max_hold_s"):
                continue
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"close_latch {key} must be finite and non-negative")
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
