"""Velocity feedforward on a joint reference. Only the executor sees the offset."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import lfilter

from manimux.types import ActionChunk, GroupTrajectory, RuntimeTrajectory

if TYPE_CHECKING:
    from manimux.kinematics.robot import RobotKinematics
    from manimux.runtime.safety import SafetyGuard


def position_lead_parameters(
    *,
    enabled: bool = False,
    lead_ms: float | None = None,
    velocity_filter_tau_ms: float | None = None,
    max_offset_deg: float | None = None,
    **unknown: object,
) -> dict[str, Any]:
    if unknown or type(enabled) is not bool:
        raise ValueError(f"Invalid executor.position_lead settings: {sorted(unknown)}")
    settings = dict(
        lead_ms=lead_ms,
        velocity_filter_tau_ms=velocity_filter_tau_ms,
        max_offset_deg=max_offset_deg,
    )
    for key, value in settings.items():
        if value is None and not enabled:
            continue
        if (
            value is None
            or type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"position_lead.{key} requires a finite nonnegative number")
    if enabled and max_offset_deg == 0:
        raise ValueError("position_lead.max_offset_deg must be positive")
    return dict(enabled=enabled, **settings)


def build_position_lead(
    config: dict[str, Any], kinematics: RobotKinematics | None, safety: SafetyGuard
) -> PositionLead | None:
    options = config["executor"].get("position_lead")
    if not options or not options["enabled"]:
        return None
    layouts = config["robot"]["group_layouts"]
    for name, layout in layouts.items():
        model = getattr(kinematics, "models", {}).get(name)
        arm = layout["arm_dofs"]
        coordinates = getattr(model, "coordinates", ())[:arm]
        if len(coordinates) != arm or any(c.unit != "rad" for c in coordinates):
            raise ValueError(f"position_lead requires known radian arm coordinates for {name}")
    # Intersect the authored bounds with the resolved device limits. A tolerance
    # for rejecting noisy feedback must never enlarge the feedforward range.
    limits = safety.execution_limits()
    profile = config["executor"]["command_safety"]
    for key, intersect in (("position_lower", np.maximum), ("position_upper", np.minimum)):
        for name, values in profile[key].items():
            limits[key][name] = intersect(values, limits[key][name])
    return PositionLead(options, layouts, limits)


class PositionLead:
    """Apply a bounded position offset to arm joints on the source trajectory clock."""

    def __init__(
        self, options: dict[str, Any], layouts: dict[str, dict[str, int]], limits: dict[str, Any]
    ) -> None:
        self.lead_s = options["lead_ms"] * 1e-3
        self.tau_ns = options["velocity_filter_tau_ms"] * 1e6
        self.cap = math.radians(options["max_offset_deg"])
        self.arm_dofs = {key: value["arm_dofs"] for key, value in layouts.items()}
        self.bounds = {}
        absolute = limits.get("position_limit_abs")
        for name, arm in self.arm_dofs.items():
            lower = (limits.get("position_lower") or {}).get(name)
            upper = (limits.get("position_upper") or {}).get(name)
            if lower is None or upper is None:
                raise ValueError(f"position_lead requires joint bounds for {name}")
            lo, hi = np.asarray(lower[:arm]), np.asarray(upper[:arm])
            if absolute is not None:
                lo, hi = np.maximum(lo, -absolute), np.minimum(hi, absolute)
            if not (np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo <= hi)):
                raise ValueError(f"Invalid position_lead bounds for {name}")
            self.bounds[name] = lo, hi

    def shape(
        self,
        source: GroupTrajectory,
        dt_ns: int,
        *,
        reference: GroupTrajectory | None = None,
        positions: ArrayLike | None = None,
    ) -> GroupTrajectory:
        """Differentiate within one original solve. Sample offsets after phase selection."""
        if dt_ns <= 0 or set(source) != set(self.arm_dofs):
            raise ValueError("Invalid joint lead grid")
        if reference is None:
            reference = source
        if positions is None:
            positions = np.arange(len(next(iter(source.values()))))
        index = np.floor(positions).astype(int)
        result = {}
        for name, arm in self.arm_dofs.items():
            rows = source[name]
            velocity = np.diff(rows[:, :arm], axis=0) / (dt_ns * 1e-9)
            if self.tau_ns and len(velocity):
                # Initial rest on each independent solve, including its trimmed prefix.
                alpha = -math.expm1(-dt_ns / self.tau_ns)
                velocity = lfilter([alpha], [1.0, alpha - 1.0], velocity, axis=0)
            if not np.isfinite(velocity).all():
                raise ValueError(f"Non-finite reference velocity for {name}")
            target = reference[name].copy()
            nominal = target[:, :arm]
            lo, hi = self.bounds[name]
            if not np.isfinite(target).all() or np.any(nominal < lo) or np.any(nominal > hi):
                raise ValueError(f"Invalid nominal position for lead on {name}")
            moving = (index >= 0) & (index < len(velocity))
            offset = np.clip(self.lead_s * velocity[index[moving]], -self.cap, self.cap)
            # Leave terminal holds and every tool coordinate unchanged.
            nominal[moving] = np.clip(nominal[moving] + offset, lo, hi)
            result[name] = target
        return result

    def prepare(self, chunk: ActionChunk) -> ActionChunk:
        """Complete ordinary joint chunks can use either a dense or a native grid."""
        if chunk.action_space != "joint_position" or chunk.hold_from_step or chunk.handoff:
            raise ValueError("position_lead requires complete joint trajectories")
        grid = chunk.runtime_trajectory
        if grid is None:
            grid = RuntimeTrajectory(
                chunk.observation_time_ns + chunk.source_offset_steps * chunk.dt_ns,
                chunk.dt_ns,
                chunk.groups,
            )
        if grid.executor_groups is not None:
            raise ValueError("position_lead already applied")
        shaped = self.shape(grid.groups, grid.dt_ns)
        return replace(
            chunk,
            runtime_trajectory=replace(grid, executor_groups=shaped),
            metadata={
                **chunk.metadata,
                "position_lead_dt_ns": grid.dt_ns,
                "position_lead_native_grid": chunk.runtime_trajectory is None,
            },
        )
