"""Stationary release-dwell and post-release hold helpers for short-memory policies."""

from __future__ import annotations

import math


def advance_stationary_dwell(
    *,
    arm_closed: bool,
    open_intent: bool,
    arm_speed_rad_s: float,
    dt_s: float,
    dwell_s: float,
    current_dwell_s: float,
    max_arm_speed_rad_s: float = 0.25,
) -> tuple[bool, float]:
    """Gate gripper opening on stationary arm dwell so objects are not dropped in flight.

    Returns ``(release_ready, next_dwell_s)``. When ``arm_closed`` is True and
    ``open_intent`` is requested, dwell time accumulates only while
    ``arm_speed_rad_s <= max_arm_speed_rad_s``. Exceeding the speed bound or dropping
    open intent resets the accumulator to zero.
    """
    if not math.isfinite(dt_s) or dt_s < 0.0:
        raise ValueError("dt_s must be finite and non-negative")
    if not math.isfinite(dwell_s) or dwell_s < 0.0:
        raise ValueError("dwell_s must be finite and non-negative")
    if not math.isfinite(max_arm_speed_rad_s) or max_arm_speed_rad_s < 0.0:
        raise ValueError("max_arm_speed_rad_s must be finite and non-negative")
    if not arm_closed or dwell_s == 0.0:
        return open_intent, 0.0
    if not open_intent or arm_speed_rad_s > max_arm_speed_rad_s:
        return False, 0.0
    next_dwell_s = max(0.0, current_dwell_s) + dt_s
    if next_dwell_s + 1e-9 >= dwell_s:
        return True, 0.0
    return False, next_dwell_s


def stale_open_hold(
    *,
    plan_observation_ns: int | None,
    last_open_ns: int | None,
    now_ns: int,
    hold_window_ns: int,
) -> bool:
    """Keep a freshly opened gripper open while executing plans captured before release."""
    if hold_window_ns <= 0 or plan_observation_ns is None or last_open_ns is None:
        return False
    if plan_observation_ns > last_open_ns:
        return False
    elapsed_ns = now_ns - last_open_ns
    return 0 <= elapsed_ns <= hold_window_ns
