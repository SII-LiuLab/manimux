"""Compatibility imports for the original RoboGUI module."""

from .panels.trajectory import MAX_PLAN_HISTORY, PreparedPlan, TrajectoryOverlay, _trajectory_colors

__all__ = ["PreparedPlan", "TrajectoryOverlay", "_trajectory_colors", "MAX_PLAN_HISTORY"]
