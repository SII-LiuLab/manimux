"""Robot scene and trajectory overlays, independent of rollout controls."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from manimux.types import FloatArray, UInt8Array

from ..robot_view import RobotGroup, RobotView
from ..scene import build_scene

MAX_PLAN_HISTORY = 16
_TRAJECTORY_COLOR_STOPS = np.asarray(
    [(67, 20, 133), (101, 31, 183), (139, 52, 230), (177, 92, 255), (210, 150, 255)],
    dtype=np.float64,
)


def _trajectory_colors(point_count: int) -> UInt8Array:
    """Return deep-to-light purple from the current pose into the future."""

    if point_count <= 0:
        return np.empty((0, 3), dtype=np.uint8)
    progress = np.linspace(0.0, 1.0, point_count)
    stop_positions = np.linspace(0.0, 1.0, len(_TRAJECTORY_COLOR_STOPS))
    return np.stack(
        [
            np.interp(progress, stop_positions, _TRAJECTORY_COLOR_STOPS[:, channel])
            for channel in range(3)
        ],
        axis=1,
    ).astype(np.uint8)


@dataclass(frozen=True, slots=True)
class PreparedPlan:
    actions: dict[str, FloatArray]
    points: dict[str, FloatArray]
    start_index: int
    action_space: str

    @property
    def horizon(self) -> int:
        return len(next(iter(self.actions.values())))


class TrajectoryOverlay:
    """Own scene handles, plan history, measured trails and discarded previews."""

    def __init__(self, server: Any, robot: RobotView) -> None:
        self.enabled = True
        self._controls_visible = False
        self._frames = {}
        self.server = server
        self.robot = robot
        self.tails: dict[str, deque[FloatArray]] = {
            group.name: deque(maxlen=300) for group in self.robot.groups
        }
        self.robot_handles: dict[str, Any] = {}
        self.plan_actions: dict[str, FloatArray] = {}
        self._plan_points: dict[str, FloatArray] = {}
        self._plan_cursor: int | None = None
        self.last_joint_positions: dict[str, FloatArray] = {}
        self.plan_chunk_id: int | None = None
        self.plan_start_index = 0
        self.plan_history_serial = 0
        self.show_plan_history = False
        self.current_plan_handles: dict[str, list[Any]] = {
            group.name: [] for group in self.robot.groups
        }
        self.plan_history_handles: dict[str, deque[Any]] = {
            group.name: deque() for group in self.robot.groups
        }
        self._warmup_preview_handles: list[Any] = []
        self._warmup_preview_chunk_id: int | None = None

    @staticmethod
    def _root(group: RobotGroup) -> str:
        return f"/robot/{group.name}"

    def build_scene(self) -> None:
        self.robot_handles = build_scene(self.server, self.robot, replay=False)

    def build_controls(self) -> None:
        self.overlay_folder = self.server.gui.add_folder("Overlay controls", expand_by_default=False)
        with self.overlay_folder:
            self.show_plan = self.server.gui.add_checkbox("Predicted EE trajectory", True)
            self.show_tail = self.server.gui.add_checkbox("Achieved EE trail", True)
            self.show_frames = self.server.gui.add_checkbox("EE coordinate frames", True)
            self.show_history_btn = self.server.gui.add_button("Show trajectory history", color="gray")
            self.hide_history_btn = self.server.gui.add_button("Current trajectory only", color="blue", visible=False)
            self.clear_history_btn = self.server.gui.add_button("Clear trajectory history")
            self.clear_btn = self.server.gui.add_button("Clear trails")

        @self.clear_btn.on_click
        def _clear(_event: Any) -> None:
            self.clear_tails()

        @self.show_history_btn.on_click
        def _show_history(_event: Any) -> None:
            self.show_plan_history = True
            self.show_history_btn.visible = False
            self.hide_history_btn.visible = True
            self.refresh_visibility()

        @self.hide_history_btn.on_click
        def _hide_history(_event: Any) -> None:
            self.show_plan_history = False
            self.show_history_btn.visible = True
            self.hide_history_btn.visible = False
            self.refresh_visibility()

        @self.clear_history_btn.on_click
        def _clear_history(_event: Any) -> None:
            self.clear_plan_history()

        @self.show_plan.on_update
        def _show_plan(_event: Any) -> None:
            self.refresh_visibility()

    @property
    def has_warmup_preview(self) -> bool:
        return bool(self._warmup_preview_handles)

    def set_enabled(self, enabled: bool) -> None:
        if enabled != self.enabled:
            self.enabled = enabled
            for frame in self._frames.values():
                frame.visible = enabled and bool(self.show_frames.value)
            self.reset_plan()
            self.clear_tails()
            self.overlay_folder.visible = enabled and self._controls_visible

    def set_controls_visible(self, visible: bool) -> None:
        self._controls_visible = visible
        self.overlay_folder.visible = visible and self.enabled

    def clear_warmup_plan(self) -> None:
        for handle in self._warmup_preview_handles:
            handle.remove()
        self._warmup_preview_handles.clear()
        self._warmup_preview_chunk_id = None

    def prepare_plan(self, message: dict[str, Any]) -> PreparedPlan:
        action_space = str(message.get("action_space", "joint_position"))
        pose_plan = action_space == "absolute_tcp_pose"
        if pose_plan:
            from manimux.policy_adapter.pose_output import validate_pose_rows
            grouped_actions = {name: validate_pose_rows(rows) for name, rows in message["groups"].items()}
            if set(grouped_actions) != {g.name for g in self.robot.groups}:
                raise ValueError("Pose plan groups do not match the robot")
        elif action_space == "joint_position":
            grouped_actions = self.robot.validate_groups(message.get("groups"), sequence=True)
        else:
            raise ValueError(f"Unsupported plan space: {action_space}")
        start_index = int(message.get("start_index", 0))
        if not 0 <= start_index <= len(next(iter(grouped_actions.values()))):
            raise ValueError("plan start_index is outside the action horizon")
        points = {
            name: rows[:, :3].copy() if pose_plan else self.robot.positions(name, rows)
            for name, rows in grouped_actions.items()
        } if self.enabled else {}
        metadata = dict(message.get("metadata") or {})
        gripper_by_group = ({} if pose_plan else self.robot.gripper_closed_steps_by_group(
            grouped_actions,
            previous_positions=self.last_joint_positions,
        ))
        metadata["gripper_closed_steps_by_group"] = {
            group_name: flags.tolist() for group_name, flags in gripper_by_group.items()
        }
        message["metadata"] = metadata
        return PreparedPlan(grouped_actions, points, start_index, action_space)

    def accept_plan(self, message: dict[str, Any], plan: PreparedPlan) -> None:
        chunk_id = int(message.get("chunk_id", 0))
        if self.plan_chunk_id is not None and chunk_id != self.plan_chunk_id:
            self._archive_current_plan()
        self.plan_actions = plan.actions
        self._plan_points = plan.points
        self.plan_chunk_id = chunk_id
        self.plan_start_index = plan.start_index
        self._draw_from(plan.start_index)

    def _draw_from(self, index: int) -> None:
        for group in self.robot.groups:
            points = self._plan_points.get(group.name)
            self._draw_plan(group, points=points[index:] if points is not None else None)
        self._plan_cursor = index

    def update_warmup_plan(self, message: dict[str, Any], plan: PreparedPlan) -> None:
        """Render one discarded inference without touching formal or measured motion."""

        metadata = message["metadata"]
        chunk_id = int(message["chunk_id"])
        if chunk_id >= 0:
            raise ValueError("Warmup preview requires a negative chunk_id")
        if self._warmup_preview_chunk_id is not None and chunk_id >= self._warmup_preview_chunk_id:
            return
        self.clear_warmup_plan()
        self._warmup_preview_chunk_id = chunk_id
        visible = bool(self.show_plan.value)
        color = (14, 165, 233)
        branch = str(metadata.get("warmup_branch", "ordinary"))
        for group in self.robot.groups:
            points = plan.points.get(group.name)
            if points is None or len(points) <= plan.start_index:
                continue
            points = points[plan.start_index:]
            # FK stays local to the group root, just like the formal plan overlay.
            root = f"{self._root(group)}/warmup_preview"
            if len(points) > 1:
                segments = np.stack((points[:-1], points[1:]), axis=1)
                self._warmup_preview_handles.append(self.server.scene.add_line_segments(
                    f"{root}/path", segments,
                    np.broadcast_to(np.asarray(color, dtype=np.uint8), segments.shape).copy(),
                    line_width=7, visible=visible,
                ))
            self._warmup_preview_handles.append(self.server.scene.add_icosphere(
                f"{root}/end", radius=0.012, color=color,
                position=points[-1], visible=visible,
            ))
            self._warmup_preview_handles.append(self.server.scene.add_label(
                f"{root}/label", f"Warmup preview · {branch} · no execution",
                position=points[-1] + np.asarray((0.0, 0.0, 0.04)), visible=visible,
            ))

    def _draw_plan(self, group: RobotGroup, *, points: FloatArray | None) -> None:
        root = f"{self._root(group)}/predicted_ee"
        if points is None or len(points) < 2:
            for handle in self.current_plan_handles[group.name]:
                handle.visible = False
            self.current_plan_handles[group.name] = []
            return
        # This line lives below the group root, which already carries the arm's
        # base_position. Keep FK output in that local frame to avoid applying
        # the left/right base offset twice.
        segments = np.stack((points[:-1], points[1:]), axis=1)
        point_colors = _trajectory_colors(len(points))
        segment_colors = np.stack((point_colors[:-1], point_colors[1:]), axis=1)
        visible = bool(self.show_plan.value)
        path = self.server.scene.add_line_segments(
            f"{root}/path",
            segments,
            segment_colors,
            line_width=10,
            visible=visible,
        )
        start = self.server.scene.add_icosphere(
            f"{root}/start",
            radius=0.012,
            color=cast(tuple[int, int, int], tuple(int(value) for value in point_colors[0])),
            position=points[0],
            visible=visible,
        )
        end = self.server.scene.add_icosphere(
            f"{root}/end",
            radius=0.015,
            color=cast(tuple[int, int, int], tuple(int(value) for value in point_colors[-1])),
            position=points[-1],
            visible=visible,
        )
        self.current_plan_handles[group.name] = [path, start, end]

    def _archive_current_plan(self) -> None:
        """Keep the previous activated chunk as a dim trajectory overlay."""

        self.plan_history_serial += 1
        for group in self.robot.groups:
            points = self._plan_points.get(group.name)
            if points is None or len(points) - self.plan_start_index < 2:
                continue
            points = points[self.plan_start_index:]
            point_colors = _trajectory_colors(len(points)).astype(np.float64)
            muted_colors = (0.55 * point_colors + 0.45 * 190.0).astype(np.uint8)
            history_colors = np.stack((muted_colors[:-1], muted_colors[1:]), axis=1)
            handle = self.server.scene.add_line_segments(
                f"{self._root(group)}/predicted_history/{self.plan_history_serial}",
                np.stack((points[:-1], points[1:]), axis=1),
                history_colors,
                line_width=3.5,
                visible=bool(self.show_plan.value) and self.show_plan_history,
            )
            history = self.plan_history_handles[group.name]
            history.append(handle)
            while len(history) > MAX_PLAN_HISTORY:
                history.popleft().remove()

    def clear_plan_history(self) -> None:
        for history in self.plan_history_handles.values():
            while history:
                history.popleft().remove()

    def refresh_visibility(self) -> None:
        show_current = bool(self.show_plan.value)
        for handles in self.current_plan_handles.values():
            for handle in handles:
                handle.visible = show_current
        for handle in self._warmup_preview_handles:
            handle.visible = show_current
        show_history = show_current and self.show_plan_history
        for history in self.plan_history_handles.values():
            for handle in history:
                handle.visible = show_history

    def reset_plan(self) -> None:
        self.clear_warmup_plan()
        for handles in self.current_plan_handles.values():
            for handle in handles:
                handle.visible = False
        self.current_plan_handles = {group.name: [] for group in self.robot.groups}
        self.clear_plan_history()
        self.plan_actions = {}
        self._plan_points = {}
        self._plan_cursor = None
        self.plan_chunk_id = None
        self.plan_start_index = 0

    def clear_tails(self) -> None:
        for group in self.robot.groups:
            self.tails[group.name].clear()
            self._draw_tail(group, np.empty((0, 3)))

    def observe(self, grouped_positions: dict[str, FloatArray]) -> None:
        self.last_joint_positions = {
            name: np.asarray(q, dtype=np.float64).copy()
            for name, q in grouped_positions.items()
        }

    def update_state(self, message: dict[str, Any], grouped_positions: dict[str, FloatArray]) -> None:
        active_chunk_id = message.get("active_chunk_id")
        action_index = int(message.get("chunk_index", 0))
        if (
            active_chunk_id is not None
            and self.plan_chunk_id is not None
            and int(active_chunk_id) == self.plan_chunk_id
            and action_index != self._plan_cursor
        ):
            self._draw_from(action_index)
        for group_name, configuration in grouped_positions.items():
            self._update_group(self.robot.group(group_name), configuration)

    def _update_group(self, group: RobotGroup, configuration: FloatArray) -> None:
        robot_handle = self.robot_handles.get(group.name)
        if robot_handle is not None:
            robot_handle.update_cfg(self.robot.visual_configuration(group.name, configuration))
        if not self.enabled:
            return
        transform = self.robot.pose(group.name, configuration)
        # current_ee is also a child of the translated group root.
        position = transform[:3, 3]
        from scipy.spatial.transform import Rotation

        xyzw = Rotation.from_matrix(transform[:3, :3]).as_quat()
        self._frames[group.name] = self.server.scene.add_frame(
            f"{self._root(group)}/current_ee",
            axes_length=0.08,
            axes_radius=0.004,
            position=position,
            wxyz=(xyzw[3], *xyzw[:3]),
            visible=bool(self.show_frames.value),
        )
        self.tails[group.name].append(position)
        self._draw_tail(group, np.asarray(self.tails[group.name]))

    def _draw_tail(self, group: RobotGroup, points: FloatArray) -> None:
        name = f"{self._root(group)}/achieved_tail"
        if len(points) < 2:
            self.server.scene.add_line_segments(
                name,
                np.empty((0, 2, 3)),
                group.trail_color,
                visible=False,
            )
            return
        self.server.scene.add_line_segments(
            name,
            np.stack((points[:-1], points[1:]), axis=1),
            group.trail_color,
            line_width=3,
            visible=bool(self.show_tail.value),
        )
