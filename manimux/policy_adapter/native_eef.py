"""Generic native EEF policy adapter for XPolicyLab pose servers (e.g. VLM CoT, WAM EEF).

Passes environment-relative link poses + gripper openings + RGB cameras to an
XPolicyLab ``action_format: pose`` WebSocket server and returns ``ActionChunk``
targets in ``eef_pose`` space so RoboDojo/AsyncSim executes native IK and
interpolation.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, replace

import numpy as np

from manimux.kinematics.poses import pose_matrix
from manimux.policies.actions import action_groups
from manimux.policies.base import action_interval
from manimux.policy_adapter.base import PolicyAdapter
from manimux.types import ActionChunk, ActionContext, InferenceRequest, RobotState

GROUPS = ("left_arm", "right_arm")
CAMERAS = {"cam_head", "cam_left_wrist", "cam_right_wrist"}
SEMANTICS = "absolute_env_relative_xyz_wxyz"


@dataclass(slots=True)
class NativeEEFInferenceRequest(InferenceRequest):
    model_state: dict | None = None


class NativeEEFPolicyAdapter(PolicyAdapter):
    """Bridge XPolicyLab absolute world/env link-pose chunks to AsyncSim native EEF."""

    supports_multi_inflight = False

    def __init__(self, robot: dict, policy: dict, *, kinematics=None) -> None:
        if kinematics is not None:
            raise ValueError("native EEF passthrough must not construct ManiMux kinematics")
        super().__init__(robot, policy)
        self.validate(robot, policy)
        self._env_index = robot["options"].get("env_index", 0)
        self._allow_short_horizon = bool(policy["adapter"].get("allow_short_horizon", False))

    def validate(self, robot: dict, policy: dict) -> None:
        spec = policy["adapter"]
        identity = (policy.get("expected_backend") or {}).get("model", {})
        if (
            robot["type"] != "asyncsim"
            or robot["group_dims"] != dict.fromkeys(GROUPS, 8)
            or robot["options"].get("command_action_space") != "eef_pose"
            or robot.get("config") is not None
        ):
            raise ValueError(
                "native EEF requires AsyncSim with 8D group_dims, "
                "command_action_space='eef_pose', and no local kinematics config"
            )
        if (
            spec.get("action_semantics") != SEMANTICS
            or set(spec.get("camera_map", {})) != CAMERAS
            or policy["options"].get("action_format") != "pose"
        ):
            raise ValueError(
                "native EEF requires absolute_env_relative_xyz_wxyz semantics, "
                "3 RoboDojo cameras, and action_format='pose'"
            )
        if identity and identity.get("action_horizon") is not None:
            if identity["action_horizon"] != policy["horizon_policy_steps"]:
                raise ValueError(
                    "expected_backend.model.action_horizon must match policy.horizon_policy_steps"
                )

    def _state_packet(self, snapshot, stream: str) -> dict:
        packet = snapshot.stream_packets.get(stream)
        if packet is None:
            raise ValueError(f"native EEF observation lacks {stream}")
        payload = packet["payload"]
        state = payload.get(self._env_index, payload.get(str(self._env_index)))
        if not isinstance(state, dict):
            raise ValueError("native EEF observation lacks the selected environment")
        return state

    def build_observation(self, snapshot):
        spec = self.policy["adapter"]
        if any(name not in snapshot.frames for name in spec["camera_map"].values()):
            raise ValueError("native EEF observation lacks a configured camera")
        joints = self._state_packet(snapshot, spec["gripper_state_stream"])
        poses = self._state_packet(snapshot, spec["pose_state_stream"])
        groups = {}
        for name in GROUPS:
            prefix = name.removesuffix("_arm")
            arm = np.asarray(joints[f"{prefix}_arm_joint_state"], dtype=float)
            gripper = np.asarray(joints[f"{prefix}_ee_joint_state"], dtype=float)
            pose_matrix(poses[f"{prefix}_ee_pose"])
            if (
                arm.shape != (6,)
                or gripper.shape != (1,)
                or not np.isfinite(arm).all()
                or not np.isfinite(gripper).all()
                or not -1e-8 <= gripper[0] <= 1.0 + 1e-8
            ):
                raise ValueError(
                    "native EEF observation requires 6 measured joints and 1 gripper opening in [0, 1]"
                )
            groups[name] = np.r_[arm, np.clip(gripper, 0.0, 1.0)]
        return replace(
            snapshot,
            state=RobotState(groups, snapshot.state.monotonic_ns, snapshot.state.sequence),
        )

    def prepare_request(self, request: InferenceRequest) -> NativeEEFInferenceRequest:
        poses = self._state_packet(
            request.observation, self.policy["adapter"]["pose_state_stream"]
        )
        state = {
            f"{name.removesuffix('_arm')}_ee_pose": np.array(
                poses[f"{name.removesuffix('_arm')}_ee_pose"], dtype=float, copy=True
            )
            for name in GROUPS
        }
        return NativeEEFInferenceRequest(
            session_id=request.session_id,
            request_seq=request.request_seq,
            observation_time_ns=request.observation_time_ns,
            deadline_ns=request.deadline_ns,
            observation=request.observation,
            instruction=request.instruction,
            model_state=state,
        )

    def decode_action(self, raw: object, context: ActionContext) -> ActionChunk:
        groups = action_groups(raw, dict.fromkeys(GROUPS, 8), format="pose")
        horizon = self.policy["horizon_policy_steps"]
        for name, rows in groups.items():
            if len(rows) != horizon and not (
                self._allow_short_horizon and 1 <= len(rows) <= horizon
            ):
                raise ValueError(
                    f"native EEF action horizon mismatch for {name}: expected {horizon}, got {len(rows)}"
                )
            clipped = rows.copy()
            clipped[:, 7] = np.clip(clipped[:, 7], 0.0, 1.0)
            for row in clipped:
                pose_matrix(row[:7])
            groups[name] = clipped
        return ActionChunk(
            plan_id=f"native-eef-{context.request_seq}-{uuid.uuid4().hex[:8]}",
            request_seq=context.request_seq,
            observation_time_ns=context.observation_time_ns,
            created_time_ns=context.created_time_ns,
            action_space="eef_pose",
            dt_ns=round(action_interval(self.policy) * 1e9),
            groups=groups,
            metadata={"native_action_semantics": SEMANTICS, "manimux_ik": False},
        )
