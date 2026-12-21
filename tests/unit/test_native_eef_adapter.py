"""Unit tests for the model-agnostic NativeEEFPolicyAdapter."""

from __future__ import annotations

import unittest

import numpy as np

from manimux.policy_adapter.native_eef import NativeEEFPolicyAdapter
from manimux.types import ActionContext, InferenceRequest, ObservationSnapshot, RobotState


class NativeEEFPolicyAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.robot = {
            "type": "asyncsim",
            "group_dims": {"left_arm": 8, "right_arm": 8},
            "options": {"command_action_space": "eef_pose", "env_index": 0},
        }
        self.policy = {
            "options": {"action_format": "pose"},
            "adapter": {
                "action_semantics": "absolute_env_relative_xyz_wxyz",
                "camera_map": {
                    "cam_head": "head",
                    "cam_left_wrist": "left_wrist",
                    "cam_right_wrist": "right_wrist",
                },
                "pose_state_stream": "proprio.ee_pose",
                "gripper_state_stream": "proprio.joint_state",
            },
            "action_dt_s": 0.04,
            "horizon_policy_steps": 2,
        }

    def test_validate_rejects_local_kinematics_or_invalid_action_space(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not construct ManiMux kinematics"):
            NativeEEFPolicyAdapter(self.robot, self.policy, kinematics=object())

        bad_robot = {**self.robot, "options": {"command_action_space": "joint_position"}}
        with self.assertRaisesRegex(ValueError, "command_action_space='eef_pose'"):
            NativeEEFPolicyAdapter(bad_robot, self.policy)

    def test_build_observation_and_prepare_request_extract_env_poses(self) -> None:
        adapter = NativeEEFPolicyAdapter(self.robot, self.policy)
        pose_l = [-0.2, -0.1, 0.9, 1.0, 0.0, 0.0, 0.0]
        pose_r = [0.2, -0.1, 0.9, 0.70710678, 0.0, 0.0, 0.70710678]
        snapshot = ObservationSnapshot(
            state=RobotState(
                groups={"left_arm": np.zeros(8), "right_arm": np.zeros(8)},
                monotonic_ns=100,
                sequence=1,
            ),
            frames={
                "head": np.zeros((4, 4, 3), dtype=np.uint8),
                "left_wrist": np.zeros((4, 4, 3), dtype=np.uint8),
                "right_wrist": np.zeros((4, 4, 3), dtype=np.uint8),
            },
            stream_packets={
                "proprio.ee_pose": {
                    "payload": {0: {"left_ee_pose": pose_l, "right_ee_pose": pose_r}}
                },
                "proprio.joint_state": {
                    "payload": {
                        0: {
                            "left_arm_joint_state": [0.1] * 6,
                            "left_ee_joint_state": [0.5],
                            "right_arm_joint_state": [-0.1] * 6,
                            "right_ee_joint_state": [0.8],
                        }
                    }
                },
            },
        )
        obs = adapter.build_observation(snapshot)
        self.assertEqual(obs.state.groups["left_arm"].shape, (7,))
        self.assertAlmostEqual(obs.state.groups["right_arm"][6], 0.8)

        req = adapter.prepare_request(
            InferenceRequest(
                session_id="s1",
                request_seq=1,
                observation_time_ns=100,
                deadline_ns=200,
                observation=obs,
                instruction="insert tubes",
            )
        )
        np.testing.assert_allclose(req.model_state["left_ee_pose"], pose_l)
        np.testing.assert_allclose(req.model_state["right_ee_pose"], pose_r)

    def test_decode_action_clips_grippers_and_respects_allow_short_horizon(self) -> None:
        adapter = NativeEEFPolicyAdapter(self.robot, self.policy)
        row = [0.1, 0.2, 0.8, 1.0, 0.0, 0.0, 0.0, 1.3]
        row2 = [0.1, 0.2, 0.8, 1.0, 0.0, 0.0, 0.0, -0.2]
        raw = {
            "format": "pose",
            "actions": {
                "left_arm": np.array([row, row2]),
                "right_arm": np.array([row2, row]),
            },
        }
        chunk = adapter.decode_action(raw, ActionContext(1, 100, 200))
        self.assertEqual(chunk.action_space, "eef_pose")
        self.assertFalse(chunk.metadata["manimux_ik"])
        np.testing.assert_array_equal(chunk.groups["left_arm"][:, 7], [1.0, 0.0])
        np.testing.assert_array_equal(chunk.groups["right_arm"][:, 7], [0.0, 1.0])

        short_raw = {
            "format": "pose",
            "actions": {
                "left_arm": np.array([row]),
                "right_arm": np.array([row2]),
            },
        }
        with self.assertRaisesRegex(ValueError, "action horizon mismatch"):
            adapter.decode_action(short_raw, ActionContext(2, 100, 200))

        short_policy = {
            **self.policy,
            "adapter": {**self.policy["adapter"], "allow_short_horizon": True},
        }
        short_adapter = NativeEEFPolicyAdapter(self.robot, short_policy)
        short_chunk = short_adapter.decode_action(short_raw, ActionContext(2, 100, 200))
        self.assertEqual(len(short_chunk.groups["left_arm"]), 1)


if __name__ == "__main__":
    unittest.main()
