"""WALL public_v2 YAM schema to the shared grouped pose contract.

Source: https://x2robot.com/docs/quantax1pro/v1/model-development/wallx-api/api-usage-instruction
The YAM wire chunk has row zero plus 31 future flange targets at 0.0337 s.
RPY uses extrinsic xyz, i.e. Rz(yaw) @ Ry(pitch) @ Rx(roll).
"""

import io
from collections.abc import Mapping

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from manimux.kinematics.poses import pose_matrix
from manimux.policies.base import action_interval
from manimux.policy_adapter.pose import PoseRequest
from manimux.types import InferenceRequest

SEMANTICS = "absolute_model_flange_xyz_wxyz"
CAMERAS = {"front", "left_wrist", "right_wrist"}


def finite_array(value, shape, field):
    try:
        array = np.asarray(value, dtype=float)
    except (ValueError, TypeError):
        raise ValueError(f"WALL {field}: expected numeric shape {shape}") from None
    if array.shape != shape:
        raise ValueError(f"WALL {field}: expected shape {shape}, got {array.shape}")
    invalid = np.argwhere(~np.isfinite(array))
    if invalid.size:
        raise ValueError(
            f"WALL {field}: non-finite count={len(invalid)}, first_index={invalid[0].tolist()}"
        )
    return array


def aperture(value, shape, field):
    array = finite_array(value, shape, field)
    bad = np.argwhere((array < 0) | (array > 1))
    if bad.size:
        raise ValueError(
            f"WALL {field}: expected [0,1], invalid_count={len(bad)}, "
            f"first_index={bad[0].tolist()}, min={array.min()}, max={array.max()}"
        )
    return array


class WallCodec:
    def __init__(self, config):
        options, adapter = config["options"], config["adapter"]
        if options.get("embodiment") != "yam":
            raise ValueError("WALL integration currently implements the YAM contract only")
        if config["horizon_policy_steps"] != 32 or not np.isclose(
            action_interval(config), 0.0337, rtol=0, atol=1e-10
        ):
            raise ValueError("WALL YAM requires 32 wire rows at action_dt_s=0.0337")
        if adapter.get("action_semantics") != SEMANTICS or adapter.get("pose_frame") != "flange":
            raise ValueError("WALL requires absolute model-frame flange pose semantics")
        self.prefixes = dict(adapter["group_prefixes"])
        self.cameras = dict(adapter["camera_map"])
        if len(self.prefixes) != 2 or set(self.prefixes.values()) != {"left", "right"}:
            raise ValueError("WALL YAM requires distinct left/right arm groups")
        if set(self.cameras) != CAMERAS or len(set(self.cameras.values())) != 3:
            raise ValueError(
                "WALL YAM requires three distinct front/left_wrist/right_wrist cameras"
            )
        self.quality = options.get("jpeg_quality", 85)
        if type(self.quality) is not int or not 1 <= self.quality <= 95:
            raise ValueError("WALL jpeg_quality must be an integer in [1,95]")
        self.history = options.get("use_history", False)
        if type(self.history) is not bool:
            raise ValueError("WALL use_history must be boolean")

    def encode(self, request):
        if (
            type(request) is not PoseRequest
            or type(request.sampling_request) is not InferenceRequest
        ):
            raise ValueError(
                "WALL requires PoseAdapter default sampling; RTC/history conditioning "
                "requests are not implemented"
            )
        if not isinstance(request.instruction, str) or not request.instruction.strip():
            raise ValueError("WALL instruction must be a non-empty string")
        if set(request.observation.state.groups) != set(self.prefixes):
            raise ValueError("WALL observation groups differ from configuration")
        if set(request.model_state) != {f"{side}_ee_pose" for side in self.prefixes.values()}:
            raise ValueError("WALL requires model-frame poses prepared by PoseAdapter")
        state, images = {}, {}
        for group, side in self.prefixes.items():
            q = finite_array(request.observation.state.groups[group], (7,), f"state.{group}")
            grip = aperture(q[-1:], (1,), f"state.{side}_ee.gripper")[0]
            transform = pose_matrix(request.model_state[f"{side}_ee_pose"])
            state[f"{side}_ee"] = {
                "position": transform[:3, 3].tolist(),
                "rotation_rpy": Rotation.from_matrix(transform[:3, :3]).as_euler("xyz").tolist(),
                "gripper": float(grip),
            }
        for role, name in self.cameras.items():
            if name not in request.observation.frames:
                raise ValueError(f"WALL missing observation.images.{role} (camera {name})")
            pixels = request.observation.frames[name].data
            if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
                raise ValueError(f"WALL camera {name} must be uint8 RGB (H,W,3)")
            stream = io.BytesIO()
            Image.fromarray(pixels).save(stream, format="JPEG", quality=self.quality)
            images[role] = stream.getvalue()
        return {
            "embodiment": "yam",
            "normalization": "provided",
            "instruction": request.instruction,
            "use_history": self.history,
            "observation": {"images": images, "state": state},
        }

    def decode(self, response):
        if not isinstance(response, Mapping):
            raise ValueError("WALL response must be a mapping")
        if "error" in response:
            raise RuntimeError(f"WALL provider error: {response['error']}")
        if response.get("embodiment") != "yam":
            raise ValueError("WALL response.embodiment must echo yam")
        if "valid_rows" in response and (
            type(response["valid_rows"]) is not int or response["valid_rows"] != 31
        ):
            raise ValueError(
                f"WALL response.valid_rows: expected 31, got {response['valid_rows']!r}"
            )
        if "output_source" in response and response["output_source"] != "master":
            raise ValueError("WALL YAM response.output_source must be master")
        if "row_dt_s" in response and response["row_dt_s"] != 0.0337:
            raise ValueError("WALL response.row_dt_s differs from 0.0337")
        blocks = response.get("actions")
        if not isinstance(blocks, Mapping) or set(blocks) != {"left_ee", "right_ee"}:
            raise ValueError("WALL actions must contain exactly left_ee and right_ee")
        actions = {}
        for group, side in self.prefixes.items():
            block, field = blocks[f"{side}_ee"], f"actions.{side}_ee"
            if not isinstance(block, Mapping) or set(block) != {
                "position",
                "rotation_rpy",
                "gripper",
            }:
                raise ValueError(f"WALL {field}: requires position, rotation_rpy, gripper")
            # Live YAM replies contain 32 rows despite valid_rows=31. Metadata
            # identifies row zero as the observation anchor and last index 31.
            # Preserve every source row, including the anchor, without shifting
            # or cropping the provider's time grid.
            xyz = finite_array(block["position"], (32, 3), f"{field}.position")
            rpy = finite_array(block["rotation_rpy"], (32, 3), f"{field}.rotation_rpy")
            grip = aperture(block["gripper"], (32,), f"{field}.gripper")
            quat = Rotation.from_euler("xyz", rpy).as_quat()[:, [3, 0, 1, 2]]
            actions[group] = np.column_stack((xyz, quat, grip))
        return {
            "format": "pose",
            "action_semantics": SEMANTICS,
            "actions": actions,
            "sampling_stats": {
                "wall_api": {
                    "valid_rows": 31,
                    "returned_rows": 32,
                    "retained_source_indices": [0, 31],
                    "row_dt_s": 0.0337,
                    "provider": {
                        key: response[key]
                        for key in (
                            "output_source",
                            "valid_rows",
                            "grip_check",
                            "rtc",
                            "server_timing",
                            "history",
                        )
                        if key in response
                    },
                    "sampling_identity": {
                        key: response["_sampling"][key]
                        for key in ("version", "seed", "request_id", "session_id", "service_id")
                        if isinstance(response.get("_sampling"), Mapping)
                        and key in response["_sampling"]
                    },
                }
            },
        }
