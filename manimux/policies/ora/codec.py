"""Ora YAM HTTP protocol, in the bridge's client-pipelined execution mode."""

from __future__ import annotations

import base64
from typing import Any

import numpy as np

from manimux.policies.base import PolicyCompletion
from manimux.policy_adapter.base import require_request_type
from manimux.types import InferenceRequest

ARMS = ("left_arm", "right_arm")
GROUPS = dict.fromkeys(ARMS, 7)
CAMERAS = ("top_cam", "left_cam", "right_cam")
STEPS = 5
HZ = 30
OFFSET = 5
MODE = "client_pipelined"


def _array(array: np.ndarray[Any, Any]) -> dict[str, Any]:
    return {
        "__numpy__": base64.b64encode(array.tobytes()).decode("ascii"),
        "dtype": array.dtype.str,
        "shape": list(array.shape),
    }


def camera_map(policy: dict[str, Any]) -> dict[str, str]:
    names = policy["adapter"]["camera_map"]
    if (
        set(names) != set(CAMERAS)
        or any(not isinstance(v, str) or not v for v in names.values())
        or len(set(names.values())) != 3
    ):
        raise ValueError("Ora requires distinct top_cam, left_cam and right_cam sources")
    return dict(names)


def encode(request: InferenceRequest, cameras: dict[str, str]) -> dict[str, Any]:
    require_request_type(request, (InferenceRequest,), "Ora")
    if not request.instruction.strip():
        raise ValueError("Ora requires a task instruction")
    groups = request.observation.state.groups
    if set(groups) != set(ARMS) or any(groups[arm].shape != (7,) for arm in ARMS):
        raise ValueError("Ora requires left_arm and right_arm with seven coordinates each")
    state = np.concatenate([groups[arm] for arm in ARMS])
    if not np.isfinite(state).all() or np.any((state[6::7] < 0) | (state[6::7] > 1)):
        raise ValueError("Ora requires finite YAM joints and normalized gripper openings")
    payload = {
        "state": _array(state),
        "instruction": request.instruction,
        "execution": MODE,
        "observation_seq": request.request_seq,
    }
    for key in CAMERAS:
        frame = request.observation.frames.get(cameras[key])
        if (
            frame is None
            or frame.data.dtype != np.uint8
            or frame.data.shape not in ((480, 640, 3), (720, 1280, 3))
        ):
            raise ValueError(f"Expected 640x480 or 1280x720 uint8 RGB for {key}")
        payload[key] = _array(frame.data)
    return payload


def decode(reply: dict[str, Any], sequence: int) -> dict[str, Any] | PolicyCompletion:
    seq = reply.get("observation_seq")
    if reply.get("execution") != MODE or type(seq) is not int or seq != sequence:
        raise ValueError("Ora response execution mode or observation sequence mismatch")
    if reply.get("done") is True:
        # The upstream done payload contains a dummy zero row, never a joint goal.
        return PolicyCompletion()
    if reply.get("done") is not False:
        raise ValueError("Ora response requires a boolean done flag")
    value = reply.get("actions")
    if (
        not isinstance(value, dict)
        or value.get("shape") != [STEPS, 14]
        or value.get("dtype") != "<f4"
        or not isinstance(value.get("__numpy__"), str)
    ):
        raise ValueError("Expected an Ora float32 action array with shape (5, 14)")
    buf = base64.b64decode(value["__numpy__"], validate=True)
    rows = np.frombuffer(buf, dtype="<f4").reshape(STEPS, 14)
    grip = rows[:, 6::7]
    if not np.isfinite(rows).all() or np.any((grip < 0) | (grip > 1)):
        raise ValueError("Invalid Ora joint targets or normalized gripper openings")
    return {
        "format": "joint",
        "action_semantics": "absolute_joint_position",
        "actions": {arm: rows[:, 7 * i : 7 * i + 7].copy() for i, arm in enumerate(ARMS)},
        "sampling_stats": {
            "ora": {
                k: reply[k]
                for k in ("observation_seq", "latency_ms", "plan_ms", "timing", "stationary_arms")
                if k in reply
            }
        },
    }
