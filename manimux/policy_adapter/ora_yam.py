"""YAM absolute joint targets from Ora's HTTP bridge."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from manimux.policies.base import action_interval_ns
from manimux.policies.ora.codec import GROUPS, HZ, OFFSET, STEPS, camera_map
from manimux.policy_adapter.base import require_request_type
from manimux.policy_adapter.joint import JointAdapter
from manimux.types import ActionChunk, ActionContext, InferenceRequest


class OraYamAdapter(JointAdapter):
    lookahead_steps = OFFSET
    supports_gripper_mapping = False
    supports_multi_inflight = False
    supports_candidate_decoding = False

    def __init__(self, robot: dict[str, Any], policy: dict[str, Any], *, kinematics: Any = None):
        super().__init__(robot, policy, kinematics=kinematics)
        camera_map(policy)
        if (
            robot["type"] != "yam"
            or self._dimensions != GROUPS
            or any(
                layout != {"arm_dofs": 6, "gripper_dofs": 1} for layout in self._layouts.values()
            )
        ):
            raise ValueError("Ora requires two YAM arms with six joints and one gripper each")
        if (
            policy["horizon_policy_steps"] != STEPS
            or action_interval_ns(policy) != round(1e9 / HZ)
            or self._allow_short_horizon
            or self._gripper_mapping.mode == "curve"
            or policy["action_decoding"] != "inline"
        ):
            raise ValueError("Ora requires five absolute YAM rows at 30 Hz and inline decoding")

    def prepare_request(self, request: InferenceRequest) -> InferenceRequest:
        require_request_type(request, (InferenceRequest,), "Ora")
        return request

    def decode_action(self, raw: object, context: ActionContext) -> ActionChunk:
        chunk = super().decode_action(raw, context)
        # Row zero is trained for observation + five ticks. Keep the capture timestamp.
        return replace(chunk, source_offset_steps=self.lookahead_steps)
