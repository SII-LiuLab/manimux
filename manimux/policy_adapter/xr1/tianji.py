"""XR-1 Tianji profile over the shared absolute EE decoder."""

from dataclasses import dataclass

from manimux.policy_adapter.tianji import ACTION_SEMANTICS, TianjiEEAdapter
from manimux.runtime.rtc.request import RtcInferenceRequest

OBSERVATION_PROFILE = "tianji_taccap_two_wrist_black_ego"


@dataclass(slots=True)
class XR1TianjiRequest(RtcInferenceRequest):
    xpolicylab_state: dict | None = None


class XR1TianjiTacCapAdapter(TianjiEEAdapter):
    model_label = "XR-1"
    plan_prefix = "xr1-tianji"
    request_type = XR1TianjiRequest

    def validate(self, robot: dict, policy: dict) -> None:
        super().validate(robot, policy)
        if self._horizon_steps != 30:
            raise ValueError("the pass-ball XR-1 checkpoint requires a 30-step horizon")
        expected = policy.get("expected_backend") or {}
        identity = expected.get("model", {})
        required = {
            "policy_name": "Xiaomi_Robotics_1",
            "observation_profile": OBSERVATION_PROFILE,
            "output_format": "xpolicylab",
            "ego_view_mode": "black",
            "action_semantics": ACTION_SEMANTICS,
        }
        mismatches = {
            name: (identity.get(name), value)
            for name, value in required.items()
            if identity.get(name) != value
        }
        if mismatches:
            raise ValueError(f"XR-1 Tianji backend identity mismatch: {mismatches}")
