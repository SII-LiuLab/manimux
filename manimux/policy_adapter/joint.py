"""Standard absolute joint-action adaptation; experiment configuration supplies groups and timing.

Organize server-decoded joint targets without denormalization, delta reconstruction or IK.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from manimux.embodiments.layout import group_layouts
from manimux.policies.actions import action_groups
from manimux.policies.base import action_interval
from manimux.policy_adapter.base import PolicyAdapter
from manimux.policy_adapter.gripper_mapping import GripperMapping
from manimux.types import ActionChunk, ActionContext, ObservationSnapshot


class JointAdapter(PolicyAdapter):
    """Translate canonical grouped joint targets into timed robot chunks."""

    supports_gripper_mapping = True
    supports_multi_inflight = True
    supports_candidate_decoding = True

    def __init__(self, robot: dict, policy: dict, *, kinematics=None) -> None:
        self._dimensions = dict(robot["group_dims"])
        self._layouts = group_layouts(self._dimensions, policy["adapter"])
        self._gripper_mapping = GripperMapping.from_options(
            policy["adapter"].get("gripper_mapping")
        )
        self._camera_map = dict(policy["adapter"].get("camera_map", {}))
        self._required_cameras = tuple(self._camera_map.values())
        self._action_dt_ns = int(action_interval(policy) * 1_000_000_000)
        self._horizon_steps = policy["horizon_policy_steps"]
        self._allow_short_horizon = policy["adapter"].get("allow_short_horizon", False)
        if not isinstance(self._allow_short_horizon, bool):
            raise ValueError("allow_short_horizon must be boolean")

    def build_observation(self, snapshot: ObservationSnapshot) -> ObservationSnapshot:
        missing = [name for name in self._required_cameras if name not in snapshot.frames]
        if missing:
            raise ValueError(f"Policy adapter is missing cameras: {missing}")
        return snapshot

    def decode_action(self, raw: object, context: ActionContext) -> ActionChunk:
        groups = action_groups(raw, self._dimensions, format="joint")
        assert isinstance(raw, Mapping)
        if raw.get("action_semantics") not in (None, "absolute_joint_position"):
            raise ValueError("JointAdapter requires absolute joint-position semantics")
        horizons = {values.shape[0] for values in groups.values()}
        horizon = next(iter(horizons)) if len(horizons) == 1 else None
        valid_short_horizon = (
            self._allow_short_horizon
            and horizon is not None
            and 2 <= horizon <= self._horizon_steps
        )
        if horizons != {self._horizon_steps} and not valid_short_horizon:
            raise ValueError(
                f"Policy action horizon must be {self._horizon_steps}"
                f"{' or 2..' + str(self._horizon_steps) if self._allow_short_horizon else ''}, "
                f"got {sorted(horizons)}"
            )
        assert horizon is not None
        raw_meta = raw.get("metadata")
        if raw_meta is not None and not isinstance(raw_meta, Mapping):
            raise ValueError("JointAdapter action metadata must be a mapping")
        metadata: dict[str, object] = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        observation_time_ns = context.observation_time_ns
        source_offset_steps = 0
        if raw.get("execution_ns") is not None:
            exec_ns = np.asarray(raw["execution_ns"], dtype=np.int64)
            if exec_ns.shape != (horizon,) or int(exec_ns[0]) < 0 or np.any(np.diff(exec_ns) <= 0):
                raise ValueError(
                    "JointAdapter execution_ns must be strictly increasing non-negative offsets"
                )
            first_index = 0
            if context.execution_time_ns is not None:
                age_ns = max(0, context.execution_time_ns - context.observation_time_ns)
                future_indices = np.flatnonzero(exec_ns >= age_ns)
                first_index = int(future_indices[0]) if future_indices.size else horizon - 1
            if first_index > 0:
                groups = {name: values[first_index:].copy() for name, values in groups.items()}
                source_offset_steps = first_index
            observation_time_ns = (
                context.observation_time_ns
                + int(exec_ns[first_index])
                - first_index * self._action_dt_ns
            )
        if self._gripper_mapping.mode == "curve":
            for name, values in groups.items():
                tool = slice(self._layouts[name]["arm_dofs"], None)
                groups[name] = values.copy()
                groups[name][:, tool] = self._gripper_mapping.map(values[:, tool])
        return ActionChunk(
            plan_id=f"joint-{context.request_seq}-{uuid.uuid4().hex[:8]}",
            request_seq=context.request_seq,
            observation_time_ns=observation_time_ns,
            created_time_ns=context.created_time_ns,
            action_space="joint_position",
            dt_ns=self._action_dt_ns,
            groups=groups,
            source_offset_steps=source_offset_steps,
            metadata=metadata,
        )

    def prepare_request(self, request):
        """Return RTC guidance to model aperture units without changing observations."""
        condition = getattr(request, "action_condition", None)
        if condition is None or self._gripper_mapping.mode != "curve":
            return request
        condition = np.asarray(condition, dtype=np.float64).copy()
        weights = np.asarray(request.condition_weights, dtype=np.float64)
        if (
            condition.shape != (self._horizon_steps, sum(self._dimensions.values()))
            or weights.shape != (self._horizon_steps,)
        ):
            raise ValueError("Joint RTC condition must match the configured horizon and groups")
        active = weights > 0
        offset = 0
        for name, width in self._dimensions.items():
            tool = slice(offset + self._layouts[name]["arm_dofs"], offset + width)
            condition[active, tool] = self._gripper_mapping.inverse(condition[active, tool])
            offset += width
        return replace(request, action_condition=condition)

    def validate(self, robot: dict, policy: dict) -> None:
        del policy
        if robot["group_dims"] != self._dimensions:
            raise ValueError("adapter action layout does not match robot groups")
