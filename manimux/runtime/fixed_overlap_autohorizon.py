"""Fixed-overlap playback of the existing full-prediction AutoHorizon decision.

The model's attention selector is unchanged. Its source-prefix endpoint N becomes
an executable suffix budget N-d after discarding the overlap prefix. The
scheduler requires at least d+1 executable rows to launch the next overlap after
making progress; this explicit floor and the original decision are both recorded.
"""

from collections.abc import Mapping
from copy import deepcopy

import numpy as np

from manimux.policies.base import action_interval, attach_sampling_stats
from manimux.runtime.autohorizon import AutoHorizonInferenceStrategy
from manimux.runtime.chunktrust.strategy import ExecutionWindow, RequestMark
from manimux.types import copy_action_chunk


class FixedOverlapAutoHorizon(AutoHorizonInferenceStrategy):
    def __init__(self, config):
        self._horizon = config["policy"]["horizon_policy_steps"]
        self._dt_ns = int(action_interval(config["policy"]) * 1e9)
        self._profile = None
        super().__init__(config)
        self.reset()

    def reset(self):
        super().reset()
        self._requests = {}
        self._decoded = {}
        self._pending = {}
        self._active = None
        self._full_actions = None

    def _require_profile(self):
        if self._profile is None:
            raise ValueError("Fixed-overlap AutoHorizon requires validated live backend capabilities")
        return self._profile

    def _remember(self, submission, now_ns, forecast=0):
        request = submission.request
        self._requests[request.request_seq] = RequestMark(
            request.session_id,
            request.request_seq,
            now_ns,
            request.observation_time_ns,
            None if self._active is None else self._active.plan_id,
            0,
            forecast,
        )

    def decode_action(self, raw, context, *, adapter):
        self._require_profile()
        if context.request_seq not in self._requests:
            raise ValueError("Fixed-overlap AutoHorizon response has no current request")
        chunk = attach_sampling_stats(adapter.decode_action(raw, context), raw)
        self._decoded[context.request_seq] = (chunk.plan_id, raw)
        return chunk

    def _select_execution_chunk(self, *, chunk, now_ns):
        del now_ns
        decoded = self._decoded.get(chunk.request_seq)
        mark = self._requests.get(chunk.request_seq)
        if (
            decoded is None
            or decoded[0] != chunk.plan_id
            or mark is None
            or chunk.observation_time_ns != mark.observation_ns
            or chunk.source_offset_steps
            or chunk.horizon_steps != self._horizon
            or chunk.action_space != "joint_position"
            or chunk.dt_ns != self._dt_ns
            or chunk.runtime_trajectory is not None
            or chunk.handoff is not None
            or chunk.hold_from_step
            or set(chunk.groups) != {"left_arm", "right_arm"}
            or any(
                v.shape != (self._horizon, 7) or not np.isfinite(v).all()
                for v in chunk.groups.values()
            )
        ):
            raise ValueError(
                "Fixed-overlap AutoHorizon requires its complete finite joint14 H50 prediction"
            )
        raw = decoded[1]
        metadata = raw.get("autohorizon") if isinstance(raw, Mapping) else None
        source_steps = metadata.get("execution_steps") if isinstance(metadata, Mapping) else None
        if type(source_steps) is not int or not 1 <= source_steps <= self._horizon:
            raise ValueError("autohorizon.execution_steps must be an integer in [1, H]")
        offset = self._offset(mark)
        requested = source_steps - offset
        selected = max(self._prefix_steps + 1, requested)
        if selected > self._horizon - offset:
            raise ValueError("AutoHorizon fixed overlap cannot fit the available suffix")
        prefix = copy_action_chunk(chunk)
        prefix.source_offset_steps = offset
        prefix.groups = {g: v[offset : offset + selected].copy() for g, v in chunk.groups.items()}
        prefix.metadata["autohorizon_execution"] = {
            "source_horizon_steps": source_steps,
            "requested_suffix_steps": requested,
            "minimum_overlap_budget_steps": self._prefix_steps + 1,
            "selected_horizon_steps": selected,
            "horizon_floor_applied": selected != requested,
        }
        full = np.concatenate([chunk.groups[g] for g in ("left_arm", "right_arm")], axis=1)
        expected = copy_action_chunk(prefix)
        expected.metadata = deepcopy(prefix.metadata)
        self._pending[chunk.request_seq] = (expected, full)
        return prefix

    def prepare_chunk(self, *, chunk, response, now_ns):
        if not self.replacement_ready(now_ns=now_ns):
            raise ValueError("Fixed-overlap response must wait until K")
        pending = self._pending.get(response.request_seq)
        mark = self._requests.get(response.request_seq)
        if pending is None or mark is None:
            raise ValueError("Fixed-overlap AutoHorizon requires a current selected proposal")
        expected = pending[0]
        if (
            response.session_id != mark.session_id
            or response.observation_time_ns != mark.observation_ns
            or any(
                getattr(chunk, key) != getattr(expected, key)
                for key in (
                    "plan_id",
                    "request_seq",
                    "observation_time_ns",
                    "created_time_ns",
                    "dt_ns",
                    "source_offset_steps",
                    "action_space",
                    "horizon_steps",
                )
            )
            or chunk.source_offset_steps != self._offset(mark)
            or chunk.runtime_trajectory is not None
            or chunk.handoff is not None
            or chunk.hold_from_step
            or set(chunk.groups) != set(expected.groups)
            or any(not np.array_equal(chunk.groups[g], v) for g, v in expected.groups.items())
        ):
            raise ValueError("Fixed-overlap AutoHorizon execution differs from its selected proposal")
        return chunk

    def on_plan_accepted(self, *, chunk, result, response, now_ns):
        self.prepare_chunk(chunk=chunk, response=response, now_ns=now_ns)
        if not result.accepted or result.trimmed_steps:
            raise ValueError("Fixed-overlap AutoHorizon acceptance must preserve the selected suffix")
        mark = self._requests.pop(response.request_seq)
        expected, self._full_actions = self._pending.pop(response.request_seq)
        self._decoded.pop(response.request_seq)
        self._active = ExecutionWindow(
            chunk.plan_id,
            now_ns,
            chunk.dt_ns,
            chunk.horizon_steps,
            chunk.source_offset_steps,
        )
        fields = AutoHorizonInferenceStrategy.on_plan_accepted(
            self,
            chunk=chunk,
            result=result,
            response=response,
            now_ns=now_ns,
        )
        fields.update(deepcopy(expected.metadata["autohorizon_execution"]))
        self._after_accept(mark, now_ns, fields)
        return fields

    def on_response_rejected(self, response):
        super().on_response_rejected(response)
        self._requests.pop(response.request_seq, None)
        self._decoded.pop(response.request_seq, None)
        self._pending.pop(response.request_seq, None)
