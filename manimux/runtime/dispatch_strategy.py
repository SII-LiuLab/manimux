"""Inference strategy adapters for the rollout-owned dispatch mailbox."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from manimux.runtime.inference import DefaultChunkStrategy, InferenceSubmission
from manimux.runtime.motion import MotionTools
from manimux.runtime.timeline import CommitResult
from manimux.types import ActionChunk, InferenceResponse

if TYPE_CHECKING:
    from manimux.runtime.dispatch import PolicyDispatch


def validate_dispatch_chunk(
    chunk: ActionChunk, *, use_length: int, motion: MotionTools | None,
    reference: dict[str, np.ndarray] | None,
) -> None:
    """Apply the same action contract to isolated previews and formal policy calls."""
    if (
        chunk.action_space != "joint_position"
        or chunk.runtime_trajectory is not None
        or chunk.handoff is not None
        or chunk.source_offset_steps
        or chunk.hold_from_step
    ):
        raise ValueError("dispatch requires complete, untrimmed joint chunks without dense IK")
    if chunk.horizon_steps < use_length:
        raise ValueError("policy response is shorter than the requested execution prefix")
    if motion is not None:
        for name, index in motion.grippers.items():
            values = chunk.groups[name][:, index]
            invalid = np.flatnonzero((values < 0) | (values > 1) | ~np.isfinite(values))
            if len(invalid):
                raise ValueError(
                    f"{name}.gripper: expected [0,1]; invalid rows={invalid.tolist()}, "
                    f"count={len(invalid)}, values={values[invalid].tolist()}"
                )
        motion.validate_policy_path(
            {k: v[:use_length] for k, v in chunk.groups.items()}, reference,
        )


class DispatchWarmupStrategy(DefaultChunkStrategy):
    """Serial preview with the dispatch action contract and no live call mailbox."""

    def __init__(self, config: dict[str, Any], motion: MotionTools | None) -> None:
        super().__init__(config)
        self._motion = motion
        self._horizon = config["policy"]["horizon_policy_steps"]
        self._preview_chunk: ActionChunk | None = None

    def reset(self) -> None:
        super().reset()
        self._preview_chunk = None

    def prepare_chunk(
        self, *, chunk: ActionChunk, response: InferenceResponse, now_ns: int,
    ) -> ActionChunk:
        self._preview_chunk = chunk
        return chunk

    def commit_settings(self, *, response, measured, last_command):
        # PreviewPlanner supplies its own evolving reference here. Never read
        # the formal dispatch reference or create a synthetic live tool call.
        assert self._preview_chunk is not None
        validate_dispatch_chunk(
            self._preview_chunk, use_length=self._horizon,
            motion=self._motion, reference=last_command,
        )
        return super().commit_settings(
            response=response, measured=measured, last_command=last_command,
        )


class DispatchStrategy(DefaultChunkStrategy):
    """Use existing serial scheduling and decode/execution with a per-call prefix."""

    def __init__(self, config: dict[str, Any], dispatch: PolicyDispatch) -> None:
        super().__init__(config)
        self.dispatch = dispatch

    def build_submission(self, **kwargs: Any) -> InferenceSubmission | None:
        build_submission = super().build_submission
        return self.dispatch.claim_policy_submission(lambda: build_submission(**kwargs))

    def prepare_chunk(
        self, *, chunk: ActionChunk, response: InferenceResponse, now_ns: int,
    ) -> ActionChunk:
        return self.dispatch.prepare_policy_chunk(chunk, response)

    def on_plan_accepted(
        self, *, chunk: ActionChunk, result: CommitResult, response: InferenceResponse, now_ns: int
    ) -> dict[str, object]:
        fields = super().on_plan_accepted(
            chunk=chunk, result=result, response=response, now_ns=now_ns
        )
        self.dispatch.plan_accepted(chunk, now_ns)
        return fields

    def on_response_rejected(self, response: InferenceResponse) -> None:
        self.dispatch.reject_policy_response(response)

    def take_runtime_events(self, *, step: int) -> list[tuple[str, dict[str, object]]]:
        del step
        return self.dispatch.take_events()
