"""Single-inflight policies whose first target lies in the future."""

from __future__ import annotations

from typing import Any

from manimux.runtime.inference import DefaultChunkStrategy, InferenceSubmission


class LookaheadStrategy(DefaultChunkStrategy):
    """Request the next observation when the previous prediction becomes due."""

    discard_plans_while_paused = True
    hold_last_step = True

    def __init__(self, config: dict[str, Any]) -> None:
        settings = config["inference"]
        if (
            settings["algorithm"] != "async"
            or settings["inference_schedule"] != "single_inflight"
            or settings["request_trigger"] != "refill"
            or settings["action_start_mode"] != "drop_infer_latency"
            or settings["max_chunk_policy_steps"] is not None
            or settings["handoff_skip_steps"]
            or settings["min_plan_hold_policy_steps"]
        ):
            raise ValueError(
                "Lookahead requires single-inflight Async on the full observation grid"
            )
        self.lookahead_steps = config["policy"]["horizon_policy_steps"]
        super().__init__(config)

    def reset(self) -> None:
        super().reset()
        self._next_capture_ns = 0

    def on_plan_accepted(self, **kwargs: Any) -> dict[str, object]:
        chunk = kwargs["chunk"]
        self._next_capture_ns = chunk.observation_time_ns + chunk.source_offset_steps * chunk.dt_ns
        return super().on_plan_accepted(**kwargs)

    def build_submission(self, **kwargs: Any) -> InferenceSubmission | None:
        if kwargs["snapshot"].state.monotonic_ns < self._next_capture_ns:
            return None
        return super().build_submission(**kwargs)
