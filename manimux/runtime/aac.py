from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from manimux.policies.aac import AacPreviousAction, select_candidate
from manimux.runtime.candidates import align_prediction, decode_candidates
from manimux.runtime.synchronous import SynchronousChunkStrategy
from manimux.runtime.timeline import CommitResult, first_future_step
from manimux.types import (
    ActionChunk,
    FloatArray,
    InferenceRequest,
    InferenceResponse,
    copy_action_chunk,
)


@dataclass(slots=True)
class AacInferenceRequest(InferenceRequest):
    aac_robot_config: str | None = None
    aac_num_samples: int = 20
    aac_motion_threshold: float = 3.0
    aac_ee_stats_path: str | None = None
    aac_chunk_id_selector: str = "0"
    aac_backward_beta: float = 0.99
    aac_defer_selection: bool = False
    # Accepted runtime history for client-side selection; not a model sampling field.
    aac_previous: AacPreviousAction | None = None


def _scoring_features(raw: Mapping[str, object], count: int, horizon: int) -> FloatArray:
    """Validate and own the full prediction before any execution prefix is committed."""
    expected = (count, horizon, 2, 7)
    try:
        features = np.array(raw.get("aac_features"), dtype=float, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"aac_features must be a numeric array of shape {expected}") from exc
    if features.shape != expected:
        raise ValueError(f"aac_features must have shape {expected}, got {features.shape}")
    invalid = features.size - np.count_nonzero(np.isfinite(features))
    if invalid:
        raise ValueError(f"aac_features contains {invalid} non-finite values")
    return features


class AacInferenceStrategy(SynchronousChunkStrategy):
    """Official AAC synchronous cadence around an XPolicy multi-sample hook."""

    name = "aac"
    request_type = AacInferenceRequest
    label = "AAC"
    horizon_metadata = "aac"
    discard_plans_while_paused = True

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.reset()

    def reset(self) -> None:
        self._previous: AacPreviousAction | None = None
        self._pending_history: tuple[int, AacPreviousAction | None] | None = None

    def request_options(self) -> dict[str, object]:
        aac = self._config["inference"]["aac"]
        return {
            "aac_robot_config": str(self._config["robot"]["config"]),
            "aac_num_samples": aac["num_samples"],
            "aac_motion_threshold": aac["motion_threshold"],
            "aac_ee_stats_path": aac["ee_stats_path"],
            "aac_chunk_id_selector": aac["chunk_id_selector"],
            "aac_backward_beta": aac["backward_beta"],
            "aac_previous": self._previous,
        }

    def submission_fields(self) -> dict[str, object]:
        aac = self._config["inference"]["aac"]
        return {
            key: aac[key]
            for key in ("num_samples", "motion_threshold", "ee_stats_path", "chunk_id_selector")
        }

    def _history_features(self, raw: Mapping[str, object], chunk: ActionChunk) -> FloatArray | None:
        settings = self._config["inference"]["aac"]
        # Older serial clients can select a fixed or mean candidate without history.
        if "aac_features" not in raw and settings["chunk_id_selector"] != "backward":
            return None
        return _scoring_features(raw, settings["num_samples"], chunk.horizon_steps)

    def prepare_chunk(
        self, *, chunk: ActionChunk, response: InferenceResponse, now_ns: int,
    ) -> ActionChunk:
        if not isinstance(response.raw_action, Mapping):
            raise ValueError("AAC requires response metadata")
        prefix = super().prepare_chunk(chunk=chunk, response=response, now_ns=now_ns)
        features = self._history_features(response.raw_action, chunk)
        self._pending_history = (
            response.request_seq,
            None if features is None else AacPreviousAction(features, prefix.horizon_steps),
        )
        return prefix

    def on_response_rejected(self, response: InferenceResponse) -> None:
        if self._pending_history is not None and self._pending_history[0] == response.request_seq:
            self._pending_history = None

    def on_plan_accepted(
        self,
        *,
        chunk: ActionChunk,
        result: CommitResult,
        response: InferenceResponse,
        now_ns: int,
    ) -> dict[str, object]:
        fields = super().on_plan_accepted(
            chunk=chunk, result=result, response=response, now_ns=now_ns
        )
        if self._pending_history is not None and self._pending_history[0] == response.request_seq:
            self._previous = self._pending_history[1]
            self._pending_history = None
        metadata = chunk.metadata.get("aac")
        if metadata is None and isinstance(response.raw_action, Mapping):
            metadata = response.raw_action.get("aac")
        if isinstance(metadata, Mapping):
            for key in ("chunk_id", "entropy_elbow", "motion_floor"):
                value = metadata.get(key)
                if isinstance(value, int | float) and not isinstance(value, bool):
                    fields[key] = value
        return fields


def aac_parameters(**options) -> dict:
    """Preserve adaptive chunking sample counts, motion thresholds and selection rules."""
    from manimux.config_validation import merge_parameters

    values = merge_parameters({
        "num_samples": 20,
        "motion_threshold": 3.0,
        "ee_stats_path": None,
        "chunk_id_selector": "0",
        "backward_beta": 0.99,
    }, options, 'inference.aac', extra=())
    return values


class CandidateAacStrategy(AacInferenceStrategy):
    """Select at commit so rejected asynchronous replies cannot advance history."""

    def reset(self) -> None:
        super().reset()
        self._previous_time_ns = 0
        self._previous_first_step = 0
        self._pending: tuple[list[ActionChunk], FloatArray, dict[str, object]] | None = None

    def request_options(self) -> dict[str, object]:
        return {**super().request_options(), "aac_defer_selection": True}

    def decode_action(self, raw, context, *, adapter):
        if not isinstance(raw, Mapping):
            raise ValueError("AAC requires candidate response metadata")
        settings = self._config["inference"]["aac"]
        chunks = decode_candidates(
            raw.get("aac_candidates"), context, adapter=adapter, config=self._config,
            count=settings["num_samples"],
        )
        features = _scoring_features(raw, len(chunks), chunks[0].horizon_steps)
        metadata = raw.get("aac")
        if not isinstance(metadata, Mapping):
            raise ValueError("AAC requires candidate selection metadata")
        steps = metadata.get("execution_steps")
        if type(steps) is not int or not 1 <= steps <= chunks[0].horizon_steps:
            raise ValueError("AAC requires valid execution_steps")
        self._pending = (chunks, features, dict(metadata))
        return chunks[0]

    def _history_features(self, raw: Mapping[str, object], chunk: ActionChunk) -> FloatArray:
        # Deferred selection already validated these features during candidate decoding.
        if self._pending is None or self._pending[0][0].request_seq != chunk.request_seq:
            raise ValueError("AAC preparation has no matching candidates")
        return self._pending[1]

    def select_chunk(self, *, chunk, now_ns):
        if self._pending is None or self._pending[0][0].request_seq != chunk.request_seq:
            raise ValueError("AAC selection has no matching candidates")
        chunks, features, metadata = self._pending
        settings = self._config["inference"]["aac"]
        method = settings["chunk_id_selector"]
        beta = settings["backward_beta"]
        steps = cast(int, metadata["execution_steps"])  # Validated in decode_action.
        if method != "backward" or self._config["inference"]["inference_schedule"] == "serial":
            index = select_candidate(
                features, method=method, chunk_size=steps, previous=self._previous, beta=beta,
            )
        else:
            index = 0
            origin = self._origin(chunk, now_ns)
            start = first_future_step(origin, chunk.dt_ns, now_ns)
            if self._previous is not None and start < steps:
                times = origin + np.arange(start, steps) * chunk.dt_ns
                mask, reference = align_prediction(
                    self._previous.ee_features.transpose(1, 0, 2, 3),
                    self._previous_time_ns, times, chunk.dt_ns,
                    first_step=self._previous_first_step,
                )
                if mask.any():
                    distances = np.linalg.norm(
                        features[:, start:steps][:, mask] - reference.transpose(1, 0, 2, 3),
                        axis=-1,
                    ).mean(axis=2)
                    weights = beta ** np.arange(mask.sum())
                    index = int(np.argmin(distances @ (weights / weights.sum())))
        chosen = copy_action_chunk(chunks[index])
        chosen.metadata.update(chunk.metadata)
        chosen.metadata["aac"] = {**metadata, "chunk_id": index}
        return chosen

    def _origin(self, chunk: ActionChunk, now_ns: int) -> int:
        return (
            now_ns if self._config["inference"]["action_start_mode"] == "first_step_when_ready"
            else chunk.observation_time_ns
        )

    def on_plan_accepted(self, *, chunk, result, response, now_ns):
        if self._pending is None or self._pending[0][0].request_seq != response.request_seq:
            raise ValueError("AAC accepted plan has no matching candidates")
        self._previous_time_ns = self._origin(chunk, now_ns)
        self._previous_first_step = result.time_trimmed_steps
        self._pending = None
        return super().on_plan_accepted(
            chunk=chunk, result=result, response=response, now_ns=now_ns,
        )

    def on_response_rejected(self, response: InferenceResponse) -> None:
        super().on_response_rejected(response)
        if self._pending is not None and self._pending[0][0].request_seq == response.request_seq:
            self._pending = None
