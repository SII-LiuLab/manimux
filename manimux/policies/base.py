from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from typing import Any, Protocol

from manimux.policies.capabilities import PolicyCapabilities
from manimux.types import ActionChunk, InferenceRequest

DEFAULT_PROVIDER_KEY_ENV = {
    "dream_api": "DREAM_API_KEY",
    "poke_api": "PLATFORM_API_KEY",
}


class PolicyCompletion:
    """A stateful policy has no further actions for this episode."""


class PolicyModel(Protocol):
    def reset(self, session_id: str) -> None: ...

    def infer(self, request: InferenceRequest) -> object: ...

    def capabilities(self) -> PolicyCapabilities: ...

    def close(self) -> None: ...


def expected_backend_parameters(**options) -> dict:
    """Preserve model service and checkpoint identity contracts to prevent connecting to the wrong model."""

    values = {
        "server": None,
        "model": {},
        **options,
    }
    if values["server"] is None and (not values["model"]):
        raise ValueError("policy.expected_backend must declare server or model identity")
    return values


def backend_identity_from_recipe(server: dict, spec: dict) -> dict:
    """Build the runtime handshake identity from one policy-server recipe."""

    model = deepcopy(spec.get("model", {}))
    for field in spec.get("fields", []):
        if field not in server:
            raise ValueError(f"policy_server identity field {field!r} is missing")
        model[field] = deepcopy(server[field])
    for target, source in spec.get("aliases", {}).items():
        if source not in server:
            raise ValueError(f"policy_server identity source {source!r} is missing")
        model[target] = deepcopy(server[source])
    return {
        "server": spec.get("server", "xpolicylab_policy_server"),
        "model": model,
    }


def policy_parameters(*, action_dt_s: float, horizon_policy_steps: int, **options) -> dict:
    """Require experiment timing and fill client and action-decoding options."""
    from manimux.config_validation import merge_parameters

    if "horizon_steps" in options:
        raise ValueError("unsupported policy field: horizon_steps")
    values = merge_parameters({
        "device": "cpu",
        "action_dt_s": action_dt_s,
        "trajectory_duration_s": None,
        "timeout_s": 1.0,
        "horizon_policy_steps": horizon_policy_steps,
        "startup_timeout_s": 30.0,
        "action_decoding": "inline",
        "expected_backend": None,
        "options": {},
    }, options, 'policy', extra=('worker', 'adapter', 'service', 'inference_delay_s',
                                    'playback_hz'))
    hz = values.get("playback_hz")
    if hz is not None:
        if (
            type(hz) not in (int, float) or not math.isfinite(hz)
            or not 1e9 / (2**63 - 1) < hz <= 1e9
        ):
            raise ValueError("policy.playback_hz requires an interval representable in int64 ns")
        if values["trajectory_duration_s"] is not None:
            raise ValueError("policy.playback_hz conflicts with trajectory_duration_s")
    if values.get("expected_backend") is not None:
        values["expected_backend"] = expected_backend_parameters(**values["expected_backend"])
    return values


def action_interval(policy: dict) -> float:
    """Effective row spacing. The model identity still uses the native interval."""
    hz = policy.get("playback_hz")
    return native_action_interval(policy) if hz is None else 1.0 / hz


def action_interval_ns(policy: dict[str, Any]) -> int:
    return round(action_interval(policy) * 1e9)


def native_action_interval(policy: dict[str, Any]) -> float:
    """Preserve action timing: when total duration is specified, divide it by the number of intervals between points."""
    duration = policy.get("trajectory_duration_s")
    return (
        policy["action_dt_s"]
        if duration is None
        else duration / (policy["horizon_policy_steps"] - 1)
    )


def attach_sampling_stats(chunk: ActionChunk, raw: object) -> ActionChunk:
    """Preserve optional model counters through inline and process decoding.

    Only the dedicated metadata field crosses this boundary, never raw tensors
    or action arrays. Recording already persists chunk.metadata in plan traces.
    """
    if isinstance(raw, Mapping) and "sampling_stats" in raw:
        stats = raw["sampling_stats"]
        if not isinstance(stats, Mapping):
            raise ValueError("sampling_stats must be a mapping")
        chunk.metadata["sampling_stats"] = deepcopy(dict(stats))
    return chunk
