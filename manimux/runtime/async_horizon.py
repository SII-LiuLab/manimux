"""Unconditioned Pi05 predictions with a fixed-overlap adaptive execution budget.

This local composition shares TT-RTC's handoff schedule, not its sampler. The
overlap prefix is discarded for time alignment; no old targets enter inference.
"""

from copy import deepcopy

from manimux.runtime.chunktrust.config import ChunkTrustOptions
from manimux.runtime.chunktrust.strategy import ChunkTrustAhsStrategy
from manimux.runtime.chunktrust.trace import TraceProfile
from manimux.runtime.fixed_overlap import FixedOverlapSchedule
from manimux.runtime.fixed_overlap_autohorizon import FixedOverlapAutoHorizon


def async_horizon_parameters(*, overlap_policy_steps=4):
    if type(overlap_policy_steps) is not int or overlap_policy_steps < 1:
        raise ValueError("async_horizon.overlap_policy_steps must be a positive integer")
    return {"overlap_policy_steps": overlap_policy_steps}


def validate_config(config):
    settings, policy = config["inference"], config["policy"]
    identity = (policy.get("expected_backend") or {}).get("model", {})
    adapter = policy["adapter"]
    horizon = policy["horizon_policy_steps"]
    overlap = settings["async_horizon"]["overlap_policy_steps"]
    if (
        identity.get("policy_family") != "pi05"
        or identity.get("continuation", {}).get("method", "none") != "none"
        or policy["worker"] != "xpolicylab_ws"
        or policy["action_decoding"] != "inline"
        or policy["options"].get("action_format") != "joint"
        or adapter["type"] != "manimux.policy_adapter.joint:JointAdapter"
        or list(config["robot"]["group_dims"].items()) != [("left_arm", 7), ("right_arm", 7)]
        or horizon != 50
        or not 0 < overlap < horizon - overlap
        or adapter.get("execution_offset_s", identity.get("first_action_offset_s", 0)) != 0
        or settings["inference_schedule"] != "single_inflight"
        or settings["request_trigger"] != "algorithm"
        or settings["action_start_mode"] != "first_step_when_ready"
        or settings["handoff"] != "blend"
        or settings["blend_mode"] != "linear"
        or any(settings[key] for key in (
            "blend_policy_steps", "handoff_skip_steps", "handoff_margin_s",
            "min_plan_hold_policy_steps", "independent_group_decoding",
        ))
        or any(settings.get(key) is not None for key in (
            "strategy", "chunk_policy_steps", "max_chunk_policy_steps", "history",
        ))
        or settings["temporal_ensemble"]["enabled"]
        or config["executor"]["type"] != "direct"
        or config["executor"]["motion_limits"] is not None
        or config.get("execution", {}).get("ik", {}).get("mode", "chunk") != "chunk"
        or adapter.get("allow_short_horizon", False)
        or adapter.get("gripper_mapping", {}).get("mode", "none") not in {"none", "identity"}
    ):
        raise ValueError(
            "Async adaptive overlap requires ordinary Pi05 joint14 H50, "
            "single-inflight algorithm timing, inline decoding, Direct execution, "
            "first_step_when_ready, 0 < overlap < H-overlap and no remapping"
        )
    if settings["algorithm"] == "async_ahs":
        candidates = ChunkTrustOptions.from_mapping(settings["chunktrust"]).candidates
        if overlap >= min(candidates) or max(candidates) > horizon - overlap:
            raise ValueError("Async AHS requires overlap < min(candidates) and max(candidates) <= H-overlap")


class AsyncFixedOverlap(FixedOverlapSchedule):
    timing_profile = "manimux_async_fixed_overlap"
    overlap_metadata = "async_horizon"
    warmup_required_calls = {"ordinary": 3}

    def __init__(self, config):
        validate_config(config)
        self._method = "ahs" if config["inference"]["algorithm"] == "async_ahs" else "autohorizon"
        self._prefix_steps = config["inference"]["async_horizon"]["overlap_policy_steps"]
        super().__init__(config)

    @property
    def required_sampling_modes(self):
        return frozenset({"default" if self._method == "ahs" else "autohorizon"})

    def validate_capabilities(self, capabilities):
        model = (capabilities.backend_metadata or {}).get("model", {})
        if (
            not self.required_sampling_modes.issubset(capabilities.sampling_modes)
            or model.get("policy_family") != "pi05"
            or model.get("continuation", {}).get("method", "none") != "none"
            or model.get("action_type") != "joint"
            or model.get("execution", {}).get("backend") != "jax"
            or model.get("action_horizon") != 50
            or type(model.get("action_dim")) is not int
            or model["action_dim"] < 14
            or type(model.get("num_steps")) is not int
            or model["num_steps"] < 3
        ):
            raise ValueError("Async adaptive overlap requires live ordinary Pi05 with matching sampler support")
        if self._method == "ahs":
            ChunkTrustAhsStrategy.validate_capabilities(self, capabilities)
        else:
            self._profile = TraceProfile(
                self._horizon, model["action_dim"], model["num_steps"],
                tuple(range(14)), capabilities.sampling_modes, deepcopy(model),
            )

    def _overlap_submission(self, arguments, prefix, cursor):
        del prefix, cursor
        submission = self._make_submission(**{
            key: arguments[key]
            for key in ("session_id", "request_seq", "now_ns", "snapshot", "adapter")
        })
        # GUI/recording must not interpret the overlap as conditioning.
        submission.event_fields.update(conditioned=False, prefix_steps=0, frozen_budget=0)
        return submission


class AsyncAhsStrategy(AsyncFixedOverlap, ChunkTrustAhsStrategy):
    name = "async_ahs"
    label = "Async + AHS fixed overlap"

    def _select_execution_chunk(self, *, chunk, now_ns):
        return ChunkTrustAhsStrategy.select_chunk(self, chunk=chunk, now_ns=now_ns)


class AsyncAutoHorizonStrategy(AsyncFixedOverlap, FixedOverlapAutoHorizon):
    name = "async_autohorizon"
    label = "Async + AutoHorizon fixed overlap"
