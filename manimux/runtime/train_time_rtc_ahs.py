"""TT-RTC conditioning on the shared fixed-overlap execution schedule."""

from copy import deepcopy

import numpy as np

from manimux.runtime.chunktrust.strategy import ChunkTrustAhsStrategy
from manimux.runtime.chunktrust.trace import TraceProfile
from manimux.runtime.fixed_overlap import FixedOverlapSchedule
from manimux.runtime.inference import InferenceSubmission
from manimux.runtime.train_time_rtc import TrainTimeRtcRequest, validate_prefix_repair
from manimux.runtime.train_time_rtc_horizon import validate_config


class TrainTimeRtcFixedOverlap(FixedOverlapSchedule):
    name = "train_time_rtc"
    overlap_metadata = "train_time_rtc_horizon"
    timing_profile = "manimux_tt_rtc_fixed_overlap"
    warmup_required_calls = {"ordinary": 1, "conditioned": 2}

    def __init__(self, config):
        validate_config(config)
        options = config["inference"]["train_time_rtc"]
        self._method = options["horizon_selection"]
        self._prefix_steps = options["fixed_prefix_steps"]
        self._repair_prefix = options["repair_prefix"]
        delegate = deepcopy(config)
        if self._method == "ahs":
            delegate["inference"]["chunktrust"] = options["ahs_options"]
        super().__init__(delegate)


    @property
    def required_sampling_modes(self):
        return frozenset({"default", "train_time_rtc"})


    def validate_capabilities(self, capabilities):
        validate_prefix_repair(self._repair_prefix, capabilities)
        model = (capabilities.backend_metadata or {}).get("model", {})
        continuation = model.get("continuation", {})
        low, high = continuation.get("prefix_min_steps"), continuation.get("prefix_max_steps")
        if (
            not self.required_sampling_modes.issubset(capabilities.sampling_modes)
            or model.get("policy_family") != "pi05"
            or continuation.get("method") != "train_time_rtc"
            or self._method not in model.get("adaptive_horizons", [])
            or model.get("action_type") != "joint"
            or model.get("execution", {}).get("backend") != "jax"
            or model.get("action_horizon") != self._horizon
            or type(model.get("action_dim")) is not int
            or model["action_dim"] < 14
            or type(model.get("num_steps")) is not int
            or model["num_steps"] < 1
            or type(low) is not int
            or type(high) is not int
            or not low <= self._prefix_steps <= high
        ):
            raise ValueError(
                f"TT-RTC fixed_overlap requires live Pi05 {self._method} support "
                "and trained prefix coverage"
            )
        # This backend advertises adaptive_horizons; the raw trace is requested by
        # horizon_selection=ahs and validated on every response by extract_velocity.
        self._profile = TraceProfile(
            self._horizon,
            model["action_dim"],
            model["num_steps"],
            tuple(range(14)),
            capabilities.sampling_modes,
            deepcopy(model),
        )


    def _overlap_submission(self, arguments, prefix, cursor):
        condition = weights = None
        if prefix:
            start = self._active.source_offset + cursor
            condition = np.zeros_like(self._full_actions, dtype=np.float64)
            condition[:prefix] = self._full_actions[start : start + prefix]
            weights = np.zeros(self._horizon, dtype=np.float64)
            weights[:prefix] = 1.0
        snapshot = arguments["snapshot"]
        request = TrainTimeRtcRequest(
            session_id=arguments["session_id"],
            request_seq=arguments["request_seq"],
            observation_time_ns=snapshot.state.monotonic_ns,
            deadline_ns=arguments["now_ns"] + int(self._config["policy"]["timeout_s"] * 1e9),
            observation=arguments["adapter"].build_observation(snapshot),
            instruction=self._config["run"]["task_prompt"],
            action_condition=condition,
            condition_weights=weights,
            prefix_steps=prefix,
            repair_prefix=self._repair_prefix,
            horizon_selection=self._method,
        )
        return InferenceSubmission(request, {
            "conditioned": prefix > 0,
            "prefix_steps": prefix,
            "forecast_delay": prefix,
            "frozen_budget": prefix,
        })


class TrainTimeRtcAhsStrategy(TrainTimeRtcFixedOverlap, ChunkTrustAhsStrategy):
    label = "TT-RTC + AHS fixed overlap"

    def _select_execution_chunk(self, *, chunk, now_ns):
        return ChunkTrustAhsStrategy.select_chunk(self, chunk=chunk, now_ns=now_ns)
