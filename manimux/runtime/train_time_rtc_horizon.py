"""Adaptive request boundaries on TT-RTC's unchanged source-progress clock.

Selectors inspect the complete conditioned prediction. K is the source row at
which the next inference is requested, just as fixed TT-RTC's 32-step setting;
the old tail continues during inference. It is not a cropped execution budget.
"""

from collections.abc import Mapping

import numpy as np

from manimux.runtime.chunktrust.config import ChunkTrustOptions
from manimux.runtime.chunktrust.core import ChunkTrustAdapter
from manimux.runtime.chunktrust.trace import decode_trace


def validate_config(config):
    settings = config["inference"]
    policy = config["policy"]
    adapter = policy["adapter"]
    identity = (policy.get("expected_backend") or {}).get("model", {})
    if (
        identity.get("policy_family") != "pi05"
        or identity.get("continuation", {}).get("method") != "train_time_rtc"
        or policy["worker"] != "xpolicylab_ws"
        or policy["action_decoding"] != "inline"
        or adapter["type"] != "manimux.policy_adapter.joint:JointAdapter"
        or list(config["robot"]["group_dims"].items()) != [("left_arm", 7), ("right_arm", 7)]
        or policy["horizon_policy_steps"] != 50
        or adapter.get("execution_offset_s", identity.get("first_action_offset_s", 0)) != 0
        or settings["inference_schedule"] != "single_inflight"
        or settings["handoff"] != "blend"
        or settings["handoff_margin_s"] != 0
        or settings["min_plan_hold_policy_steps"] != 0
        or settings["temporal_ensemble"]["enabled"]
        or config["executor"]["type"] != "direct"
        or adapter.get("gripper_mapping", {}).get("mode", "none") not in {"none", "identity"}
    ):
        raise ValueError(
            "Adaptive TT-RTC requires single-inflight Pi05 joint14 H50, inline decoding, "
            "Direct execution and no timing/command remapping"
        )
    options = settings["train_time_rtc"]
    if options["horizon_schedule"] == "fixed_overlap":
        delay = options["fixed_prefix_steps"]
        if (
            not 0 < delay < (policy["horizon_policy_steps"] - delay)
            or options["min_execute_policy_steps"] is not None
            or settings["blend_mode"] != "linear"
        ):
            raise ValueError(
                "TT-RTC fixed_overlap requires 0 < prefix < H-prefix, "
                "min_execute_policy_steps=null and linear playback"
            )
        if options["horizon_selection"] == "ahs":
            candidates = ChunkTrustOptions.from_mapping(options["ahs_options"]).candidates
            if delay >= min(candidates) or max(candidates) > policy["horizon_policy_steps"] - delay:
                raise ValueError(
                    "AHS fixed_overlap requires prefix < min(candidates) and max(candidates) <= H-prefix"
                )


class TrainTimeRtcHorizon:
    def __init__(self, config):
        self.config = config
        options = config["inference"]["train_time_rtc"]
        self.method = options["horizon_selection"]
        self.horizon = config["policy"]["horizon_policy_steps"]
        self.options = ChunkTrustOptions.from_mapping(options["ahs_options"])
        self.selector = (
            ChunkTrustAdapter(self.options, horizon=self.horizon, action_dim=14)
            if self.method == "ahs"
            else None
        )
        self.model = None
        self.reset()

    def reset(self):
        if self.selector is not None:
            self.selector.reset()
        self.selected = None
        self.pending = {}
        self.history = np.empty((0, 14), dtype=np.float32)
        self.active = None
        self.last_row = -1
        self.history_source = None

    def validate_capabilities(self, capabilities):
        model = (capabilities.backend_metadata or {}).get("model", {})
        if (
            model.get("policy_family") != "pi05"
            or model.get("continuation", {}).get("method") != "train_time_rtc"
            or self.method not in model.get("adaptive_horizons", [])
            or model.get("action_type") != "joint"
            or model.get("execution", {}).get("backend") != "jax"
        ):
            raise ValueError(
                "Adaptive TT-RTC requires the Pi05 continuation backend "
                "with matching selector support"
            )
        self.model = model

    def prepare(self, chunk, response):
        if self.model is None:
            raise ValueError("Adaptive TT-RTC requires validated live backend capabilities")
        if chunk.source_offset_steps or chunk.horizon_steps != self.horizon:
            raise ValueError("Adaptive TT-RTC selection requires the complete prediction")
        raw = response.raw_action
        if not isinstance(raw, Mapping):
            raise ValueError("Adaptive TT-RTC requires response metadata")
        decision = None
        if self.selector is None:
            selected = raw.get("autohorizon", {}).get("execution_steps")
            if type(selected) is not int or not 1 <= selected <= self.horizon:
                raise ValueError("Invalid AutoHorizon execution_steps")
        else:
            old = self.pending.pop(response.request_seq, None)
            if old is not None:
                self.selector.discard(old[1].request_key)
            velocity = decode_trace(
                raw,
                expected_horizon=self.horizon,
                expected_dim=self.model["action_dim"],
                indices=tuple(range(14)),
                num_steps=self.model["num_steps"],
            )
            actions = np.concatenate([chunk.groups[g] for g in ("left_arm", "right_arm")], axis=1)
            decision = self.selector.prepare(
                velocity,
                actions,
                self.history.copy(),
                request_key=response.request_seq,
                context={"clock": "tt_rtc_source_progress"},
            )
            selected = decision.execution_steps
        self.pending[response.request_seq] = (selected, decision)
        chunk.metadata["train_time_rtc_horizon"] = {
            "selector": self.method,
            "selected_source_steps": selected,
            "clock": "source_progress_including_trimmed_rows",
            **({"ahs": decision.to_dict()} if decision is not None else {}),
        }

    def accept(self, chunk, result, response, now_ns):
        selected, decision = self.pending.pop(response.request_seq)
        if decision is not None:
            self.selector.commit(decision)
        self.selected = selected
        self.active = chunk
        self.origin_ns = now_ns if result.previous_chunk_id is None else chunk.observation_time_ns
        self.last_row = result.trimmed_steps - 1
        delay = self.config["inference"]["train_time_rtc"]["fixed_prefix_steps"]
        boundary = min(max(selected, delay), self.horizon - delay)
        return {
            "horizon_selection": self.method,
            "selected_horizon_steps": selected,
            "request_boundary_policy_steps": boundary,
            "horizon_boundary_clipped": selected != boundary,
        }

    def reject(self, response):
        old = self.pending.pop(response.request_seq, None)
        if old is not None and old[1] is not None:
            self.selector.discard(old[1].request_key)

    def feedback(self, feedback):
        chunk = self.active
        if self.selector is None or chunk is None or feedback.source == "validated_only":
            return
        if feedback.reference_plan_id != chunk.plan_id or feedback.command.plan_id != chunk.plan_id:
            return
        if self.history_source not in (None, feedback.source):
            raise ValueError("Adaptive TT-RTC preview and submitted histories must be separate")
        self.history_source = feedback.source
        row = (feedback.command.monotonic_ns - self.origin_ns) // chunk.dt_ns
        if not self.last_row < row < chunk.horizon_steps:
            return
        # Only submitted source rows enter history; never fill skipped rows.
        target = np.concatenate([chunk.groups[g][row] for g in ("left_arm", "right_arm")])
        self.history = np.concatenate([self.history, target[None].astype(np.float32)])[
            -self.options.history_window :
        ]
        self.last_row = row
