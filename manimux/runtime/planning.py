"""Hardware-free planning context shared by rollout and warmup.

Both callers supply the same resolved configuration and isolated planning state.
No device, recorder or dispatch operation belongs in this layer.
"""

from dataclasses import replace

from manimux.policies.base import action_interval
from manimux.policy_adapter.pose_output import POSE_SPACE
from manimux.runtime.decode_forecast import DecodeForecast
from manimux.runtime.ik import step_ik_enabled
from manimux.runtime.inference import StrategyChunkSelector
from manimux.runtime.timeline import ActionTimeline
from manimux.types import ActionContext, RobotState


def condition_overlap_fields(fields: dict, horizon_steps: int) -> dict[str, int]:
    """RoboGUI/record overlap of a conditioned submission, in source policy rows.

    RTC conditions on the unexecuted remainder and freezes its forecast delay
    (ChunkTrust RTC reports that budget as frozen_budget). PAINT conditions only
    on its delay prefix.
    """
    if "vlash_delay_steps" in fields:
        return {"conditioned_overlap_steps": 0, "frozen_steps": 0}
    if "delay_steps" in fields:
        delay = max(0, int(fields["delay_steps"]))
        return {"conditioned_overlap_steps": delay, "frozen_steps": delay}
    return {
        "conditioned_overlap_steps": max(0, horizon_steps - int(fields.get("executed_steps", 0))),
        "frozen_steps": int(fields.get("frozen_budget", fields.get("forecast_delay", 0))),
    }


def validate_adapter_contract(config, adapter):
    """Validate adapter capabilities before constructing a worker or any device connection."""
    settings = config["inference"]
    algorithm, schedule = settings["algorithm"], settings["inference_schedule"]
    composed = (
        (settings.get("temporal_ensemble") or {}).get("enabled", False)
        or (algorithm == "act_temporal_ensemble" and schedule == "serial")
        or (algorithm in {"aac", "autohorizon"} and schedule != "serial")
    )
    if composed and not getattr(adapter, "supports_candidate_decoding", False):
        raise ValueError("inference composition requires complete absolute-joint decoding")
    multi = schedule == "multi_inflight"
    if multi and not getattr(adapter, "supports_multi_inflight", False):
        raise ValueError("multi_inflight requires an adapter with streaming-safe decoding")
    seed_source = getattr(adapter, "decode_seed_source", "execution_reference")
    if multi and seed_source != "execution_reference":
        raise ValueError("multi_inflight does not retain request-observation decode seeds")
    if seed_source not in {"execution_reference", "observation_state"}:
        raise ValueError(
            "adapter decode_seed_source must be 'execution_reference' or "
            f"'observation_state', got {seed_source!r}"
        )
    if settings["independent_group_decoding"] and not getattr(
        adapter, "supports_independent_group_decode", False,
    ):
        raise ValueError("adapter does not support independent group decoding")
    if settings["handoff"] == "waypoint":
        if not getattr(adapter, "supports_waypoint_handoff", False):
            raise ValueError("adapter does not support waypoint handoff")
        if seed_source != "execution_reference":
            raise ValueError("waypoint handoff requires an execution_reference IK seed")


class PlanningContext:
    def __init__(self, config, *, strategy, adapter, decoder, session_id, clock):
        self._config, self._strategy, self._adapter = config, strategy, adapter
        self._decoder, self._session_id, self._clock = decoder, session_id, clock
        self._step_ik = step_ik_enabled(config)
        self._control_dt_ns = int(1e9 / config["robot"]["control_hz"])
        self._decode_seed_source = getattr(adapter, "decode_seed_source", "execution_reference")
        inference = config["inference"]
        self._decode_forecast = DecodeForecast(
            floor_s=inference["expected_decode_s"], size=inference["decode_forecast_size"],
            mode=inference["decode_forecast_mode"],
        )
        self._multi_inflight = inference["inference_schedule"] == "multi_inflight"
        self._min_execute_steps = inference.get("min_plan_hold_policy_steps", 0)
        self._selector = strategy if isinstance(strategy, StrategyChunkSelector) else None
        # Time-dependent preparation must share the handoff clock with Timeline.
        # Other strategies (e.g. dispatch previews) prepare before commit_settings.
        self._prepare_at_commit = (
            self._selector is not None or self._min_execute_steps > 0
            or getattr(strategy, "prepare_at_commit", False)
        )
        self._timeline = self._build_timeline()

    def _commit_chunk(
        self, chunk, response, *, now_ns, admission_ns, commit, anchor,
        last_command, previous_command,
    ):
        settings = self._config["inference"]
        return self._timeline.commit(
            chunk,
            now_ns=now_ns,
            observation_capture_time_ns=response.observation_time_ns,
            admission_time_ns=admission_ns,
            max_plan_age_ns=int(settings["max_plan_age_s"] * 1e9),
            current_command=anchor,
            blend_steps=commit.blend_steps,
            command_velocity={
                name: (last_command[name] - previous_command[name]) / (self._control_dt_ns / 1e9)
                for name in last_command
            },
            handoff_skip_steps=settings["handoff_skip_steps"],
        )

    def _plan_action_time(self, aligned_time_ns: int, admission_time_ns: int) -> int:
        """Return the action-grid time for the selected chunk."""
        settings = self._config["inference"]
        if (
            settings["algorithm"] in {"chunktrust_ahs", "chunktrust_ahs_rtc"}
            and settings["action_start_mode"] == "first_step_when_ready"
        ):
            # ChunkTrust selects a prefix from rows, then plays it when ready.
            return admission_time_ns
        return aligned_time_ns

    def _build_timeline(self) -> ActionTimeline:
        return ActionTimeline(
            ({name: 8 for name in self._config["robot"]["group_dims"]}
             if self._step_ik else self._config["robot"]["group_dims"]),
            action_space=POSE_SPACE if self._step_ik else "joint_position",
            max_source_steps=self._config["inference"]["max_chunk_policy_steps"],
            blend_mode=self._config["inference"].get("blend_mode", "linear"),
            gripper_indices=((self._config["executor"].get("smooth") or {}).get(
                "gripper") or {}).get("group_indices", {}),
            action_start_mode=self._config["inference"]["action_start_mode"],
            start_first_plan_at_commit=(
                self._config["inference"]["request_trigger"] == "progress"
                or getattr(self._strategy, "start_first_plan_at_commit", False)
            ),
            allow_retimed_suffix=getattr(self._strategy, "allow_retimed_suffix", False),
            hold_last_step=(
                (
                    self._config["inference"]["inference_schedule"] == "serial"
                    and self._config["inference"]["algorithm"] in {"async", "serial"}
                )
                or getattr(self._strategy, "hold_last_step", False)
            ),
        )

    def _decode_seed(
        self,
        state: RobotState,
        now_ns: int,
        observation_state: RobotState | None = None,
        *,
        seed_time_ns: int | None = None,
    ) -> tuple[int, RobotState, str]:
        """Expected plan start and IK seed for a process decode.

        The adapter may declare an exact seed time independently of its source.
        Complete Tianji chunks use observation time; waypoint suffixes use the
        aligned handoff time. Neither choice changes the request observation.
        """
        if self._step_ik:
            return now_ns, state, "measured_state"
        expected_decode_s = self._decode_forecast.seconds
        start_ns = now_ns + int(expected_decode_s * 1e9)
        if self._decode_seed_source == "observation_state":
            if observation_state is None:
                raise ValueError("request observation state is unavailable for action decoding")
            return start_ns, observation_state, "observation_state"
        if seed_time_ns is not None:
            groups = self._timeline.sample_runtime(seed_time_ns)
            if groups is not None:
                seed = RobotState(groups, seed_time_ns, state.sequence)
                return start_ns, seed, "active_reference"
            if (
                observation_state is not None
                and seed_time_ns == observation_state.monotonic_ns
            ):
                return start_ns, observation_state, "observation_state"
            raise ValueError("no reference covers the requested IK seed time")
        remaining_ns = self._timeline.remaining_ns(now_ns)
        if expected_decode_s > 0 and remaining_ns > 0:
            reference = self._timeline.sample(min(start_ns, now_ns + remaining_ns))
            if reference is not None:
                return start_ns, RobotState(reference, start_ns, state.sequence), "active_reference"
        return start_ns, state, "measured_state"

    def _decode_context(self, response, state, now_ns, observation_state) -> ActionContext:
        """Keep observations intact and resolve the final IK seed once, before decoding."""
        start_ns = now_ns + int(self._decode_forecast.seconds * 1e9)
        handoff_reference = None
        if self._config["inference"]["handoff"] == "waypoint" and self._strategy.decode_handoff(
            response=response
        ):
            start_ns += int(self._config["inference"]["handoff_margin_s"] * 1e9)
            handoff_reference = self._timeline.handoff_reference(
                start_ns, round(action_interval(self._config["policy"]) * 1e9)
            )
        context = ActionContext(
            request_seq=response.request_seq,
            observation_time_ns=response.observation_time_ns,
            created_time_ns=response.finished_time_ns,
            execution_time_ns=(
                start_ns
                if self._config["inference"]["action_start_mode"] == "drop_infer_latency"
                and (self._decoder is not None
                     or self._strategy.name in {"async", "serial", "rtc", "train_time_rtc"})
                else None
            ),
            observation_state=observation_state,
            decode_reference=(
                self._timeline.active_horizon()
                if getattr(self._adapter, "uses_decode_reference", False) else None
            ),
            handoff_reference=handoff_reference,
            max_source_steps=self._config["inference"]["max_chunk_policy_steps"],
            independent_groups=self._config["inference"]["independent_group_decoding"],
            decode_budget_ms=(
                self._config["inference"]["decode_budget_ms"]
                if self._config["inference"]["independent_group_decoding"] else None
            ),
        )
        _, seed, source = self._decode_seed(
            state, now_ns, observation_state,
            seed_time_ns=self._adapter.decode_seed_time_ns(context),
        )
        return replace(context, ik_seed=seed, ik_seed_source=source)

    def _response_rejection_reason(
        self, response, *, last_submitted_seq, last_request_deadline_ns,
        discard_responses_through,
    ) -> str | None:
        # A completed response can wait while a newer request is still in flight.
        # Its own deadline and the last accepted sequence remain authoritative.
        latest_completed = self._multi_inflight or self._min_execute_steps > 0
        if response.error is not None:
            return response.error
        if response.session_id != self._session_id:
            return "session_mismatch"
        if response.request_seq <= discard_responses_through:
            return "invalidated_by_pause_or_home"
        if not latest_completed and response.request_seq < last_submitted_seq:
            return "superseded_response"
        if latest_completed and response.request_seq <= self._timeline.accepted_request_seq:
            return "stale_request_seq"
        deadline = response.deadline_ns if latest_completed else last_request_deadline_ns
        if response.finished_time_ns > deadline:
            return "inference_deadline_exceeded"
        if latest_completed and self._clock.now_ns() > response.deadline_ns:
            return "deadline_exceeded_before_decode"
        if response.raw_action is None:
            return "missing_action"
        return None
