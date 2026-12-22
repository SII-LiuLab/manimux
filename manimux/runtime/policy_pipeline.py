"""Policy transport and plan admission, without robot or lifecycle ownership."""

import logging
import time
from dataclasses import replace
from functools import partial

from manimux.policies.base import PolicyCompletion
from manimux.policies.response_log import response_log_path, response_log_root
from manimux.runtime.inference import (
    RequestState,
    decode_strategy_action,
    prepare_strategy_chunk,
)
from manimux.runtime.planning import PlanningContext, condition_overlap_fields
from manimux.runtime.reporting import group_action_summary, raw_action_summary
from manimux.runtime.safety import RuntimeState
from manimux.runtime.timeline import CommitResult
from manimux.timing import stage
from manimux.types import RobotState, copy_action_chunk, copy_group_vector

logger = logging.getLogger(__name__)


class PolicyPipeline(PlanningContext):
    """Manage policy requests and admit plans to the shared action timeline.

    The caller supplies observations and command history. No robot, sensor,
    lifecycle operation or hardware command sink is reachable through this API.
    """

    def __init__(
        self, config, *, worker, strategy, adapter, execution, decoder, scheduler,
        session_id, clock, timeline, position_lead, dispatch=None,
    ):
        super().__init__(
            config, strategy=strategy, adapter=adapter, decoder=decoder,
            session_id=session_id, clock=clock, timeline=timeline,
        )
        self._position_lead = position_lead
        self.worker = worker
        self._dispatch = dispatch
        self.execution = execution
        self.scheduler = scheduler

    def begin(self, reporter):
        self.reporter = reporter
        self.policy_completed = False
        self.request_seq = 0
        self.last_submitted_seq = -1
        self.last_deadline_ns = 0
        self.in_flight = False
        self.discard_through = -1
        self.pending_visuals = {}
        self.pending_observations = {}
        self.pending_response = None
        self.accepted_plans = self.rejected_plans = 0
        self.last_inference_ms = None
        self.evidence_root = response_log_root(self._config["policy"])

    @property
    def requires_pause_fence(self):
        return bool(
            self._decoder is not None or self._multi_inflight or self._buffer_responses
            or getattr(self._strategy, "discard_plans_while_paused", False)
        )

    @property
    def discard_on_pause(self):
        settings = self._config["inference"]
        return self.requires_pause_fence or (
            settings["inference_schedule"] == "serial"
            and settings["algorithm"] in {"async", "serial"}
        )

    def discard_pending(self, step):
        if self.pending_response is not None:
            self.reject_response(self.pending_response, "invalidated_by_pause_or_home", step)
            self.pending_response = None

    def fence(self):
        self.discard_through = max(self.discard_through, self.request_seq)
        self.pending_observations.clear()
        self.pending_visuals.clear()

    def rejection_reason(self, response):
        return self._response_rejection_reason(
            response, last_submitted_seq=self.last_submitted_seq,
            last_request_deadline_ns=self.last_deadline_ns,
            discard_responses_through=self.discard_through,
        )

    def _rejected(self, response, reason):
        evidence = response_log_path(self.evidence_root, response.session_id, response.request_seq)
        if evidence is not None and "response_artifacts=" not in reason:
            reason += f"; response_artifacts={evidence}"
        self._strategy.on_response_rejected(replace(response, error=reason))
        self.rejected_plans += 1
        self.pending_visuals.pop(response.request_seq, None)
        return reason

    def reject_response(self, response, reason, step):
        detail = reason
        if reason == "inference_deadline_exceeded":
            deadline = response.deadline_ns or self.last_deadline_ns
            detail += (
                f": finished_time_ns={response.finished_time_ns}, deadline_ns={deadline}, "
                f"late_ms={(response.finished_time_ns - deadline) / 1e6:.3f}"
            )
        detail = self._rejected(response, detail)
        self.pending_observations.pop(response.request_seq, None)
        self.reporter.rejected("inference_rejected", response, step, reason=reason, detail=detail)

    def reject_plan(self, response, reason, step, *, detail=None, gui_reason=None,
                    plan_id=None, **fields):
        error = self._rejected(response, reason if detail is None else detail)
        payload = {"reason": error if detail is None else reason, **fields}
        if detail is not None:
            payload["detail"] = error
        self.reporter.rejected(
            "plan_rejected", response, step, plan_id=plan_id, gui_reason=gui_reason, **payload,
        )

    def _poll(self, state, now_ns, step):
        with stage("worker_poll"):
            response = None if self.worker is None else self.worker.poll()
        if response is not None and logger.isEnabledFor(logging.INFO):
            logger.info(
                "policy_response seq=%d inference_ms=%.1f error=%s raw=%s",
                response.request_seq, response.inference_ms, response.error,
                raw_action_summary(response.raw_action),
            )
        chunk = None
        if self._decoder is not None:
            with stage("decoder_poll"):
                decoded = self._decoder.poll()
            if decoded is not None:
                if response is not None:
                    raise RuntimeError("model response arrived while decode was in flight")
                response, chunk = decoded.response, decoded.chunk
                if chunk is not None:
                    self._decode_forecast.observe(chunk.metadata["decode_stage_ms"])
                if decoded.error is not None:
                    response = replace(response, error=decoded.error)
            elif (response is not None and not isinstance(response.raw_action, PolicyCompletion)
                  and self.rejection_reason(response) is None):
                if self._clock.now_ns() > self.last_deadline_ns:
                    response = replace(response, error="deadline_exceeded_before_decode")
                else:
                    response = self._submit_decode(response, state)
        if self._buffer_responses:
            if response is not None:
                self._buffer_response(response, step)
            response = None
            now_ns = self._clock.now_ns()
            if self.pending_response is not None and self._replacement_ready(now_ns):
                response, self.pending_response = self.pending_response, None
        return response, chunk, now_ns

    def _submit_decode(self, response, state):
        observation = self.pending_observations.pop(response.request_seq, None)
        try:
            context = self._decode_context(response, state, self._clock.now_ns(), observation)
        except ValueError as exc:
            return replace(response, error=f"decode_seed_unavailable:{exc}")
        with stage("decoder_submit"):
            self._decoder.submit(response, context, self.last_deadline_ns)
        self.reporter.decode_submitted(response, context, self._decode_forecast.seconds)
        # Inference remains in flight until both decode partitions have finished.
        return None

    def _buffer_response(self, response, step):
        if response.request_seq == self.last_submitted_seq:
            self.in_flight = False
        reason = self.rejection_reason(response)
        if reason is None and self.pending_response is not None:
            if response.request_seq <= self.pending_response.request_seq:
                reason = "superseded_pending_response"
            else:
                self.reject_response(self.pending_response, "superseded_pending_response", step)
        if reason is None:
            self.pending_response = response
        else:
            self.reject_response(response, reason, step)

    def _accept_response(
        self, response, decoded, state, now_ns, step, last_command, previous_command,
    ):
        if not self._buffer_responses:
            self.in_flight = False
        observation = self.pending_observations.pop(response.request_seq, None)
        visual_fields = self.pending_visuals.get(response.request_seq, {})
        reason = self.rejection_reason(response)
        if reason is not None:
            self.reject_response(response, reason, step)
            return now_ns
        if isinstance(response.raw_action, PolicyCompletion):
            # Preserve the accepted timeline. Only the operator ends the rollout.
            self.policy_completed = True
            self.pending_visuals.pop(response.request_seq, None)
            self.reporter.policy_completed(response.request_seq, step)
            return now_ns
        try:
            started = time.perf_counter_ns()
            with stage("policy_decode"):
                chunk = decoded if decoded is not None else decode_strategy_action(
                    self._strategy, self._adapter, response.raw_action,
                    self._decode_context(response, state, now_ns, observation),
                )
            if decoded is None:
                chunk.metadata["decode_ms"] = (time.perf_counter_ns() - started) / 1e6
        except (TypeError, ValueError) as exc:
            self.reject_plan(response, f"invalid_action:{type(exc).__name__}:{exc}", step)
            return self._clock.now_ns()
        now_ns = self._clock.now_ns()
        if chunk.action_space != self._timeline.action_space:
            reason = (
                "invalid_action:canonical action_space must be "
                f"{self._timeline.action_space!r}, got {chunk.action_space!r}"
            )
            self.reject_plan(
                response, reason, step, detail=reason, gui_reason="invalid_action_space",
            )
            return now_ns
        canonical_raw = copy_action_chunk(chunk)
        evidence = response_log_path(self.evidence_root, response.session_id, response.request_seq)
        if evidence is not None:
            chunk.metadata["provider_response_dir"] = str(evidence)
        if not self._prepare_at_commit:
            try:
                with stage("strategy_prepare_chunk"):
                    chunk = prepare_strategy_chunk(
                        self._strategy, chunk=chunk, response=response, now_ns=now_ns,
                    )
            except (TypeError, ValueError) as exc:
                self.reject_plan(
                    response, f"invalid_strategy_chunk:{type(exc).__name__}:{exc}", step,
                )
                return now_ns
        logger.info(
            "action_decoded seq=%d plan=%s source_offset=%d dt_ms=%.3f groups=%s",
            chunk.request_seq, chunk.plan_id, chunk.source_offset_steps,
            chunk.dt_ns / 1e6, group_action_summary(chunk.groups),
        )
        previous_reference = self._timeline.sample(now_ns)
        commit = self._strategy.commit_settings(
            response=response, measured=state.groups, last_command=last_command,
        )
        # Step IK computes the anchor by FK. Include that work in the handoff
        # clock just as PreviewPlanner does. Candidate selectors keep their own
        # selection timestamp and their separate admission-age check.
        anchor = (
            self.execution.reference_from_joints(commit.current_command)
            if self._selector is None else None
        )
        now_ns = admission_ns = self._clock.now_ns()
        handoff_diagnostics = {}
        if self._source_expired(chunk, now_ns, commit):
            result = CommitResult(False, "no_future_horizon")
        else:
            with stage("timeline_commit"):
                try:
                    if self._selector is not None:
                        chunk = self._selector.select_chunk(chunk=chunk, now_ns=now_ns)
                        canonical_raw = copy_action_chunk(chunk)
                    if self._prepare_at_commit:
                        chunk = prepare_strategy_chunk(
                            self._strategy, chunk=chunk, response=response, now_ns=now_ns,
                        )
                    chunk = self._prepare_handoff(
                        chunk, now_ns, state, commit, last_command, previous_command,
                    )
                except (TypeError, ValueError) as exc:
                    if hasattr(exc, "diagnostics"):
                        handoff_diagnostics["handoff_match"] = exc.diagnostics
                    result = CommitResult(
                        False, f"invalid_strategy_chunk:{type(exc).__name__}:{exc}",
                    )
                else:
                    if anchor is None:
                        anchor = self.execution.reference_from_joints(commit.current_command)
                    admission_ns = self._clock.now_ns()
                    now_ns = self._plan_action_time(now_ns, admission_ns)
                    admit = partial(
                        self._commit_chunk,
                        chunk, response, now_ns=now_ns, admission_ns=admission_ns,
                        commit=commit, anchor=anchor,
                        last_command=last_command, previous_command=previous_command,
                    )
                    result = (
                        admit() if self._dispatch is None
                        else self._dispatch.commit_plan(chunk, now_ns, admit)
                    )
        if not result.accepted:
            self._reject_commit(response, chunk, result, step, handoff_diagnostics)
            return now_ns
        self.accepted_plans += 1
        self.last_inference_ms = response.inference_ms
        latency_ms = result.timeline_latency_ns / 1e6
        chunk.metadata.update(
            observation_to_commit_ms=latency_ms, timeline_latency_ms=latency_ms,
            blend_mode=self._config["inference"].get("blend_mode", "linear"),
            time_trimmed_steps=result.time_trimmed_steps,
            handoff_skipped_steps=result.handoff_skipped_steps,
        )
        if result.sigmoid_smooth is not None:
            chunk.metadata["sigmoid_smooth"] = result.sigmoid_smooth
        canonical_raw.metadata["observation_to_commit_ms"] = latency_ms
        committed = self._timeline.active_horizon()
        self.reporter.record_plan(canonical_raw, chunk, committed, result)
        with stage("strategy_feedback"):
            fields = self._strategy.on_plan_accepted(
                chunk=chunk, result=result, response=response, now_ns=now_ns,
            )
        self.reporter.plan_accepted(
            response, chunk, committed, result, fields, visual_fields,
            step=step, admission_ns=admission_ns, commit=commit,
            previous_reference=previous_reference, previous_command=previous_command,
            last_command=last_command, measured=state.groups,
        )
        self.pending_visuals.pop(response.request_seq, None)
        return now_ns

    def _reject_commit(self, response, chunk, result, step, diagnostics):
        detail = result.reason
        if result.reason == "plan_too_old":
            diagnostics = {
                "observation_to_commit_ms": result.timeline_latency_ns / 1e6,
                "max_plan_age_ms": self._config["inference"]["max_plan_age_s"] * 1000,
                "inference_ms": response.inference_ms,
            }
            detail += (
                f": observation_to_commit_ms={diagnostics['observation_to_commit_ms']:.3f} exceeds "
                f"max_plan_age_ms={diagnostics['max_plan_age_ms']:.3f}; "
                f"inference_ms={response.inference_ms:.3f}"
            )
        self.reject_plan(response, result.reason, step, detail=detail,
                         plan_id=chunk.plan_id, **diagnostics)

    def _submit(self, snapshot, now_ns, runtime_state, step):
        if (self.policy_completed or self.worker is None or not self.worker.is_alive
                or (self.requires_pause_fence and runtime_state != RuntimeState.RUNNING)):
            return
        with stage("policy_schedule"):
            submission = self.scheduler.build_submission(
                self._strategy, session_id=self._session_id, request_seq=self.request_seq + 1,
                now_ns=now_ns, snapshot=snapshot, adapter=self._adapter, timeline=self._timeline,
                runtime_state=runtime_state,
                request_state=RequestState(
                    in_flight=self.in_flight, last_submitted_seq=self.last_submitted_seq,
                    last_deadline_ns=self.last_deadline_ns, multi_flight=self._multi_inflight,
                    expected_decode_ns=round(self._decode_forecast.seconds * 1e9),
                ),
            )
        if submission is None:
            return
        with stage("policy_prepare"):
            prepared = self._adapter.prepare_request(submission.request)
        self.request_seq = submission.request.request_seq
        # Streaming adapters use execution-reference seeds. Coalesced requests
        # can disappear without a reply, so never retain their joint snapshots.
        if not self._multi_inflight:
            observation = prepared.observation.state
            self.pending_observations[self.request_seq] = RobotState(
                copy_group_vector(observation.groups),
                observation.monotonic_ns,
                observation.sequence,
            )
        with stage("worker_submit"):
            self.worker.submit_latest(prepared)
        logger.info(
            "inference_submitted seq=%d observation_ns=%d deadline_ns=%d state_seq=%d cameras=%s",
            self.request_seq, prepared.observation_time_ns, prepared.deadline_ns,
            snapshot.state.sequence,
            {name: {"sequence": frame.sequence, "capture_ns": frame.capture_monotonic_ns}
             for name, frame in snapshot.frames.items()},
        )
        self.in_flight = True
        self.last_submitted_seq, self.last_deadline_ns = self.request_seq, prepared.deadline_ns
        self.scheduler.on_submitted(now_ns)
        active = self._timeline.active_horizon()
        fields = {
            "runtime": self._strategy.name,
            "horizon_steps": self._config["policy"]["horizon_policy_steps"],
            "active_chunk_id": (
                None if self._timeline.accepted_request_seq < 0
                else self._timeline.accepted_request_seq
            ),
            "active_chunk_index": self._timeline.cursor(now_ns),
            "active_horizon_steps": 0 if active is None else active.horizon_steps,
            **submission.event_fields,
        }
        if submission.event_fields.get("conditioned", False):
            fields.update(condition_overlap_fields(
                submission.event_fields, self._config["policy"]["horizon_policy_steps"],
            ))
        self.pending_visuals[self.request_seq] = fields
        if self._multi_inflight:
            while len(self.pending_visuals) > 128:
                self.pending_visuals.pop(next(iter(self.pending_visuals)))
        self.reporter.submitted(submission, fields, step)

    def advance(self, snapshot, *, now_ns, runtime_state, step, last_command, previous_command):
        response, decoded, now_ns = self._poll(snapshot.state, now_ns, step)
        if response is not None:
            now_ns = self._accept_response(
                response, decoded, snapshot.state, now_ns, step, last_command, previous_command,
            )
        self._submit(snapshot, now_ns, runtime_state, step)
        self.reporter.strategy_events(self._strategy, step)

    def admit_motion(self, *, now_ns, last_command):
        dispatch = self._dispatch
        if dispatch is None:
            return
        motion = dispatch.take_motion(self.request_seq + 1, now_ns)
        if motion is None:
            return
        self.request_seq += 1
        admit = partial(
            self._timeline.commit,
            motion, now_ns=now_ns, max_plan_age_ns=None,
            current_command=last_command, blend_steps=0, retain_terminal_target=True,
        )
        result = dispatch.commit_plan(motion, now_ns, admit)
        if result.accepted:
            self.accepted_plans += 1
        else:
            self.rejected_plans += 1
            dispatch.motion_rejected(f"motion_plan_rejected:{result.reason}")
        self.reporter.motion_plan(motion, result, self._timeline.active_horizon())
