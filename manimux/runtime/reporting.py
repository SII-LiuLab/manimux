"""Render rollout evidence and RoboGUI output without advancing runtime state."""

import logging
from collections.abc import Mapping, Sequence

import numpy as np

from manimux.runtime.diagnostics import build_plan_boundary_payload
from manimux.runtime.executors import SmoothExecutor
from manimux.timing import stage

logger = logging.getLogger(__name__)


def _action_value(value: object) -> object:
    try:
        array = np.asarray(value)
    except Exception:  # noqa: BLE001 - diagnostics must never alter execution
        return type(value).__name__
    if array.dtype.kind not in "biuf" or array.size > 16:
        return {"type": type(value).__name__, "shape": list(array.shape)}
    return np.round(array.astype(float), 5).tolist()


def _action_step(step: object) -> object:
    if not isinstance(step, Mapping):
        return _action_value(step)
    return {str(key): _action_value(value) for key, value in step.items()}


def raw_action_summary(raw: object) -> dict[str, object]:
    """Log untrusted output without preempting adapter validation and rejection."""
    try:
        return _summarize_action(raw)
    except Exception:  # noqa: BLE001 - malformed diagnostics must not abort the control loop
        return {"type": type(raw).__name__, "invalid_summary": True}


def _summarize_action(raw: object) -> dict[str, object]:
    actions = raw.get("actions") if isinstance(raw, Mapping) and "actions" in raw else raw
    if isinstance(raw, Mapping) and raw.get("format") in {"joint", "pose"}:
        if not isinstance(actions, Mapping):
            return {"type": raw["format"], "invalid_groups": type(actions).__name__}
        return {"type": raw["format"], "groups": group_action_summary(actions)}
    if isinstance(actions, Sequence) and not isinstance(actions, str | bytes):
        if not actions:
            return {"type": type(raw).__name__, "steps": 0}
        return {
            "type": type(raw).__name__, "steps": len(actions),
            "first": _action_step(actions[0]), "last": _action_step(actions[-1]),
        }
    return {"type": type(raw).__name__}


def group_action_summary(groups: Mapping[str, object]) -> dict[str, object]:
    summary: dict[str, object] = {}
    for name, values in groups.items():
        rows = np.asarray(values)
        fields: dict[str, object] = {"shape": list(rows.shape)}
        if rows.ndim == 2 and rows.size:
            fields.update(first=_action_value(rows[0]), last=_action_value(rows[-1]))
        summary[name] = fields
    return summary


class RolloutReporter:
    """One presentation owner for policy plans and local motion plans."""

    def __init__(self, recorder, robogui, *, runtime, schedule):
        self.recorder, self.robogui = recorder, robogui
        self.runtime, self.schedule = runtime, schedule

    def rejected(self, kind, response, step, *, plan_id=None, gui_reason=None, **payload):
        logger.warning("%s seq=%d reason=%s", kind, response.request_seq,
                       payload.get("detail", payload["reason"]))
        self.recorder.event(
            kind, request_seq=response.request_seq,
            **({"plan_id": plan_id} if plan_id is not None else {}), **payload,
        )
        if gui_reason is not None:
            payload["reason"] = gui_reason
        with stage("robogui_publish_event"):
            self.robogui.publish_event(kind, step=step, chunk_id=response.request_seq,
                                       metadata=payload)

    def decode_submitted(self, response, context, forecast_s):
        seed, start = context.ik_seed, context.execution_time_ns
        handoff = context.handoff_reference
        self.recorder.event(
            "decode_submitted", request_seq=response.request_seq,
            seed_time_ns=seed.monotonic_ns, seed_source=context.ik_seed_source,
            expected_start_ns=start, handoff_plan_id=None if handoff is None else handoff.plan_id,
            seed_to_expected_start_ms=None if start is None else (start - seed.monotonic_ns) / 1e6,
            expected_decode_ms=round(forecast_s * 1e3, 3),
        )

    def record_plan(self, canonical_raw, chunk, committed, result):
        logger.info("plan_accepted seq=%d plan=%s trimmed=%d committed_steps=%d",
                    chunk.request_seq, chunk.plan_id, result.trimmed_steps, committed.horizon_steps)
        self.recorder.record_plan(
            canonical_raw=canonical_raw, infra_output=chunk, committed=committed,
        )

    def plan_accepted(
        self, response, chunk, committed, result, fields, visual_fields, *, step,
        admission_ns, commit, previous_reference, previous_command, last_command, measured,
    ):
        self.recorder.event("plan_accepted", plan_id=chunk.plan_id,
                            request_seq=chunk.request_seq, **chunk.metadata, **fields)
        with stage("plan_boundary_diagnostics"):
            self.recorder.event("plan_boundary", **build_plan_boundary_payload(
                step=step, monotonic_ns=admission_ns, blend_anchor_source=commit.anchor_source,
                blend_steps=commit.blend_steps, trimmed_steps=result.trimmed_steps,
                previous_reference=previous_reference, previous_command=previous_command,
                last_command=last_command, measured=measured, chunk=chunk, committed=committed,
            ))
        with stage("robogui_publish_plan"):
            self.robogui.publish_plan(chunk, response.inference_ms, committed=committed, metadata={
                "runtime": self.runtime, "inference_schedule": self.schedule,
                "raw_horizon_steps": chunk.horizon_steps,
                "committed_horizon_steps": committed.horizon_steps,
                "time_trimmed_steps": result.time_trimmed_steps,
                "handoff_skipped_steps": result.handoff_skipped_steps,
                "timeline_latency_ms": result.timeline_latency_ns / 1e6,
                "decode_stage_ms": chunk.metadata.get("decode_stage_ms"),
                "previous_chunk_id": result.previous_chunk_id,
                "previous_chunk_index": result.previous_chunk_index,
                "previous_chunk_horizon_steps": result.previous_chunk_horizon_steps,
                "superseded_steps": max(
                    0, result.previous_chunk_horizon_steps - result.previous_chunk_index,
                ),
                **visual_fields, **fields,
                "trimmed_steps": result.trimmed_steps,
            })

    def policy_completed(self, request_seq, step):
        self.recorder.event("policy_completed", request_seq=request_seq)
        self.robogui.publish_event("policy_completed", step=step, chunk_id=request_seq, metadata={})

    def submitted(self, submission, fields, step):
        request_seq = submission.request.request_seq
        self.recorder.event(
            "inference_submitted", request_seq=request_seq, **submission.event_fields,
        )
        with stage("robogui_publish_event"):
            self.robogui.publish_event("inference_submitted", step=step,
                                       chunk_id=request_seq, metadata=fields)

    def strategy_events(self, strategy, step):
        for kind, fields in strategy.take_runtime_events(step=step):
            self.recorder.event(kind, **fields)
            with stage("robogui_publish_event"):
                self.robogui.publish_event(kind, step=step, metadata=fields)

    def motion_plan(self, motion, result, committed):
        if result.accepted:
            self.recorder.record_plan(
                canonical_raw=motion, infra_output=motion, committed=committed,
            )
            self.recorder.event("plan_accepted", plan_id=motion.plan_id,
                                request_seq=motion.request_seq, **motion.metadata)
            self.robogui.publish_plan(motion, 0.0, committed=committed,
                                      metadata={**motion.metadata, "runtime": "agent_motion"})
        else:
            self.recorder.event("plan_rejected", request_seq=motion.request_seq,
                                reason=result.reason, **motion.metadata)

    def preview(self, warmup, step, episode_metadata):
        preview = warmup.take_preview()
        if preview is not None:
            chunk, inference_ms, fields = preview
            with stage("robogui_publish_plan"):
                self.robogui.publish_plan(chunk, inference_ms, metadata={
                    **fields, **self._warmup_context(episode_metadata),
                })

    def _warmup_context(self, metadata):
        return {"episode_id": metadata["episode_id"], "run_dir": metadata["run_dir"],
                "runtime": self.runtime}

    def warmup_events(self, warmup, before, status, step, episode_metadata):
        for kind, fields in warmup.take_events():
            self.recorder.event(kind, **fields)
            logger.info("%s %s", kind, fields)
            with stage("robogui_publish_event"):
                self.robogui.publish_event(kind, step=step, metadata={
                    **fields, **self._warmup_context(episode_metadata),
                })
        if status != before:
            self.recorder.update_metadata(warmup=status)
        episode_metadata["warmup"] = status
        self.robogui.set_state_metadata(episode_metadata)

    def executed(self, result, executor, *, smooth, step, now_ns):
        status, command, reference = result.ik_status, result.command, result.reference
        if status is not None:
            if not status["success"]:
                self.recorder.event("step_ik_hold", step=step, **status)
            elif any(group["limited"] for group in status.get("groups", {}).values()):
                self.recorder.event("step_ik_limited", step=step, **status)
        clips = getattr(executor, "gripper_clip_diagnostics", {})
        if clips:
            self.recorder.event("gripper_clipped", executor="direct", stage="executor", step=step,
                                monotonic_ns=command.monotonic_ns, plan_id=reference.plan_id,
                                groups=clips)
        if isinstance(executor, SmoothExecutor) and (
            smooth["release_guard"] is not None or executor.uses_close_latch
        ):
            self.recorder.event("gripper_decision", step=step, monotonic_ns=now_ns,
                                plan_id=reference.plan_id, groups=executor.gripper_diagnostics)
