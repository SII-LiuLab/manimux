"""Fixed execution boundaries shared by conditioned and ordinary predictions.

Request at K-d, buffer early responses to K, and hold the terminal target if late.
The request builder owns conditioning; this schedule never fabricates a prefix.
"""

from manimux.runtime.inference import CommitSettings
from manimux.runtime.safety import RuntimeState
from manimux.types import copy_group_vector


class FixedOverlapSchedule:
    hold_last_step = True
    allow_retimed_suffix = True
    buffer_responses = True

    def __init__(self, config):
        self._handoff_deadlines = {}
        super().__init__(config)

    def reset(self):
        super().reset()
        self._handoff_deadlines.clear()

    def replacement_ready(self, *, now_ns):
        active = self._active
        return active is None or now_ns >= active.start_ns + active.steps * active.dt_ns

    def build_submission(self, **arguments):
        self._require_profile()
        if arguments["runtime_state"] != RuntimeState.RUNNING or self._requests:
            return None
        now_ns = arguments["now_ns"]
        active = self._active
        prefix = cursor = 0
        boundary_ns = None
        missed_trigger = False
        if active is not None:
            cursor = arguments["timeline"].cursor(now_ns)
            trigger = active.steps - self._prefix_steps
            if cursor < trigger:
                return None
            boundary_ns = active.start_ns + active.steps * active.dt_ns
            if cursor == trigger:
                prefix = self._prefix_steps
            else:
                # Finish K before recovery. Do not shift an already missed
                # overlap window or silently change the prediction's row offset.
                if now_ns < boundary_ns:
                    return None
                missed_trigger = True
        submission = self._overlap_submission(arguments, prefix, cursor)
        submission.event_fields.update(
            executed_steps=0 if active is None else active.source_offset + cursor,
            horizon_schedule="fixed_overlap",
            consumed_policy_rows=cursor,
            overlap_policy_steps=prefix,
            planned_handoff_time_ns=boundary_ns,
            missed_overlap_trigger=missed_trigger,
        )
        self._remember(submission, now_ns, prefix)
        self._handoff_deadlines[submission.request.request_seq] = boundary_ns
        return submission

    def _offset(self, mark):
        if mark.reference_plan != (None if self._active is None else self._active.plan_id):
            raise ValueError("Fixed-overlap response refers to a replaced plan")
        # Late responses are retimed after a hold at K, not cropped by wall time.
        return mark.forecast

    def select_chunk(self, *, chunk, now_ns):
        if not self.replacement_ready(now_ns=now_ns):
            raise ValueError("Fixed-overlap response must wait until K")
        selected = self._select_execution_chunk(chunk=chunk, now_ns=now_ns)
        selected.metadata[self.overlap_metadata] = {
            "selector": self._method,
            "clock": "executable_suffix",
            "horizon_schedule": "fixed_overlap",
            "selected_horizon_steps": selected.horizon_steps,
            "discarded_prefix_steps": selected.source_offset_steps,
            "request_boundary_policy_steps": selected.horizon_steps - self._prefix_steps,
        }
        return selected

    def commit_settings(self, *, response, measured, last_command):
        return CommitSettings(copy_group_vector(last_command), 0, "last_command")

    def _after_accept(self, mark, now_ns, fields):
        boundary_ns = self._handoff_deadlines.pop(mark.sequence)
        fields.update(
            horizon_selection=self._method,
            horizon_schedule="fixed_overlap",
            discarded_prefix_steps=mark.forecast,
            request_boundary_policy_steps=self._active.steps - self._prefix_steps,
            planned_handoff_time_ns=boundary_ns,
            late_handoff_ms=0.0 if boundary_ns is None else max(0, now_ns - boundary_ns) / 1e6,
            request_to_commit_ms=(now_ns - mark.started_ns) / 1e6,
        )

    def on_response_rejected(self, response):
        super().on_response_rejected(response)
        self._handoff_deadlines.pop(response.request_seq, None)
