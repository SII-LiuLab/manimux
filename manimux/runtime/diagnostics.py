from __future__ import annotations

import numpy as np

from manimux.types import ActionChunk, ActionHorizon, GroupVector


def exception_detail(exc: BaseException, *, depth: int = 3) -> str:
    """Render grouped/chained failures and their component context in one line."""
    text = f"{type(exc).__name__}: {exc}"
    origin = getattr(exc, "manimux_failure", None)
    if origin:
        location = " / ".join(
            str(origin[key]) for key in ("source", "stage", "target") if origin.get(key)
        )
        text = f"[{location}] {text}"
    if depth <= 0:
        return text
    if isinstance(exc, BaseExceptionGroup):
        inner = "; ".join(exception_detail(item, depth=depth - 1) for item in exc.exceptions)
        return f"{type(exc).__name__}: {exc.message} [{inner}]"
    cause = exc.__cause__
    if cause is None and not exc.__suppress_context__:
        cause = exc.__context__
    return text if cause is None else f"{text} <- {exception_detail(cause, depth=depth - 1)}"


def build_command_rejection_payload(
    command, state, *, step, failure_stage, request_seq, limits, error, robot,
):
    """Describe an unsuccessful submission; diagnostic failures never replace its cause."""
    fields = dict(
        step=step, monotonic_ns=command.monotonic_ns, stage=failure_stage,
        plan_id=command.plan_id, request_seq=request_seq,
        attempted_command={name: np.asarray(q).tolist() for name, q in command.groups.items()},
        measured_state={name: np.asarray(q).tolist() for name, q in state.groups.items()},
        measured_time_ns=state.monotonic_ns, limits=limits, error=exception_detail(error),
        dispatch={"dispatch_attempted": False} if failure_stage == "safety_validation" else {},
    )
    try:
        dispatch = dict(getattr(robot, "command_status", lambda: {})() or {})
        fields["channels"] = dispatch.pop("group_channels", {})
        if failure_stage == "robot_dispatch":
            fields.update(stage=dispatch.get("stage", failure_stage), dispatch=dispatch)
        fields["coordinates"] = {
            name: [{"name": c.name, "unit": c.unit} for c in model.coordinates]
            for name, model in getattr(robot.kinematics, "models", {}).items()
        }
    except Exception as diagnostic_error:
        fields["diagnostic_error"] = exception_detail(diagnostic_error)
    return fields


def _vector_payload(groups: GroupVector | None) -> dict[str, list[float]] | None:
    if groups is None:
        return None
    return {name: values.tolist() for name, values in groups.items()}


def build_plan_boundary_payload(
    *,
    step: int,
    monotonic_ns: int,
    blend_anchor_source: str,
    blend_steps: int,
    trimmed_steps: int,
    previous_reference: GroupVector | None,
    previous_command: GroupVector,
    last_command: GroupVector,
    measured: GroupVector,
    chunk: ActionChunk,
    committed: ActionHorizon,
) -> dict[str, object]:
    raw_start = trimmed_steps
    return {
        "step": step,
        "monotonic_ns": monotonic_ns,
        "plan_id": chunk.plan_id,
        "request_seq": chunk.request_seq,
        "action_space": chunk.action_space,
        "blend_anchor_source": blend_anchor_source,
        "blend_steps": blend_steps,
        "trimmed_steps": trimmed_steps,
        "previous_reference": _vector_payload(previous_reference),
        "previous_command": _vector_payload(previous_command),
        "last_command": _vector_payload(last_command),
        "measured": _vector_payload(measured),
        "raw_first": {name: values[raw_start].tolist() for name, values in chunk.groups.items()},
        "committed_first": {name: values[0].tolist() for name, values in committed.groups.items()},
    }
