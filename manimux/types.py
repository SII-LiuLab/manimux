from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from manimux.embodiments.end_effector.gripper import GripperState

FloatArray: TypeAlias = NDArray[np.float64]
UInt8Array: TypeAlias = NDArray[np.uint8]
GroupVector: TypeAlias = dict[str, FloatArray]
GroupTrajectory: TypeAlias = dict[str, FloatArray]

ACTION_START_MODES = frozenset({"drop_infer_latency", "first_step_when_ready"})


def _vector_groups(groups: GroupVector, *, label: str) -> GroupVector:
    normalized: GroupVector = {}
    if not groups:
        raise ValueError(f"{label} groups cannot be empty")
    for name, value in groups.items():
        array = np.asarray(value, dtype=np.float64).reshape(-1)
        if array.size == 0 or not np.isfinite(array).all():
            raise ValueError(f"{label} group {name!r} must be non-empty and finite")
        normalized[name] = np.ascontiguousarray(array)
    return normalized


def _trajectory_groups(groups: GroupTrajectory, *, label: str) -> GroupTrajectory:
    normalized: GroupTrajectory = {}
    horizon: int | None = None
    if not groups:
        raise ValueError(f"{label} groups cannot be empty")
    for name, value in groups.items():
        array = np.asarray(value, dtype=np.float64)
        if array.ndim != 2 or not array.shape[0] or not array.shape[1]:
            raise ValueError(f"{label} group {name!r} must have shape (horizon, dim)")
        if not np.isfinite(array).all():
            raise ValueError(f"{label} group {name!r} must be finite")
        if horizon is None:
            horizon = int(array.shape[0])
        elif horizon != int(array.shape[0]):
            raise ValueError(f"{label} groups must share one horizon")
        normalized[name] = np.ascontiguousarray(array)
    return normalized


@dataclass(slots=True)
class RobotState:
    groups: GroupVector
    monotonic_ns: int
    sequence: int
    grippers: dict[str, GripperState] = field(default_factory=dict, kw_only=True)

    def __post_init__(self) -> None:
        self.groups = _vector_groups(self.groups, label="robot state")


@dataclass(slots=True)
class RobotCommand:
    groups: GroupVector
    monotonic_ns: int
    plan_id: str | None

    def __post_init__(self) -> None:
        self.groups = _vector_groups(self.groups, label="robot command")


@dataclass(slots=True)
class SensorFrame:
    name: str
    data: UInt8Array
    capture_monotonic_ns: int
    sequence: int
    depth: FloatArray | None = None  # Optional aligned metric depth from the same capture.
    camera_meta: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        array = np.asarray(self.data, dtype=np.uint8)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("sensor frame must have shape (height, width, 3)")
        self.data = np.ascontiguousarray(array)
        if self.depth is not None:
            self.depth = np.asarray(self.depth, dtype=np.float64)
            if self.depth.shape != self.data.shape[:2]:
                raise ValueError("metric depth must match the RGB image shape")


@dataclass(slots=True)
class ObservationSnapshot:
    state: RobotState
    frames: dict[str, SensorFrame] = field(default_factory=dict)


@dataclass(slots=True)
class InferenceRequest:
    session_id: str
    request_seq: int
    observation_time_ns: int
    deadline_ns: int
    observation: ObservationSnapshot
    instruction: str = ""
    # Explicit because joint and pose conditions can share the same width.
    action_condition_space: str = field(default="joint_position", kw_only=True)


@dataclass(frozen=True, slots=True)
class ActionContext:
    request_seq: int
    observation_time_ns: int
    created_time_ns: int
    # The first time at which a newly decoded action can be executed.  Runtime
    # adapters may use this to discard source waypoints that are already in the
    # past before doing expensive or failure-prone embodiment conversion (IK).
    execution_time_ns: int | None = None
    # Selected embodiment-conversion starting state, independent of observations.
    ik_seed: RobotState | None = None
    # The real state captured with this request; never replaced by a reference.
    observation_state: RobotState | None = None
    ik_seed_source: str | None = None
    max_source_steps: int | None = None
    decode_budget_ms: float | None = None
    independent_groups: bool = False
    # Outgoing runtime rows around execution_time_ns for a waypoint handoff.
    handoff_reference: ActionHorizon | None = None
    # Timestamped accepted joint trajectory; independent of measured model input.
    decode_reference: ActionHorizon | None = None
    tcp_retime_options: dict[str, Any] | None = None
    rtc_prefix_steps: int = 0


@dataclass(slots=True)
class RuntimeTrajectory:
    """Dense samples in the owning ActionChunk's action_space, on an execution clock."""

    start_time_ns: int
    dt_ns: int
    groups: GroupTrajectory
    # Optional executor-only targets on exactly the same grid as groups.
    executor_groups: GroupTrajectory | None = None

    def __post_init__(self) -> None:
        if self.dt_ns <= 0:
            raise ValueError("runtime trajectory dt_ns must be positive")
        self.groups = _trajectory_groups(self.groups, label="runtime trajectory")
        if self.executor_groups is not None:
            self.executor_groups = _trajectory_groups(
                self.executor_groups, label="executor trajectory"
            )
            if self.executor_groups.keys() != self.groups.keys() or any(
                self.executor_groups[g].shape != rows.shape for g, rows in self.groups.items()
            ):
                raise ValueError("Executor trajectory must match the runtime joint grid")

    @property
    def horizon_steps(self) -> int:
        return int(next(iter(self.groups.values())).shape[0])


@dataclass(frozen=True, slots=True)
class AppliedHandoff:
    """Waypoint handoff an adapter used; the timeline verifies it at commit."""

    plan_id: str  # Runtime plan the handoff starts from.
    time_ns: int  # Handoff time; the outgoing plan runs until then.
    reference: GroupVector  # Outgoing command at time_ns used as the decode seed.


@dataclass(slots=True)
class ActionChunk:
    plan_id: str  # Unique identifier for this action plan.
    request_seq: int  # Inference request sequence number.
    observation_time_ns: int  # Monotonic anchor for source step 0, usually observation time.
    created_time_ns: int  # Monotonic time when policy inference finished.
    action_space: str  # Coordinate or command representation of the actions.
    dt_ns: int  # Nanoseconds between consecutive trajectory rows.
    groups: GroupTrajectory  # Per-group arrays shaped (horizon, dimension).
    source_offset_steps: int = 0  # Leading source rows already removed by the adapter.
    metadata: dict[str, object] = field(default_factory=dict)  # Adapter-specific plan details.
    hold_from_step: dict[str, int] = field(default_factory=dict)  # First invalid row by group.
    # Optional denser joint path prepared by an adapter. Source groups/dt/horizon
    # remain the model-side contract used by scheduling, RTC and visualization.
    runtime_trajectory: RuntimeTrajectory | None = None
    handoff: AppliedHandoff | None = None  # Set when the chunk starts from a waypoint handoff.
    # Original pre-IK absolute TCP rows [xyz, qwxyz, gripper], in each group base.
    # Row zero is observation_time_ns; spacing is the original chunk dt_ns.
    # Retain the original grid for timing, matching and recording.
    policy_targets: GroupTrajectory | None = None
    # Runtime handoff may not modify references at/after this protected event.
    handoff_protect_from_ns: int | None = None

    def __post_init__(self) -> None:
        if self.dt_ns <= 0:
            raise ValueError("action chunk dt_ns must be positive")
        if self.source_offset_steps < 0:
            raise ValueError("action chunk source_offset_steps must be non-negative")
        if self.handoff_protect_from_ns is not None and (
            type(self.handoff_protect_from_ns) is not int or self.handoff_protect_from_ns < 0
        ):
            raise ValueError("handoff_protect_from_ns must be a non-negative integer or null")
        self.groups = _trajectory_groups(self.groups, label="action chunk")
        if self.policy_targets is not None:
            self.policy_targets = _trajectory_groups(self.policy_targets, label="policy targets")
            if set(self.policy_targets) != set(self.groups) or any(
                rows.shape[1] != 8 for rows in self.policy_targets.values()
            ):
                raise ValueError("policy targets require one absolute TCP pose/gripper per group")
        if self.runtime_trajectory is not None and set(self.runtime_trajectory.groups) != set(
            self.groups
        ):
            raise ValueError("runtime trajectory groups must match action chunk groups")
        for name, step in self.hold_from_step.items():
            if name not in self.groups or not 0 <= step < self.horizon_steps:
                raise ValueError("invalid action chunk hold_from_step")

    @property
    def horizon_steps(self) -> int:
        return int(next(iter(self.groups.values())).shape[0])


@dataclass(slots=True)
class InferenceResponse:
    session_id: str
    request_seq: int
    finished_time_ns: int
    inference_ms: float
    raw_action: object | None
    error: str | None = None
    observation_time_ns: int = 0
    # Streaming results must retain their own deadline while newer requests arrive.
    deadline_ns: int = 0


@dataclass(slots=True)
class ActionHorizon:
    start_time_ns: int
    dt_ns: int
    plan_id: str
    groups: GroupTrajectory
    hold_groups: tuple[str, ...] = ()
    # Unblended joint reference at start_time_ns for measured tracking checks.
    tracking_groups: GroupVector | None = None
    observation_time_ns: int | None = None
    action_space: str = "joint_position"
    # Original observation, independent of any shift applied to the action grid.
    observation_capture_time_ns: int | None = None

    def __post_init__(self) -> None:
        if self.dt_ns <= 0:
            raise ValueError("action horizon dt_ns must be positive")
        self.groups = _trajectory_groups(self.groups, label="action horizon")

    @property
    def horizon_steps(self) -> int:
        return int(next(iter(self.groups.values())).shape[0])


def copy_group_vector(groups: GroupVector) -> GroupVector:
    return {name: value.copy() for name, value in groups.items()}


def copy_action_chunk(chunk: ActionChunk) -> ActionChunk:
    return ActionChunk(
        plan_id=chunk.plan_id,
        request_seq=chunk.request_seq,
        observation_time_ns=chunk.observation_time_ns,
        created_time_ns=chunk.created_time_ns,
        action_space=chunk.action_space,
        dt_ns=chunk.dt_ns,
        groups={name: values.copy() for name, values in chunk.groups.items()},
        source_offset_steps=chunk.source_offset_steps,
        metadata=dict(chunk.metadata),
        hold_from_step=dict(chunk.hold_from_step),
        runtime_trajectory=(
            None
            if chunk.runtime_trajectory is None
            else RuntimeTrajectory(
                start_time_ns=chunk.runtime_trajectory.start_time_ns,
                dt_ns=chunk.runtime_trajectory.dt_ns,
                groups={
                    name: values.copy() for name, values in chunk.runtime_trajectory.groups.items()
                },
                executor_groups=(
                    None
                    if chunk.runtime_trajectory.executor_groups is None
                    else copy_group_vector(chunk.runtime_trajectory.executor_groups)
                ),
            )
        ),
        handoff=chunk.handoff,
        handoff_protect_from_ns=chunk.handoff_protect_from_ns,
        policy_targets=(
            None
            if chunk.policy_targets is None
            else {name: rows.copy() for name, rows in chunk.policy_targets.items()}
        ),
    )
