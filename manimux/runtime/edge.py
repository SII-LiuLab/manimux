from __future__ import annotations

import logging
import re
import time
import uuid
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from manimux.clock import Clock, SystemClock
from manimux.configuration import initial_pose_targets
from manimux.embodiments.layout import action_contract_group_indices
from manimux.embodiments.robot import RobotBase, build_robot
from manimux.embodiments.robot.release import observe_release
from manimux.embodiments.sensor import build_sensor
from manimux.embodiments.sensor.reader import SensorReader
from manimux.evaluation.identity import rollout_identity
from manimux.evaluation.rubric import evaluation_parameters
from manimux.failures import failure_context
from manimux.policies import ActionDecoderClient, PolicyCapabilities, metadata_mismatches
from manimux.policies.worker import PolicyWorkerClient
from manimux.policy_adapter import build_policy_adapter
from manimux.recording import EpisodeRecorder
from manimux.recording.provenance import state_evidence
from manimux.robogui import RoboGUIBridge
from manimux.runtime.diagnostics import build_command_rejection_payload, exception_detail
from manimux.runtime.dispatch import DispatchStrategy, DispatchWarmupStrategy, PolicyDispatch
from manimux.runtime.episode import EpisodeContext
from manimux.runtime.execution import ExecutionPipeline, build_executor
from manimux.runtime.executors import Executor
from manimux.runtime.feedback import notify_command_feedback
from manimux.runtime.ik import step_ik_enabled, validate_ik_config
from manimux.runtime.inference import (
    DefaultChunkStrategy,
    InferenceStrategy,
    build_inference_strategy,
    seed_strategy_warmup,
)
from manimux.runtime.lifecycle import OperationStatus, ShutdownStatus
from manimux.runtime.planning import build_timeline, validate_adapter_contract
from manimux.runtime.policy_pipeline import PolicyPipeline
from manimux.runtime.position_lead import build_position_lead
from manimux.runtime.reporting import RolloutReporter
from manimux.runtime.safety import RuntimeState, SafetyGuard
from manimux.runtime.scheduling import RequestScheduler
from manimux.runtime.warmup import PolicyWarmup
from manimux.timing import LoopTiming, stage
from manimux.types import (
    GroupVector,
    ObservationSnapshot,
    RobotCommand,
    RobotState,
    copy_group_vector,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RunResult:
    """Runtime completion only; human task outcomes are stored separately."""

    episode_dir: Path
    steps: int
    accepted_plans: int
    rejected_plans: int
    run_completed: bool
    terminal_reason: str


def _next_rollout_id(run_dir: Path) -> str:
    highest = 0
    pattern = re.compile(r"^rollout-(\d+)(?:\.partial|\.deleted)?$")
    if not run_dir.exists():
        return "rollout-001"
    for path in run_dir.iterdir():
        match = pattern.fullmatch(path.name)
        if match is not None:
            highest = max(highest, int(match.group(1)))
    return f"rollout-{highest + 1:03d}"


class EdgeRuntime:
    """One real-robot control loop with a replaceable inference strategy."""

    def __init__(
        self,
        config: dict,
        run_dir: Path,
        *,
        clock: Clock | None = None,
        strategy: InferenceStrategy | None = None,
        launch_mode: str = "run",
        dispatch: PolicyDispatch | None = None,
    ) -> None:
        self._dispatch = dispatch
        if dispatch is not None:
            dispatch.validate_config(config)
            if not dispatch.policy_enabled and config["run"].get("warmup_before_start"):
                raise ValueError("primitive-only dispatch does not support policy warmup")
            if strategy is not None:
                raise ValueError("dispatch owns the inference strategy")
            strategy = DispatchStrategy(config, dispatch)
        self._rollout_identity = rollout_identity(config["run"])
        self._evaluation = evaluation_parameters(config.get("evaluation"))
        self._config = config
        self._run_dir = run_dir
        self._clock = clock or SystemClock()
        self._control_dt_ns = int(1_000_000_000 / config["robot"]["control_hz"])
        validate_ik_config(config)
        self._robot = self._build_robot()
        self._sensors = [build_sensor(sensor, self._clock) for sensor in config["sensors"]]
        # Runtime reuses robot kinematics; decoding subprocesses load the offline
        # model from the same configuration.
        self._adapter = self._build_adapter()
        validate_adapter_contract(config, self._adapter)
        self._scheduler = RequestScheduler(config["inference"])
        self._multi_inflight = self._scheduler.multi_inflight
        self._strategy = strategy or DefaultChunkStrategy(config)
        if self._strategy.name == "bid_backward" and not getattr(
            self._adapter, "supports_candidate_decoding", False,
        ):
            raise ValueError("BID requires an adapter with candidate decoding support")
        self._decoder = None
        if config["policy"]["action_decoding"] == "process":
            # A plugin may wrap the default strategy (the UMI history plugin
            # does); the constructed strategy decides, not the plugin path.
            if self._strategy.name not in {
                "async", "serial", "rtc", "rtc_retime", "train_time_rtc",
            }:
                raise ValueError("process decoding requires async, serial, rtc or train_time_rtc")
            self._decoder = ActionDecoderClient(
                config["robot"],
                config["policy"],
                self._adapter,
                motion_limits=config["executor"]["motion_limits"],
            )
        self._session_id = f"session-{uuid.uuid4().hex}"
        self._worker = (
            None
            if dispatch is not None and not dispatch.policy_enabled
            else PolicyWorkerClient(
                config["policy"],
                self._session_id,
                multi_inflight=self._multi_inflight,
            )
        )
        self._launch_mode = launch_mode
        position_limit_abs = None
        if config["executor"]["type"] == "smooth":
            position_limit_abs = config["executor"]["smooth"]["position_limit_abs"]
        elif config["executor"]["type"] == "mpc":
            position_limit_abs = config["executor"]["mpc"]["position_limit_abs"]
        command_safety = config["executor"]["command_safety"]
        self._safety = SafetyGuard(
            config["robot"]["group_dims"],
            position_limit_abs,
            position_lower=command_safety["position_lower"],
            position_upper=command_safety["position_upper"],
            max_velocity=command_safety["max_velocity"],
            max_acceleration=command_safety["max_acceleration"],
            control_dt_s=self._control_dt_ns / 1_000_000_000,
            device_bounds=getattr(self._robot, "command_bounds", lambda: {})() or {},
        )
        self._position_lead = build_position_lead(config, self._robot.kinematics, self._safety)
        self._executor = self._build_executor()
        self._execution = ExecutionPipeline(
            self._executor,
            kinematics=self._robot.kinematics,
            ik_options=config.get("execution", {}).get("ik"),
            control_dt_ns=self._control_dt_ns,
        )
        self._timeline = build_timeline(config, self._strategy)
        self._pipeline = PolicyPipeline(
            config, worker=self._worker, strategy=self._strategy, adapter=self._adapter,
            execution=self._execution, decoder=self._decoder, scheduler=self._scheduler,
            session_id=self._session_id, clock=self._clock, dispatch=dispatch,
            timeline=self._timeline, position_lead=self._position_lead,
        )
        if (config["inference"].get("rtc") or {}).get("condition_source") == "executor":
            predictor = getattr(self._executor, "predict_commands", None)
            setter = getattr(self._strategy, "set_condition_predictor", None)
            if not callable(predictor) or not callable(setter):
                raise ValueError(
                    "RTC executor conditions require a forecast-capable executor and strategy"
                )
            setter(predictor)
        self._robogui = RoboGUIBridge(
            enabled=config["robogui"]["enabled"],
            robot=config["robogui"]["robot"],
            policy=config["robogui"]["policy_label"] or "manimux-local",
            instruction=config["run"]["task_prompt"],
            camera_hz=config["robogui"]["camera_hz"],
            control=config["robogui"].get("control", {}),
        )
        self._state = RuntimeState.DISCONNECTED
        logger.info(
            "runtime_config robot=%s execute=%s end_effector_control=%s worker=%s "
            "policy_endpoint=%s strategy=%s executor=%s action_start_mode=%s",
            config["robot"].get("type", config["robot"].get("driver")),
            config["robot"]["options"].get("execute"),
            config["robot"]["options"].get("end_effector_control"),
            config["policy"]["worker"],
            config["policy"]["options"].get("server"),
            self._strategy.name,
            config["executor"]["type"],
            config["inference"]["action_start_mode"],
        )

    def _build_robot(self) -> RobotBase:
        return build_robot(self._config["robot"], self._clock)

    def _build_adapter(self):
        adapter = build_policy_adapter(
            self._config["robot"],
            self._config["policy"],
            kinematics=self._robot.kinematics,
            motion_limits=self._config["executor"]["motion_limits"],
            ik_options=self._config["execution"]["ik"],
        )
        adapter.decode_pose_only = step_ik_enabled(self._config)
        adapter.validate(self._config["robot"], self._config["policy"])
        return adapter

    def _build_executor(self) -> Executor:
        return build_executor(
            self._config["executor"], self._control_dt_ns / 1e9,
            command_limits=self._safety.execution_limits(),
            gripper_indices=action_contract_group_indices(self._config),
        )

    def _hold_command(self, now_ns: int, groups: GroupVector) -> RobotCommand:
        return RobotCommand(
            groups=copy_group_vector(groups),
            monotonic_ns=now_ns,
            plan_id=self._timeline.active_plan_id,
        )

    def _validate_policy_capabilities(self) -> None:
        if self._worker is None:
            return
        capabilities = getattr(self._worker, "capabilities", PolicyCapabilities())
        required_groups = capabilities.required_robot_group_dims
        configured_groups = self._config["robot"]["group_dims"]
        if required_groups is not None and required_groups != configured_groups:
            with failure_context("model", "robot group compatibility"):
                raise RuntimeError(
                    f"Policy requires robot.group_dims {required_groups}, "
                    f"configured {configured_groups}"
                )
        missing = self._strategy.required_sampling_modes.difference(capabilities.sampling_modes)
        lead = capabilities.required_lookahead_steps
        if lead is not None and (
            getattr(self._strategy, "lookahead_steps", None) != lead
            or getattr(self._adapter, "lookahead_steps", None) != lead
        ):
            raise ValueError(f"Policy requires {lead}-step lookahead in both adapter and strategy")
        if missing:
            raise RuntimeError(
                f"execution strategy {self._strategy.name!r} requires sampling modes "
                f"{sorted(missing)} that the policy server does not advertise"
            )
        validator = getattr(self._strategy, "validate_capabilities", None)
        if callable(validator):
            validator(capabilities)
        expected = self._config["policy"]["expected_backend"]
        if expected is None:
            return
        expected_metadata = {
            key: value for key, value in deepcopy(expected).items() if value is not None
        }
        mismatches = metadata_mismatches(expected_metadata, capabilities.backend_metadata)
        if mismatches:
            details = "; ".join(mismatches)
            raise RuntimeError(f"policy backend identity mismatch: {details}")

    def _send_command(
        self, command: RobotCommand, state: RobotState, recorder: EpisodeRecorder, *, step: int,
        reference_plan_id: str | None = None,
        holding: bool = False,
    ) -> bool:
        """Return False if a local control update preempted the validated write."""
        failure_stage = "safety_validation"
        try:
            with stage("safety_command"), failure_context("action", "command safety validation"):
                self._safety.validate_command(command)
            failure_stage = "robot_dispatch"
            dispatch = self._dispatch
            guard = (
                dispatch.command_guard(reference_plan_id, holding=holding) if dispatch is not None
                else nullcontext(True)
            )
            with guard as allowed, self._robogui.command_guard(holding=holding) as gui_allowed:
                if not allowed or not gui_allowed:
                    return False
                with failure_context("robot", "command dispatch"):
                    self._robot.send_command(command)
                if dispatch is not None:
                    dispatch.command_sent(
                        now_ns=command.monotonic_ns, plan_id=command.plan_id,
                        reference_plan_id=reference_plan_id, holding=holding,
                    )
        except Exception as exc:
            # A controller can fail after submitting only part of its batch.
            # Never label such a failure as a successfully sent command.
            try:
                fields = build_command_rejection_payload(
                    command, state, step=step, failure_stage=failure_stage,
                    request_seq=self._timeline.accepted_request_seq,
                    limits=self._safety.execution_limits(), error=exc, robot=self._robot,
                )
                recorder.event("command_rejected", **fields)
            except Exception:
                logger.exception("failed to record rejected command")
            logger.exception("command_rejected stage=%s plan=%s", failure_stage, command.plan_id)
            raise
        notify_command_feedback(
            self._strategy,
            command=command,
            reference_plan_id=reference_plan_id,
            source=(
                "submitted"
                if self._config["robot"]["options"].get("execute") is True
                else "validated_only"
            ),
        )
        return True

    def run(self) -> RunResult:
        started_wall = time.perf_counter()
        sensor_reader = SensorReader(
            self._sensors,
            self._clock,
            **self._config["run"].get("sensor_reading", {}),
        )
        episode_id = _next_rollout_id(self._run_dir)
        timing = LoopTiming(
            enabled=self._config["run"].get("control_timing", False),
            max_cycles=self._config["run"].get("timing_max_cycles", 20000),
            period_ns=self._control_dt_ns,
            clock_source=type(self._clock).__name__,
        )
        episode = EpisodeContext(
            self._config, self._run_dir, self._session_id, self._strategy, self._launch_mode,
            self._rollout_identity, self._evaluation, self._worker is not None,
            self._dispatch is not None,
        )
        recorder = EpisodeRecorder(
            self._run_dir,
            episode_id,
            self._config["robot"]["group_dims"],
            metadata=episode.recording_metadata(
                episode_id, self._scheduler, self._safety.execution_limits(),
            ),
            video_fps=self._config["recording"]["video_fps"],
            video_codec=self._config["recording"]["video_codec"],
            video_queue_size=self._config["recording"]["video_queue_size"],
            control_timing=timing,
        )
        policy = self._pipeline
        reporter = RolloutReporter(
            recorder, self._robogui, runtime=self._strategy.name, schedule=self._scheduler.mode,
        )
        policy.begin(reporter)
        worker_failure_reported = False
        last_dispatch_log_ns = 0
        last_dispatch_plan_id: object = object()
        robot_connected = False
        steps = 0
        formal_start_recorded = False
        completed = False
        terminal_reason = "completed"
        abort_reason = "runtime_exception"
        abort_detail = ""
        warmup = None
        shutdown_attempted = False
        home = getattr(self._robot, "home", None)
        # The base method explicitly rejects Home. Do not offer or call it on
        # assemblies such as Franka that have no implemented Home trajectory.
        can_home = callable(home) and getattr(home, "__func__", None) is not RobotBase.home
        home_available = shutdown_home = can_home
        shutdown_status = ShutdownStatus(
            enabled=self._config["robogui"]["enabled"],
            robot=self._config["robogui"]["robot"],
            policy=self._config["robogui"]["policy_label"],
            run_dir=str(self._run_dir.resolve()), episode_id=episode_id,
            home=(home if shutdown_home
                  and self._config["robot"]["options"].get("execute", False) else None),
        )

        preparation = OperationStatus(
            enabled=self._config["robogui"]["enabled"],
            robot=self._config["robogui"]["robot"],
            policy=self._config["robogui"]["policy_label"], event="runtime_preparing",
            identity={"run_dir": str(self._run_dir.resolve()), "episode_id": episode_id},
        )

        def shutdown_runtime(*, faulted: bool) -> list[BaseException]:
            """Release control resources before waiting for recording I/O."""
            nonlocal shutdown_attempted
            if shutdown_attempted:
                return []
            shutdown_attempted = True
            preparation.close()
            shutdown_status.update("stopping")
            self._state = RuntimeState.IDLE
            errors: list[BaseException] = []
            # Fence agent admission before Home or a release gate can block.
            # Failed pending calls do not acknowledge physical hold or arrival.
            if self._dispatch is not None:
                self._dispatch.close(abort_reason if faulted else terminal_reason)
            if self._worker is not None:
                try:
                    self._worker.request_stop()
                except BaseException as exc:
                    errors.append(exc)
            # The dispatch loop has stopped. Home while actuator control is
            # still owned: some SDK stop() calls disable position control.
            # Robot.close() performs stop only after its measured release gate.
            if robot_connected and shutdown_home:
                try:
                    logger.warning("shutdown_home_started faulted=%s", faulted)
                    shutdown_status.update("homing")
                    self._robot.home()
                    logger.info("shutdown_home_completed")
                except BaseException as exc:
                    logger.error("shutdown_home_failed: %s", exception_detail(exc))
                    errors.append(exc)
            closers = [self._robot.close]
            if self._worker is not None:
                closers.append(self._worker.close)
            if self._decoder is not None:
                closers.append(self._decoder.close)
            closers.append(sensor_reader.close)
            for closer in closers:
                try:
                    shutdown_status.update("closing")
                    with observe_release(
                        shutdown_status.update, recover=shutdown_status.wait_for_release,
                    ):
                        closer()
                except BaseException as exc:
                    errors.append(exc)
            shutdown_status.update("finalizing")
            return errors

        try:
            if self._config["run"].get("warmup_before_start", False):
                assert self._worker is not None
                warmup = PolicyWarmup(
                    self._config,
                    worker=self._worker,
                    strategy=(
                        DispatchWarmupStrategy(self._config, self._dispatch.motion_tools)
                        if self._dispatch is not None
                        else build_inference_strategy(self._config)
                    ),
                    adapter=self._build_adapter(), session_id=self._session_id, clock=self._clock,
                    executor=self._build_executor(), kinematics=self._robot.kinematics,
                    safety=deepcopy(self._safety), decoder=self._decoder,
                )
            preparation.update("Starting cameras")
            with failure_context("camera", "sensor startup"):
                sensor_reader.start()
            if self._worker is not None:
                preparation.update("Connecting policy backend")
                with failure_context(
                    "model", "model connection",
                    str(self._config["policy"].get("options", {}).get("server", "")),
                ):
                    self._worker.start()
            logger.info("runtime_input_ready session=%s", self._session_id)
            if self._decoder is not None:
                with failure_context("action", "decoder startup"):
                    self._decoder.start()
            self._validate_policy_capabilities()
            capabilities = getattr(self._worker, "capabilities", PolicyCapabilities())
            recorder.update_metadata(
                policy_backend=dict(capabilities.backend_metadata),
            )
            # Policy startup can be slow; recheck sensors before enabling hardware.
            preparation.update("Checking fresh camera frames")
            with failure_context("camera", "fresh frame check before robot connection"):
                frames = sensor_reader.read()
                for name, expected_shape in capabilities.required_camera_shapes.items():
                    frame = frames.get(name)
                    if frame is None:
                        raise ValueError(f"Missing required policy camera {name!r}")
                    if frame.data.shape != expected_shape:
                        raise ValueError(
                            f"Policy camera {name!r} requires RGB shape {expected_shape}, "
                            f"got {frame.data.shape}"
                        )
            # Do not leave background requests queued across blocking SDK calls.
            # Preserve the fresh-camera preflight before connecting the robot.
            if sensor_reader.mode == "background":
                with failure_context("camera", "pausing camera polling for robot connection"):
                    sensor_reader.close()
            preparation.update("Connecting robot and moving to the selected initial pose")
            with observe_release(shutdown_status.update, recover=shutdown_status.wait_for_release):
                channels = self._config["robot"].get("options", {}).get("component_hardware", {})
                target = ", ".join(
                    f"{name}: {binding['channel']}"
                    for name, binding in channels.items() if "channel" in binding
                )
                with failure_context("robot", "robot connection", target):
                    self._robot.connect()
            robot_connected = True
            initial_state = self._robot.get_state()
            logger.info(
                "robot_connected groups=%s initial=%s",
                list(initial_state.groups),
                {
                    name: np.round(values, 5).tolist()
                    for name, values in initial_state.groups.items()
                },
            )
            self._safety.reset(initial_state)
            self._executor.reset(initial_state)
            self._strategy.reset()
            self._scheduler.reset()
            recorder.update_metadata(
                robot_backend=self._robot.runtime_metadata(),
                initial_state=state_evidence(
                    initial_state,
                    targets=initial_pose_targets(self._config),
                ),
                inference_seed=capabilities.backend_metadata.get("model", {}).get("inference_seed"),
            )
            previous_command = copy_group_vector(initial_state.groups)
            preparation.update("Preparing action execution")
            self._execution.warmup(initial_state.groups)
            if sensor_reader.mode == "background":
                with failure_context("camera", "restarting camera polling after robot connection"):
                    sensor_reader.start()
            last_command = copy_group_vector(initial_state.groups)
            # Position hold is latched, not a measured-position follower. Seed
            # it after Prepare so waiting/Warmup cannot ratchet external motion
            # or gravity-compensation error into a new target every tick.
            hold_target = copy_group_vector(initial_state.groups)
            self._state = RuntimeState.RUNNING
            robogui_episode_metadata = episode.begin(
                recorder, self._robogui, episode_id=episode_id,
                home_available=home_available, warmup=warmup,
            )
            preparation.close()
            self._robogui.set_state_metadata(robogui_episode_metadata)
            if self._dispatch is not None:
                self._dispatch.start(
                    episode_id=episode_id,
                    episode_dir=str(recorder.final_dir.resolve()),
                    run_dir=str(self._run_dir.resolve()),
                    task=self._config["run"]["task_prompt"],
                    policy_worker=self._config["policy"]["worker"],
                    policy_backend=dict(capabilities.backend_metadata),
                )
            with stage("robogui_publish_event"):
                self._robogui.publish_event(
                    "episode_started",
                    metadata=robogui_episode_metadata,
                )
            next_tick_ns = self._clock.now_ns()

            # Zero disables only the tick budget; Finish/Home and faults still exit.
            while (
                self._config["run"]["max_control_steps"] == 0
                or steps < self._config["run"]["max_control_steps"]
            ):
                timing.begin(
                    scheduled_start_ns=next_tick_ns,
                    phase=(
                        f"warmup_{warmup.phase}"
                        if warmup is not None and not warmup.complete
                        else self._state.value.lower()
                    ),
                    step=steps,
                )
                loop_start_ns = self._clock.now_ns()
                now_ns = loop_start_ns
                with failure_context("robot", "robot feedback"):
                    state = self._robot.get_state()
                with stage("safety_state"):
                    self._safety.validate_state(state)
                with (
                    stage("camera_read", mode=sensor_reader.mode),
                    failure_context("camera", "frame acquisition"),
                ):
                    frames = sensor_reader.read()
                with stage("robogui_control"):
                    robogui_control = self._robogui.poll_control()
                episode.observe_start(robogui_control)
                self._rollout_identity = episode.identity
                operator_paused = robogui_control.paused
                if self._dispatch is not None:
                    dispatch_hold = self._dispatch.before_tick(
                        ObservationSnapshot(state=state, frames=frames),
                        # Keep native planner admission closed through reset
                        # acknowledgement; the next tick acquires fresh inputs.
                        paused=(
                            operator_paused or robogui_control.finish_requested
                            or (warmup is not None and not warmup.complete)
                        ),
                        home=robogui_control.home_requested,
                        reference=last_command,
                    )
                    robogui_control = replace(
                        robogui_control,
                        paused=robogui_control.paused or dispatch_hold,
                        finish_requested=(
                            robogui_control.finish_requested or self._dispatch.stop_requested
                        ),
                    )
                episode.publish_control(
                    robogui_control, self._dispatch, step=steps, clock=self._clock,
                )
                request_matches = episode.matches(robogui_control)
                if robogui_control.finish_requested and (
                    not getattr(robogui_control, "finish_request_id", "") or request_matches
                ):
                    timing.set_phase("stopped")
                    # Stop model requests before Home/recording cleanup can take time.
                    if self._worker is not None:
                        self._worker.request_stop()
                    terminal_reason = "robogui_finish_requested"
                    if (self._config["robogui"]["enabled"]
                            and not episode.identity_frozen and not episode.operator_started):
                        terminal_reason = "preparation_cancelled"
                        recorder.update_metadata(
                            preparation_cancelled=True, experiment_mode=False,
                            prepared_identity=deepcopy(self._rollout_identity),
                        )
                    recorder.event("robogui_finish_requested", step=steps, home=bool(shutdown_home))
                    break
                if robogui_control.home_requested and home_available and (
                    not getattr(robogui_control, "home_request_id", "") or request_matches
                ):
                    timing.set_phase("homing")
                    policy.discard_pending(steps)
                    home_status = OperationStatus(
                        enabled=self._config["robogui"]["enabled"],
                        robot=self._config["robogui"]["robot"],
                        policy=self._config["robogui"]["policy_label"],
                        event="runtime_home", identity={
                            "run_dir": str(self._run_dir.resolve()), "episode_id": episode_id,
                            "home_request_id": getattr(robogui_control, "home_request_id", ""),
                        },
                    )
                    home_status.update("Returning Home and verifying arrival")
                    try:
                        self._robot.home()
                    finally:
                        home_status.close()
                    robogui_episode_metadata["home_ack"] = getattr(
                        robogui_control, "home_request_id", ""
                    )
                    self._robogui.set_state_metadata(robogui_episode_metadata)
                    state = self._robot.get_state()
                    self._safety.reset(state)
                    self._timeline.reset()
                    self._executor.reset(state)
                    self._strategy.reset()
                    self._scheduler.reset()
                    previous_command = copy_group_vector(state.groups)
                    last_command = copy_group_vector(state.groups)
                    hold_target = copy_group_vector(state.groups)
                    policy.fence()
                    self._state = RuntimeState.PAUSED
                    recorder.event(
                        "robogui_home_requested",
                        step=steps,
                        state=state_evidence(
                            state, targets=self._robot.home_targets(state)
                        ),
                    )
                    next_tick_ns = self._clock.now_ns()
                    timing.end()
                    continue
                holding = robogui_control.paused or (warmup is not None and not warmup.complete)
                if holding:
                    if hold_target is None:
                        # Capture once on entry to Pause (including control-loss
                        # and agent holds), without pulling back to an old plan.
                        hold_target = copy_group_vector(state.groups)
                        recorder.event(
                            "position_hold_latched", step=steps,
                            targets={name: values.tolist() for name, values in hold_target.items()},
                        )
                    hold_state = RobotState(
                        copy_group_vector(hold_target), state.monotonic_ns, state.sequence,
                    )
                else:
                    # The next Pause must latch its own position, not reuse the
                    # Prepare or previous Pause target.
                    hold_target = None
                if warmup is not None and not warmup.complete:
                    self._state = RuntimeState.PAUSED
                    before = warmup.metadata()
                    if (not self._config["robogui"].get("enabled", False)
                            or (robogui_control.episode_id == episode_id
                                and robogui_control.control_run_dir
                                == robogui_episode_metadata["run_dir"]
                                and robogui_control.warmup_requested)):
                        warmup.activate()
                    with stage("warmup_advance"):
                        warmup.advance(
                            paused=operator_paused,
                            snapshot=ObservationSnapshot(state=state, frames=frames),
                        )
                    status = warmup.metadata()
                    timing.set_phase(f"warmup_{warmup.phase}")
                    reporter.preview(warmup, steps, robogui_episode_metadata)
                    if warmup.complete:
                        self._validate_policy_capabilities()
                        self._strategy.reset()
                        self._scheduler.reset()
                        seed_strategy_warmup(self._strategy, latency_ns=list(warmup.latency_ns))
                        self._timeline.reset()
                        recorder.event(
                            "formal_rollout_ready",
                            inference_seed=capabilities.backend_metadata.get("model", {}).get(
                                "inference_seed"
                            ),
                            latency_sample_count=len(warmup.latency_ns),
                        )
                    reporter.warmup_events(warmup, before, status, steps, robogui_episode_metadata)
                    # Preview output never replaces the latched physical hold.
                    self._executor.reset(hold_state)
                    command = self._hold_command(self._clock.now_ns(), hold_target)
                    self._safety.reset(hold_state)
                    if not self._send_command(command, state, recorder, step=steps, holding=True):
                        timing.end(completed=False)
                        continue
                    previous_command = copy_group_vector(last_command)
                    last_command = copy_group_vector(command.groups)
                    with stage("robogui_publish_state"):
                        self._robogui.publish_state(
                            state,
                            frames,
                            step=steps,
                            max_steps=self._config["run"]["max_control_steps"],
                        )
                    next_tick_ns = max(
                        next_tick_ns + self._control_dt_ns,
                        self._clock.now_ns(),
                    )
                    timing.sleep_until(self._clock, next_tick_ns)
                    timing.end()
                    # Even after RESET, reacquire a fresh observation on the next tick.
                    continue
                if robogui_control.paused and policy.discard_on_pause:
                    # RTC conditions must not refer to the timeline discarded
                    # by Pause/Hold while a decoder response is still pending.
                    policy.discard_pending(steps)
                    if self._state != RuntimeState.PAUSED:
                        self._strategy.reset()
                        self._scheduler.reset()
                    self._timeline.reset()
                    policy.fence()
                self._state = (
                    RuntimeState.RUNNING if not robogui_control.paused else RuntimeState.PAUSED
                )
                timing.set_phase(self._state.value.lower())
                if self._state == RuntimeState.RUNNING and not formal_start_recorded:
                    recorder.update_metadata(
                        formal_start_state=state_evidence(
                            state, targets=initial_pose_targets(self._config)
                        ),
                    )
                    formal_start_recorded = True

                if (
                    self._worker is not None
                    and not self._worker.is_alive
                    and not worker_failure_reported
                ):
                    worker_failure_reported = True
                    recorder.event("policy_worker_stopped", step=steps)
                    if self._dispatch is not None:
                        self._dispatch.fail_active("policy_worker_stopped")

                policy.advance(
                    ObservationSnapshot(state=state, frames=frames),
                    now_ns=now_ns, runtime_state=self._state, step=steps,
                    last_command=last_command, previous_command=previous_command,
                )
                now_ns = self._clock.now_ns()
                if self._dispatch is not None:
                    policy.admit_motion(now_ns=now_ns, last_command=last_command)
                with stage("timeline_reference"):
                    reference = self._timeline.reference_horizon(
                        now_ns=now_ns,
                        dt_ns=self._control_dt_ns,
                        horizon_steps=self._execution.horizon_steps,
                    )
                pre_executor_target = None
                scheduled = copy_group_vector(state.groups)
                if self._state == RuntimeState.RUNNING and reference is not None:
                    execution = self._execution.step(
                        now_ns, state, reference, last_command=last_command,
                    )
                    reference, command = execution.reference, execution.command
                    scheduled = {
                        name: values[0].copy() for name, values in reference.groups.items()
                    }
                    if self._position_lead is not None:
                        pre_executor_target = scheduled
                        nominal = self._timeline.sample_runtime(now_ns)
                        assert nominal is not None  # Same coverage as the executor reference.
                        scheduled = nominal
                    reporter.executed(
                        execution, self._executor, smooth=self._config["executor"]["smooth"],
                        step=steps, now_ns=now_ns,
                    )
                elif self._state == RuntimeState.RUNNING:
                    command = self._execution.hold(
                        now_ns, state, last_command=last_command,
                        plan_id=self._timeline.active_plan_id,
                    )
                else:
                    # Hold the entry pose until Resume/Home; external motion
                    # must not continuously redefine the position target.
                    self._executor.reset(hold_state)
                    command = self._hold_command(now_ns, hold_target)
                    self._safety.reset(
                        RobotState(
                            copy_group_vector(command.groups),
                            now_ns,
                            state.sequence,
                        )
                    )
                log_dispatch = (
                    command.plan_id != last_dispatch_plan_id
                    or now_ns - last_dispatch_log_ns >= 1_000_000_000
                )
                if log_dispatch:
                    logger.info(
                        "command_ready runtime_state=%s plan=%s execute=%s "
                        "end_effector_control=%s max_command_minus_state=%s",
                        self._state.value,
                        command.plan_id,
                        self._config["robot"]["options"].get("execute"),
                        self._config["robot"]["options"].get("end_effector_control"),
                        {
                            name: round(float(np.max(np.abs(values - state.groups[name]))), 6)
                            for name, values in command.groups.items()
                        },
                    )
                sent = self._send_command(
                    command, state, recorder, step=steps,
                    reference_plan_id=(
                        reference.plan_id
                        if self._state == RuntimeState.RUNNING and reference is not None
                        else None
                    ),
                    holding=self._state == RuntimeState.PAUSED,
                )
                if not sent:
                    # No command or feedback was issued. Reacquire measured state
                    # immediately for the normal hold/reset or Finish path.
                    timing.end(completed=False)
                    continue
                if log_dispatch:
                    logger.info(
                        "command_sent plan=%s physical_dispatch=%s",
                        command.plan_id,
                        self._config["robot"]["options"].get("execute") is True,
                    )
                    last_dispatch_log_ns = now_ns
                    last_dispatch_plan_id = command.plan_id
                previous_command = copy_group_vector(last_command)
                last_command = copy_group_vector(command.groups)
                with stage("robogui_publish_state"):
                    self._robogui.publish_state(
                        state,
                        frames,
                        step=steps,
                        max_steps=self._config["run"]["max_control_steps"],
                        chunk_index=self._timeline.cursor(now_ns),
                        active_chunk_id=(
                            None
                            if self._timeline.accepted_request_seq < 0
                            else self._timeline.accepted_request_seq
                        ),
                    )
                if self._state == RuntimeState.RUNNING:
                    recorder.record_tick(
                        monotonic_ns=now_ns,
                        state=state,
                        scheduled=scheduled,
                        pre_executor_target=pre_executor_target,
                        command=command.groups,
                        sent_commands=getattr(self._robot, "sent_command_snapshots", lambda: {})(),
                        plan_id=command.plan_id,
                        inference_ms=policy.last_inference_ms,
                        camera_times_ns={
                            name: frame.capture_monotonic_ns for name, frame in frames.items()
                        },
                        frames=frames,
                    )
                    steps += 1

                with stage("strategy_tick"):
                    self._strategy.on_tick(
                        steps=steps,
                        loop_ms=(self._clock.now_ns() - loop_start_ns) / 1e6,
                        control_dt_ns=self._control_dt_ns,
                    )
                next_tick_ns += self._control_dt_ns
                finished_tick_ns = self._clock.now_ns()
                if next_tick_ns <= finished_tick_ns:
                    if self._state == RuntimeState.RUNNING:
                        recorder.event(
                            "control_overrun",
                            lag_ns=finished_tick_ns - next_tick_ns,
                            step=steps,
                        )
                    # Resume immediately; rebase so missed periods are not replayed.
                    next_tick_ns = finished_tick_ns
                timing.sleep_until(self._clock, next_tick_ns)
                timing.end()

            timing.end(completed=False)
            # Keep the rollout duration independent of Home and cleanup latency.
            wall_time_s = time.perf_counter() - started_wall
            cleanup_errors = shutdown_runtime(faulted=False)
            if cleanup_errors:
                raise BaseExceptionGroup("runtime cleanup failed", cleanup_errors)
            if self._dispatch is not None:
                self._dispatch.close(terminal_reason)
                for kind, fields in self._dispatch.take_events():
                    recorder.event(kind, **fields)
            episode_dir = recorder.finish(
                run_completed=True,
                terminal_reason=terminal_reason,
                steps=steps,
                wall_time_s=wall_time_s,
            )
            preparation.close()
            shutdown_status.close()
            with stage("robogui_publish_event"):
                self._robogui.publish_event(
                    "episode_finished",
                    step=steps,
                    metadata=episode.finished_metadata(
                        episode_dir, terminal_reason, self._dispatch,
                    ),
                )
            completed = True
            return RunResult(
                episode_dir=episode_dir,
                steps=steps,
                accepted_plans=policy.accepted_plans,
                rejected_plans=policy.rejected_plans,
                run_completed=True,
                terminal_reason=terminal_reason,
            )
        except KeyboardInterrupt:
            abort_reason = "KeyboardInterrupt"
            raise
        except BaseException as exc:
            abort_reason = type(exc).__name__
            abort_detail = exception_detail(exc)
            logger.error("episode_aborted %s", abort_detail)
            raise
        finally:
            timing.end(completed=False)
            faulted = not completed and abort_reason != "KeyboardInterrupt"
            cleanup_errors = shutdown_runtime(faulted=faulted)
            preparation.close()
            shutdown_status.close()
            try:
                self._robogui.close()
            except BaseException as exc:
                cleanup_errors.append(exc)
            if not completed or cleanup_errors:
                detail = "; ".join(filter(None, [
                    abort_detail, *(exception_detail(exc) for exc in cleanup_errors),
                ]))
                try:
                    if self._dispatch is not None:
                        self._dispatch.close(abort_reason)
                        for kind, fields in self._dispatch.take_events():
                            recorder.event(kind, **fields)
                    recorder.abort(
                        "runtime_cleanup_failed" if completed else abort_reason, detail=detail,
                    )
                except BaseException as exc:
                    cleanup_errors.append(exc)
            if cleanup_errors:
                if self._dispatch is not None:
                    self._dispatch.close("runtime_cleanup_failed")
                raise BaseExceptionGroup("runtime cleanup failed", cleanup_errors)
            if self._dispatch is not None:
                self._dispatch.close(terminal_reason if completed else abort_reason)
