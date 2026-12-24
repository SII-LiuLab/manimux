"""Resolve experiment recipes and runtime parameters without creating devices."""

from __future__ import annotations

import hashlib
import math
from copy import deepcopy
from pathlib import Path

from manimux.configuration import (
    _merge,
    _merge_executor,
    _resolve_camera_references,
    apply_initial_pose,
    compose,
    read_camera_recipe,
    read_yaml,
    safe_id,
)
from manimux.station import bind_station, resolve_local_path


def read_experiment(
    path: str | Path, *, local: str | Path | None = None, bind_local: bool = True
) -> dict:
    """Expand component references and explicit station bindings.

    Experiment/task bases compose first; component sections reference one recipe.
    robot.config remains the assembly path; reading does not construct RobotModel.
    """
    source = Path(path).expanduser().resolve()
    raw, sources = compose(source)
    if "task" in raw.get("run", {}):
        raise ValueError("Rename run.task to run.task_prompt; experiment.task remains the task ID")
    from manimux.config_validation import EXPERIMENT_FIELDS, check_fields
    check_fields(raw, EXPERIMENT_FIELDS, "experiment")
    raw["config_sources"] = sources
    from manimux.embodiments.layout import apply_action_contract, assembly_action_contract
    from manimux.policies.base import backend_identity_from_recipe

    backend_identity = None
    for name in ("policy", "inference", "executor", "policy_server", "camera_server", "evaluation"):
        section = raw.get(name, {})
        if name == "evaluation" and section is None:
            continue
        if name == "camera_server":
            section = _resolve_camera_references(section, source.parent)
            if section:
                raw[name] = section
        if "config" in section:
            reference = (source.parent / section.pop("config")).resolve()
            sources[str(reference)] = hashlib.sha256(reference.read_bytes()).hexdigest()
            base = (
                read_camera_recipe(reference) if name == "camera_server" else read_yaml(reference)
            )
            raw[name] = (
                _merge_executor(base, section) if name == "executor" else _merge(base, section)
            )
        if name == "policy_server" and isinstance(raw.get(name), dict):
            backend_identity = raw[name].pop("backend_identity", None)
    adapter = raw.get("policy", {}).get("adapter", {})
    for name in ("diff_ik", "dls_ik"):
        tuning = adapter.get(name, {})
        if isinstance(tuning, dict) and "config" in tuning:
            reference = (source.parent / tuning.pop("config")).resolve()
            adapter[name] = _merge(read_yaml(reference), tuning)
    robot = raw.setdefault("robot", {})
    if robot.get("config") is not None:
        robot["config"] = str((source.parent / robot["config"]).resolve())
        contract = assembly_action_contract(robot["config"])
        if contract is not None:
            apply_action_contract(raw, contract)
    if raw.get("control_profile") is not None:
        raw["control_profile"] = str((source.parent / raw["control_profile"]).resolve())

    apply_initial_pose(raw)

    # CLI station paths are relative to cwd; saved references are experiment-relative.
    selected = Path(local).expanduser().resolve() if local is not None else None
    if selected is None and raw.get("local") is not None:
        selected = (source.parent / raw["local"]).resolve()
    if selected is not None:
        raw["local"] = str(selected)
    # Exported experiments retain their station reference instead of copying devices.
    if bind_local and selected is not None:
        raw = bind_station(raw, selected)
    if backend_identity is not None:
        generated = backend_identity_from_recipe(raw["policy_server"], backend_identity)
        policy = raw.setdefault("policy", {})
        configured = policy.get("expected_backend")
        if configured is not None and configured != generated:
            raise ValueError("policy.expected_backend conflicts with policy_server recipe")
        policy["expected_backend"] = generated
    # Snapshot every referenced YAML, including assembly/driver and station files.
    def record_references(value, directory: Path) -> None:
        if isinstance(value, list):
            for item in value:
                record_references(item, directory)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key in {"config", "control_profile", "local"} and isinstance(item, str):
                    dependency = (directory / Path(item).expanduser()).resolve()
                    if dependency.is_file() and str(dependency) not in visited:
                        visited.add(str(dependency))
                        raw["config_sources"][str(dependency)] = hashlib.sha256(dependency.read_bytes()).hexdigest()
                        record_references(read_yaml(dependency), dependency.parent)
                else:
                    record_references(item, directory)
    visited: set[str] = set()
    for dependency in list(raw["config_sources"]):
        record_references(read_yaml(dependency), Path(dependency).parent)
    record_references(raw, source.parent)
    return raw


def load_runtime_config(
    config_path: Path, executor: str | None = None, *, local: Path | None = None,
    control_timing: bool = False,
) -> dict:
    config = load_config(config_path, local=resolve_local_path(config_path, local))
    if executor is not None:
        config["executor"]["type"] = executor
    if control_timing:
        config["run"]["control_timing"] = True
    return config


def trial_config(config: dict, config_path: Path, output_dir: Path | None = None) -> dict:
    """Reuse a runtime recipe without borrowing study identity, progress or storage."""
    trial = deepcopy(config)
    trial.pop("collection", None)
    run = trial.setdefault("run", {})
    root = (output_dir if output_dir is not None
            else Path(run.get("output_dir") or "data") / "trials")
    identity = trial.get("experiment") or {}
    if identity:
        destination = (root / safe_id(identity.get("task"), "task id")
                       / safe_id(identity.get("variant"), "variant id"))
    else:
        # Equal filenames in separate directories must not share a trial namespace.
        source_id = hashlib.sha256(str(config_path.resolve()).encode()).hexdigest()[:8]
        destination = root / f"{config_path.stem}-{source_id}"
    run.update(
        output_dir=destination.expanduser().resolve(), experiment_mode=False,
        experiment_name="", condition="", notes="", layout_id="", repeat_id=None,
        reference_layout=None, experiment_template=None, history_sessions=[],
    )
    return trial


def run_parameters(**options) -> dict:
    """Fill in the experiment recording directory and control step count."""
    from manimux.config_validation import merge_parameters
    from manimux.embodiments.sensor.reader import sensor_reading_parameters
    from manimux.evaluation.identity import research_template

    # Saved manifests used run.task before task_prompt became the public field.
    # Normalize only at this boundary; live YAML rejects the old spelling above.
    if "task" in options:
        if "task_prompt" in options:
            raise ValueError("Specify task_prompt only; both task and task_prompt were supplied")
        options["task_prompt"] = options.pop("task")
    if "max_steps" in options:
        raise ValueError("unsupported run field: max_steps")
    values = merge_parameters({
        "output_dir": Path("data"),
        # Per-rollout RoboGUI selection, retained in recorded configs; not a YAML setting.
        "execution_mode": None,
        "max_control_steps": 500,
        "warmup_before_start": False,
        "control_timing": False,
        "timing_max_cycles": 20000,
        "sensor_reading": {},
        "experiment_template": None,
        "experiment_name": "",
        "condition": "",
        "notes": "",
        "experiment_mode": False,
        "layout_id": "",
        "repeat_id": None,
        "reference_layout": None,
    }, options, 'run', extra=('task_prompt', 'initial_pose', 'initial_pose_options', 'history_sessions', 'agent_run_dir'))
    if values.get("output_dir") is not None:
        values["output_dir"] = Path(values["output_dir"])
    if values["execution_mode"] not in {None, "vla", "rpent", "fast_rua"}:
        raise ValueError("run.execution_mode must be vla, rpent or fast_rua")
    if type(values["max_control_steps"]) is not int or values["max_control_steps"] < 0:
        raise ValueError("run.max_control_steps must be a non-negative integer; 0 disables the limit")
    if not isinstance(values["warmup_before_start"], bool):
        raise ValueError("run.warmup_before_start must be boolean")
    if not isinstance(values["control_timing"], bool):
        raise ValueError("run.control_timing must be boolean")
    if type(values["timing_max_cycles"]) is not int or values["timing_max_cycles"] <= 0:
        raise ValueError("run.timing_max_cycles must be a positive integer")
    values["experiment_template"] = research_template(values["experiment_template"])
    values["sensor_reading"] = sensor_reading_parameters(**values["sensor_reading"])
    return values


def control_profile_parameters(**options) -> dict:
    """Resolve the embodiment layout and motion limits shared by collection and deployment; policy declares action timing."""
    from manimux.embodiments.robot import shared_robot_parameters
    from manimux.runtime.executors.limits import motion_limits_parameters
    from manimux.runtime.safety import command_safety_parameters

    values = {
        "command_safety": None,
        "motion_limits": None,
        **options,
    }
    if "control_profile" in options:
        raise ValueError("recursive control_profile is not supported")
    values["robot"] = shared_robot_parameters(**values["robot"])
    if values.get("command_safety") is not None:
        values["command_safety"] = command_safety_parameters(**values["command_safety"])
    if values.get("motion_limits") is not None:
        values["motion_limits"] = motion_limits_parameters(**values["motion_limits"])
    return values


def prepare_experiment(**options) -> dict:
    """Combine resolved component parameters into an experiment dictionary without creating robots or connecting hardware."""
    from manimux.embodiments.robot import robot_parameters
    from manimux.embodiments.sensor import sensor_parameters
    from manimux.evaluation.rubric import evaluation_parameters
    from manimux.policies.base import policy_parameters
    from manimux.recording import recording_parameters
    from manimux.robogui import robogui_parameters
    from manimux.robogui.capabilities import resolve_visualization
    from manimux.runtime import (
        executor_parameters,
        inference_parameters,
        validate_runtime_parameters,
    )

    if "viewer" in options:
        raise ValueError("Rename the experiment section 'viewer' to 'robogui'.")
    from manimux.config_validation import EXPERIMENT_FIELDS, check_fields
    check_fields(options, EXPERIMENT_FIELDS, "experiment")
    options = deepcopy(options)
    values = {
        "control_profile": None,
        "local": None,
        "policy_server": {},
        "camera_server": {},
        "sensors": [],
        "inference": {},
        "executor": {},
        "robogui": {},
        "recording": {},
        "evaluation": {},
        **options,
    }
    if values.get("control_profile") is not None:
        values["control_profile"] = Path(values["control_profile"])
    if values.get("local") is not None:
        values["local"] = Path(values["local"])
    from manimux.runtime.ik import ik_parameters
    execution = values.setdefault("execution", {})
    if set(execution) - {"ik"}:
        raise ValueError("execution supports only the ik section")
    execution["ik"] = ik_parameters(**(execution.get("ik") or {}))
    values["run"] = run_parameters(**values["run"])
    values["visualization"] = resolve_visualization(values)
    if values.get("agent") is not None:
        from manimux.agents.execution import agent_parameters

        agent = values["agent"]
        # Older RPent sessions used this value to override the shared plan age.
        if "debug_max_plan_age_s" in agent:
            age = agent.pop("debug_max_plan_age_s")
            if (
                isinstance(age, bool)
                or not isinstance(age, (int, float))
                or not math.isfinite(age)
                or age <= 0
            ):
                raise ValueError("agent.debug_max_plan_age_s must be a finite positive number")
            values["inference"]["max_plan_age_s"] = float(age)
        values["agent"] = agent_parameters(agent)
    if values["run"]["execution_mode"] is None:
        from manimux.agents.execution import execution_choices
        values["run"]["execution_mode"] = execution_choices(values)[0]
    mode = values["run"]["execution_mode"]
    fast_rua = (values.get("agent") or {}).get("framework") == "fast_rua"
    if (mode == "fast_rua") != fast_rua:
        raise ValueError("Fast-RUA execution requires matching agent.framework and execution_mode")
    if fast_rua and values["run"]["warmup_before_start"]:
        raise ValueError("Fast-RUA does not use VLA warmup")
    if values["run"]["execution_mode"] == "rpent" and not values.get("agent"):
        raise ValueError("RPent execution requires agent.config")
    values["robot"] = robot_parameters(**values["robot"])
    values["policy"] = policy_parameters(**values["policy"])
    values["executor"] = executor_parameters(**values["executor"])
    values["inference"] = inference_parameters(executor=values["executor"], **values["inference"])
    if values.get("robogui") is not None:
        values["robogui"] = robogui_parameters(**values["robogui"])
    if values.get("recording") is not None:
        values["recording"] = recording_parameters(**values["recording"])
    values["evaluation"] = evaluation_parameters(values["evaluation"])
    values["sensors"] = [sensor_parameters(**sensor) for sensor in values["sensors"]]
    validate_runtime_parameters(values)
    return values


def load_config(path: str | Path, *, local: str | Path | None = None) -> dict:
    """Run the complete entry-point loading flow, preserving the shared control parameter merge rules."""
    from manimux.embodiments.robot import (
        action_contract_group_indices,
        shared_robot_parameters,
    )
    from manimux.runtime.executors.limits import motion_limits_parameters
    from manimux.runtime.safety import command_safety_parameters

    config_path = Path(path)
    raw = read_experiment(config_path, local=local)
    gripper_indices = action_contract_group_indices(raw)
    # read_experiment has resolved file references; combine shared control and experiment parameters here.
    robot = raw["robot"] = shared_robot_parameters(**raw.get("robot", {}))
    profile = None
    if raw.get("control_profile") is not None:
        profile_path = Path(raw["control_profile"])
        profile_raw = read_yaml(profile_path)
        if profile_raw.get("rate_contract") is not None:
            from manimux.embodiments.arm.tianji.arm import resolve_rate_contract

            assembly = read_yaml(raw["robot"]["config"])
            controller = _merge(
                assembly.get("hardware", {}),
                raw.get("robot", {}).get("options", {}).get("hardware", {}),
            )
            profile_raw = resolve_rate_contract(profile_raw, controller, gripper_indices)
        if gripper_indices is not None and profile_raw.get("motion_limits") is not None:
            profile_gripper = profile_raw["motion_limits"].setdefault("gripper", {})
            _set_shared_value(
                profile_gripper,
                "group_indices",
                deepcopy(gripper_indices),
                "control_profile.motion_limits.gripper.group_indices",
            )
        profile = control_profile_parameters(**profile_raw)
        raw["control_profile"] = profile_path
        robot = raw.setdefault("robot", {})
        _set_shared_value(robot, "type", profile["robot"]["type"], "robot.type")
        _set_shared_value(robot, "group_dims", profile["robot"]["group_dims"], "robot.group_dims")
        options = robot.setdefault("options", {})
        for name, value in profile["robot"]["options"].items():
            _set_shared_value(options, name, value, f"robot.options.{name}")
        # The model action interval belongs to the checkpoint contract; experiments specify policy.action_dt_s explicitly.
        # Shared embodiment profiles provide layout and limits without implicitly setting the trajectory timeline.
        execution = raw.setdefault("executor", {})
        envelope = profile["command_safety"] or command_safety_parameters()
        if "command_safety" in execution:
            local = command_safety_parameters(**execution["command_safety"] or {})
            if local != envelope:
                raise ValueError("executor.command_safety conflicts with control_profile")
        execution["command_safety"] = deepcopy(envelope)
        if profile["motion_limits"] is not None:
            if execution.get("motion_limits") is not None:
                execution["motion_limits"] = deepcopy(
                    motion_limits_parameters(**execution["motion_limits"])
                )
            _set_shared_value(
                execution,
                "motion_limits",
                deepcopy(profile["motion_limits"]),
                "executor.motion_limits",
            )
    execution = raw.get("executor", {})
    if execution.get("motion_limits") is not None:
        motion = motion_limits_parameters(**execution["motion_limits"])
        smooth = execution.setdefault("smooth", {})
        for name, value in deepcopy(motion["arm"]).items():
            _set_shared_value(smooth, name, value, f"executor.smooth.{name}")
        gripper = smooth.setdefault("gripper", {"mode": "continuous"})
        for name, value in deepcopy(motion["gripper"]).items():
            _set_shared_value(gripper, name, value, f"executor.smooth.gripper.{name}")
    resolved = prepare_experiment(**raw)
    hz = resolved["robot"]["control_hz"]
    if type(hz) not in (int, float) or not math.isfinite(hz) or hz <= 0:
        raise ValueError("robot.control_hz must be a finite positive number")
    # Check live recipes here, without applying new dispatch rules to saved manifests.
    mode = resolved["run"]["execution_mode"]
    if mode in {"rpent", "fast_rua"}:
        from manimux.runtime.dispatch import PolicyDispatch

        try:
            PolicyDispatch.validate_config(resolved)
        except ValueError as exc:
            raise ValueError(f"{mode} with {resolved['inference']['algorithm']}: {exc}") from exc
    gripper = (
        resolved["executor"]["smooth"].get("gripper")
        if resolved["executor"]["type"] == "smooth"
        else None
    )
    if gripper is not None:
        adapter = resolved["policy"]["adapter"]
        if "gripper_mapping" in adapter:
            raise ValueError(
                "policy.adapter.gripper_mapping is derived from executor.smooth.gripper"
            )
        if gripper["mode"] == "curve":
            adapter["gripper_mapping"] = {
                "mode": "curve",
                "deadzone": gripper["deadzone"],
                "exponent": gripper["exponent"],
            }
    return resolved


def _set_shared_value(target: dict, name: str, value: object, label: str) -> None:
    if name in target and target[name] != value:
        raise ValueError(f"{label} conflicts with control_profile; edit the shared profile")
    target[name] = value
