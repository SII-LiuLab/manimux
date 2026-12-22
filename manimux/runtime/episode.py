"""Episode identity and presentation state; no device or execution ownership."""

from copy import deepcopy
from dataclasses import dataclass
from json import dumps, loads
from pathlib import Path

from manimux.configuration import initial_pose_metadata
from manimux.evaluation.identity import start_identity
from manimux.policies.base import action_interval
from manimux.robogui.capabilities import display_metadata
from manimux.runtime.inference import InferenceStrategy


@dataclass
class EpisodeContext:
    config: dict
    run_dir: Path
    session_id: str
    strategy: InferenceStrategy
    launch_mode: str
    identity: dict
    evaluation: dict
    policy_enabled: bool
    agent_execution: bool
    identity_frozen: bool = False
    operator_started: bool = False
    last_control_status: tuple | None = None

    def common_metadata(self):
        mode = (self.config.get("agent") or {}).get("framework", "rpent") if self.agent_execution else "vla"
        return {
            **display_metadata(self.config, mode),
            "runtime": self.strategy.name,
            "policy_label": self.config["robogui"]["policy_label"],
            **self.identity,
            "camera_map": self.config["policy"]["adapter"].get("camera_map", {}),
            "launch_mode": self.launch_mode,
            "execution_mode": mode,
            "policy_enabled": self.policy_enabled,
            "agent_run_dir": self.config["run"].get("agent_run_dir", ""),
        }

    def recording_metadata(self, episode_id, scheduler, command_limits):
        config = self.config
        return {
            "episode_id": episode_id, "session_id": self.session_id,
            "task": config["run"]["task_prompt"], "initial_pose": initial_pose_metadata(config),
            "collection": deepcopy(config.get("collection")), "evaluation": dict(self.evaluation),
            "executor_kind": config["executor"]["type"],
            "execution_ik": config.get("execution", {}).get("ik", {"mode": "chunk"}),
            "smooth": (
                loads(dumps(deepcopy(config["executor"]["smooth"]), default=str))
                if config["executor"]["type"] == "smooth" else None
            ),
            "inference_schedule": scheduler.mode, "request_trigger": scheduler.trigger,
            "observation_hz": config["inference"]["observation_hz"],
            "min_plan_hold_policy_steps": config["inference"].get("min_plan_hold_policy_steps", 0),
            "command_limits": command_limits, "policy_worker": config["policy"]["worker"],
            "policy_adapter": config["policy"]["adapter"]["type"],
            "view_profile": config["policy"]["adapter"].get("view_profile"),
            "action_dt_s": action_interval(config["policy"]),
            "horizon_steps": config["policy"]["horizon_policy_steps"],
            "max_chunk_steps": config["inference"]["max_chunk_policy_steps"],
            "blend_steps": config["inference"]["blend_policy_steps"],
            "action_start_mode": config["inference"]["action_start_mode"],
            **self.common_metadata(), "identity_frozen": False, "policy_backend": {},
        }

    def begin(self, recorder, robogui, *, episode_id, home_available, warmup):
        self.recorder, self.robogui = recorder, robogui
        self.metadata = {
            "episode_active": True, "identity_frozen": False, "operator_started": False,
            "episode_id": episode_id,
            "episode_dir": str(recorder.final_dir.resolve()),
            "run_dir": str(self.run_dir.resolve()),
            "instruction": self.config["run"]["task_prompt"], "evaluation": dict(self.evaluation),
            "max_steps": self.config["run"]["max_control_steps"],
            "control_mode": self.strategy.control_mode, "executor": self.config["executor"]["type"],
            **self.common_metadata(),
            **({"warmup": warmup.metadata()} if warmup is not None else {}),
            "recovery_available": False, "home_available": home_available,
        }
        return self.metadata

    def matches(self, control):
        return (control.episode_id == self.metadata["episode_id"]
                and control.control_run_dir == self.metadata["run_dir"])

    def observe_start(self, control):
        # Agent planning can hold execution after the operator has pressed Start.
        if self.matches(control) and control.start_identity is not None:
            self.operator_started = self.metadata["operator_started"] = True
        if self.identity_frozen or not (self.operator_started or (
            not control.finish_requested and not control.paused
        )):
            return
        if self.config["robogui"].get("enabled", False):
            if not self.matches(control) or control.start_identity is None:
                raise ValueError("Start requires a selection for the active episode")
            self.identity = start_identity(self.identity, control.start_identity)
        self.identity_frozen = True
        self.config["run"].update(self.identity)
        self.recorder.update_metadata(**self.identity, identity_frozen=True)
        self.recorder.event("rollout_identity_frozen", **self.identity)
        self.metadata.update(self.identity, identity_frozen=True)

    def publish_control(self, control, dispatch, *, step, clock):
        diagnostics = control.diagnostics
        if diagnostics is not None:
            status = (control.paused, *(diagnostics.get(key) for key in (
                "reason", "timeout_count", "error_count", "transport_status",
            )))
            if status != self.last_control_status:
                self.recorder.event("robogui_control_state", step=step, monotonic_ns=clock.now_ns(),
                                    paused=control.paused, **diagnostics)
                self.last_control_status = status
        self.metadata["control_status"] = {
            "paused": control.paused, "revision": control.control_revision,
            "reason": (diagnostics or {}).get("reason", "unknown"),
        }
        if dispatch is not None:
            self.metadata.update(agent_decisions=dispatch.agent_decisions(),
                                 agent_messages=dispatch.agent_messages(),
                                 agent_status=dispatch.agent_status())
        self.robogui.set_state_metadata(self.metadata)

    def finished_metadata(self, episode_dir, reason, dispatch):
        cancelled = reason == "preparation_cancelled"
        return {
            "episode_id": self.metadata["episode_id"], "episode_dir": str(episode_dir.resolve()),
            "reason": reason, "launch_mode": self.launch_mode,
            "agent_status": dispatch.agent_status() if dispatch is not None else {},
            "evaluation": dict(self.evaluation), **self.identity,
            "identity_frozen": self.identity_frozen, "operator_started": self.operator_started,
            "preparation_cancelled": cancelled,
            "experiment_mode": self.identity.get("experiment_mode", False) and not cancelled,
        }
