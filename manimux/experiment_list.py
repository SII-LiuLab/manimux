"""Selection metadata for a finite collection of resolved experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from manimux.configuration import initial_pose_metadata


@dataclass(frozen=True)
class ExperimentChoice:
    id: str
    label: str
    path: Path
    config: dict
    sha256: str

    def metadata(self, *, study_config: dict | None = None) -> dict:
        run = self.config["run"]
        study_run = (self.config if study_config is None else study_config)["run"]
        return {
            "id": self.id, "label": self.label, "config_path": str(self.path),
            "task": run["task_prompt"],
            "method": self.config["inference"]["algorithm"],
            "initial_pose": initial_pose_metadata(self.config),
            # Enough for the operator UI to count every method's remaining trials.
            "study": {
                "output_dir": str(study_run["output_dir"]),
                "history_sessions": [str(p) for p in study_run.get("history_sessions", [])],
                "experiment_template": study_run.get("experiment_template"),
                "research_defaults": {key: study_run.get(key, "") for key in ("experiment_name", "condition")},
            },
        }


def shared_service_contract(config: dict) -> dict:
    """Fail before launch if switching would require different external services.

    Model initialization arguments remain fixed, including sampler defaults and
    normalization. Task instructions belong to run.task_prompt, not model identity.
    Runtime strategies/executors are rebuilt by Prepare and may differ.
    """
    policy = dict(config["policy"])
    # The chunk IK solver runs in the runtime's decoder, rebuilt for every rollout;
    # switching mink <-> dls needs no service restart.
    policy["adapter"] = {
        key: value for key, value in (policy.get("adapter") or {}).items()
        if key not in {"ik_backend", "dls_ik"}
    }
    # XPolicyLab receives the execution frequency from each fresh runtime client;
    # the action adapter also rebuilds its timestamps at Prepare. This interval
    # is not server initialization. Any server-side rate remains in policy_server.
    if policy.get("worker") == "xpolicylab_ws":
        policy.pop("action_dt_s", None)
    return {
        "policy_server": config.get("policy_server"),
        "camera_server": config.get("camera_server"),
        "robot": config["robot"],
        "sensors": config["sensors"],
        "robogui": config["robogui"]["robot"],
        "policy": {key: policy.get(key) for key in (
            "worker", "service", "adapter", "options", "expected_backend",
            "action_dt_s", "horizon_policy_steps",
        )},
    }


class ExperimentList:
    def __init__(self, path: Path, choices: list[ExperimentChoice], digest: str):
        self.path = path
        self.choices = {choice.id: choice for choice in choices}
        self.sha256 = digest
        self.default_id = choices[0].id

    def metadata(self) -> list[dict]:
        return [choice.metadata() for choice in self.choices.values()]

    def selection(self, choice_id: str) -> dict:
        return {"list_path": str(self.path), "list_sha256": self.sha256,
                "config_sha256": self.choices[choice_id].sha256,
                **self.choices[choice_id].metadata()}
