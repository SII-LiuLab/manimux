"""Agent experiment parameters; no planner dependency or hardware construction."""

from __future__ import annotations

import sys
from pathlib import Path

from manimux.config_validation import check_fields

_LABELS = {"rpent": "RPent", "fast_rua": "Fast-RUA"}


def default_planner_python() -> str:
    """RPent's own environment when installed, otherwise the runtime interpreter."""
    planner = Path(__file__).resolve().parents[2] / "third_party/RPent/.venv/bin/python"
    return str(planner) if planner.exists() else sys.executable


def agent_parameters(options: dict) -> dict:
    check_fields(options, {"config", "python", "policy_enabled", "framework"}, "agent")
    if not isinstance(options.get("config"), str) or not options["config"].strip():
        raise ValueError("agent.config must reference an agent recipe")
    framework = options.get("framework", "rpent")
    if framework == "fast_rua":
        if options.get("policy_enabled", False) is not False:
            raise ValueError("Fast-RUA does not use a VLA worker")
        default = Path(__file__).resolve().parents[2] / "third_party/Fast-RUA/.venv/bin/python"
        python = options.get("python", str(default))
    elif framework == "rpent":
        python = options.get("python", default_planner_python())
    else:
        raise ValueError(f"unknown agent framework {framework!r}")
    if not isinstance(python, str) or not python.strip():
        raise ValueError("agent.python must name the planner Python executable")
    values = {"config": options["config"], "python": python}
    if framework == "fast_rua":
        values.update(framework=framework, policy_enabled=False)
    if "policy_enabled" in options:
        if type(options["policy_enabled"]) is not bool:
            raise ValueError("agent.policy_enabled must be a boolean")
        values["policy_enabled"] = options["policy_enabled"]
    return values


def execution_choices(config: dict) -> list[str]:
    agent = config.get("agent")
    return [agent.get("framework", "rpent") if agent else "vla"]


def execution_condition(condition: str, mode: str) -> str:
    label = _LABELS.get(mode)
    if not label or condition == label or condition.endswith(f" / {label}"):
        return condition
    return f"{condition} / {label}" if condition else label


def agent_display_defaults(mode: str) -> dict[str, bool]:
    """Legacy recipes still expose both planner panels."""
    if mode in {"rpent", "fast_rua"}:
        return {"harness": True, "model_output": True}
    return {}


def display_label(mode: str) -> str:
    return _LABELS.get(mode, mode)


def planner_label(status: dict) -> str:
    return status.get("label") or display_label(status.get("framework") or "rpent")


def execution_mode(metadata: dict) -> str:
    return str(
        metadata.get("execution_mode", "rpent" if metadata.get("launch_mode") == "rpent" else "vla")
    )
