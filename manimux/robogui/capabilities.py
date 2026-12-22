"""Display declarations shared by the config loader, runtime and RoboGUI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

from manimux.agents.execution import agent_display_defaults, execution_choices
from manimux.config_validation import check_fields


@dataclass(frozen=True, slots=True)
class Visualization:
    trajectory: bool = True
    action_chunks: bool = True
    harness: bool = False
    model_output: bool = False

    def override(self, options: dict, section: str = "visualization") -> Visualization:
        check_fields(options, {field.name for field in fields(self)}, section)
        for name, value in options.items():
            if type(value) is not bool:
                raise ValueError(f"{section}.{name} must be a boolean")
        return Visualization(**{**asdict(self), **options})

    @classmethod
    def for_mode(cls, mode: str) -> Visualization:
        # Also used for older recordings and runtimes without a declaration.
        return cls(**agent_display_defaults(mode))


def resolve_visualization(config: dict) -> dict:
    """Consume display options before constructing policy and agent parameters."""
    mode = config["run"].get("execution_mode") or execution_choices(config)[0]
    panels = Visualization.for_mode(mode)
    for name in ("policy", "agent", "robogui"):
        section = config.get(name) or {}
        if "visualization" in section:
            panels = panels.override(section.pop("visualization"), f"{name}.visualization")
    return asdict(panels.override(config.get("visualization", {})))


def display_metadata(config: dict, mode: str) -> dict:
    declared = config.get("visualization")
    if declared is None:
        declared = asdict(Visualization.for_mode(mode))
    return {"visualization": declared}
