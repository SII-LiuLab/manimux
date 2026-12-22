"""Compatibility imports for the original RoboGUI module."""

from .panels.harness import HarnessPanel as AgentFeed
from .panels.harness import header_html
from .panels.model_output import ModelOutput

__all__ = ["AgentFeed", "ModelOutput", "header_html"]
