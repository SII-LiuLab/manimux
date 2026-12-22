"""Configure the optional panels without changing the operator controls."""

from __future__ import annotations

from typing import Any

from manimux.agents.execution import display_label
from manimux.agents.visualization import load_steps

from ..capabilities import Visualization
from .harness import HarnessPanel
from .model_output import ModelOutput


class DisplayPanels:
    """A fixed layout. The current recipe chooses which views consume data."""

    def __init__(self, gui: Any, left: Any, trajectory: Any, timeline: Any, chunk_view: Any):
        self.trajectory = trajectory
        self.timeline = timeline
        self.chunk_view = chunk_view
        with left:
            self.harness = HarnessPanel(gui)
        self.model_output = ModelOutput(gui)
        self.options = Visualization()
        self.label = ""

    def configure(self, mode: str, metadata: dict) -> bool:
        options = Visualization.for_mode(mode).override(metadata.get("visualization", {}))
        label = display_label(mode) if mode != "vla" else metadata.get("policy_label") or "Policy"
        changed = self.options != options or self.label != label
        self.label = label
        self.options = options
        self.trajectory.set_enabled(options.trajectory)
        self.chunk_view.visible = options.action_chunks or options.harness
        self.harness.set_visible(options.harness)
        self.model_output.set_visible(options.model_output)
        return changed

    def reset(self, metadata: dict | None = None) -> None:
        self.harness.reset()
        self.model_output.reset(metadata if self.options.model_output else None)

    def refresh_timeline(self) -> None:
        if self.chunk_view.visible:
            step = self.harness.step_count if self.options.harness else None
            self.chunk_view.content = self.timeline.render_html(
                harness_step=step, show_chunks=self.options.action_chunks
            )

    def update(self, metadata: dict, *, final: bool = False) -> None:
        """May read local artifacts. Call outside the control lock."""
        if self.options.model_output:
            self.model_output.update(metadata, final=final)
        if self.options.harness:
            status = dict(metadata.get("agent_status") or {})
            if self.label:
                status.setdefault("label", self.label)
            if final and status.get("phase") not in {"completed", "failed"}:
                status["phase"] = "stopped"
            messages = metadata.get("panel_messages", metadata.get("agent_messages", ()))
            records = load_steps(metadata, self.harness.sequence)
            self.harness.update(messages, status, records)
