"""Executed tools and their results. Each step may span several notifications."""

import html
import time
from html import escape
from typing import Any

from manimux.agents.execution import planner_label
from manimux.agents.visualization import step_event

from .feed import _BIND, _FOLLOW, _KEEP, _RESIZE, _RUN, FeedPanel

_PHASES = {
    "waiting": "waiting for Start",
    "running": "running",
    "paused": "paused",
    "completed": "finished",
    "failed": "failed",
    "stopped": "stopped",
}


def _pre(value: str, css: str = "") -> str:
    return f'<pre class="{css}">{escape(str(value))}</pre>'


def _picture(image: dict) -> str:
    caption = escape(image["caption"])
    src = "data:image/jpeg;base64," + escape(image["jpeg"], quote=True)
    return (
        f'<figure><img alt="{caption}" src="{src}" loading="lazy" '
        'onclick="this.nextElementSibling.firstChild.src=this.src;this.nextElementSibling.showModal()">'
        f'<dialog onclick="this.close()"><img alt="{caption}">'
        f"</dialog><figcaption>{caption}</figcaption></figure>"
    )


def step_html(step: dict, number: int) -> str:
    """Render model and tool text as inert text, including returned exceptions."""
    tools = step.get("tools", [])
    record = step.get("record", {})
    calls = record.get("calls", [])
    if calls:
        tools = [c["tool"] for c in calls]
    labels = " · ".join(escape(name) for name in tools) or "python"
    title = f"Step {number}"
    if record.get("turn") and record["turn"] != number:
        title += f" · Turn {int(record['turn'])}"
    body = _pre(record["code"], "source") if "code" in record else ""
    results = []
    for call in calls:
        text = escape(call["tool"])
        for key in ("target", "center", "point"):
            if key in call:
                xyz = ", ".join(f"{v:.4f}" for v in call[key])
                text += f" · {key.title()} XYZ (m) [{xyz}]"
        results.append(f"<strong>{text}</strong>")
        results.append(
            _pre(call.get("error", call.get("result", "")), "failure" if "error" in call else "")
        )
    if record.get("output"):
        results.append("<strong>Python output</strong>" + _pre(record["output"]))
    if step.get("response"):
        results.append(_pre(step["response"]))
    images = record.get("images", [])
    if images:
        caption = "1 image" if len(images) == 1 else f"{len(images)} images"
        body += (
            f"<details open><summary>{caption}</summary>"
            + "".join(_picture(i) for i in images)
            + "</details>"
        )
    if results:
        caption = "Results"
        if any("error" in c for c in calls):
            caption += " · error"
        body += f"<details><summary>{caption}</summary>" + "".join(results) + "</details>"
    return f'<article class="mx-harness-step"><b>{title}</b> <code>{labels}</code>{body}</article>'


def header_html(
    *, phase: str, elapsed_s: float | None, count: int, replied: bool, label: str = ""
) -> str:
    status = _PHASES.get(phase, phase or "ready")
    if elapsed_s is not None:
        status += f" · {int(elapsed_s) // 60:02d}:{int(elapsed_s) % 60:02d}"
    if phase == "running" and not replied:
        status += " · planner is thinking"
    live = " live" if phase == "running" else ""
    current = f" · Step {count}" if count else ""
    return (
        '<div class="manimux-agent-feed-root">'
        f'<div class="manimux-agent-feed-grip" title="Drag to resize" '
        f'onmousedown="{_RESIZE}"></div>'
        f'<span class="manimux-agent-feed-dot{live}"></span><b>Harness</b> {html.escape(label)} · '
        f"{html.escape(status)}{current}</div>{_RUN.format(_BIND)}"
    )


class HarnessPanel(FeedPanel):
    """Group tool invocations and results by execution step."""

    def __init__(self, gui: Any) -> None:
        super().__init__(gui)
        self._steps: list[dict[str, Any]] = []
        self.reset()

    def reset(self) -> None:
        for slot in self._slots[: len(self._steps)]:
            slot.content = ""
        self._steps = []
        self.sequence = 0
        self.step_count = 0
        self._label = ""
        self._phase = ""
        self._replied = False
        self._running_since: float | None = None
        self._elapsed_s: float | None = None
        self._header = None
        self.render_header()

    def _append(self, step: dict) -> None:
        self._ensure_slots()
        self.step_count += 1
        step["number"] = self.step_count
        self._steps.append(step)
        if len(self._steps) > _KEEP:
            self._steps.pop(0)
            # Viser orders siblings on insertion, not on an order property update.
            self._slots.pop(0).remove()
            with self.container:
                self._slots.append(self._gui.add_html(""))

    def update(
        self,
        messages: list[dict[str, Any]],
        status: dict[str, Any],
        records: dict[str, dict] | None = None,
    ) -> None:
        records = records or {}
        dirty = set()
        for message in sorted(messages, key=lambda m: m["sequence"]):
            if message["sequence"] <= self.sequence:
                continue
            self.sequence = message["sequence"]
            kind, tag, text = step_event(message)
            if kind in {"step", "call"}:
                if not tag or not self._steps or self._steps[-1].get("tag") != tag:
                    self._append({"tag": tag, "tools": []})
                step = self._steps[-1]
                if kind == "call":
                    step["tools"].append(text)
                if kind == "step" and not tag and text:
                    step["tools"].append(text)
                if tag in records:
                    step["record"] = records[tag]
                elif kind == "step" and "record" in message:
                    step["record"] = message["record"]
            elif kind == "result" and self._steps:
                self._steps[-1]["response"] = text
            elif kind == "error":
                self._append({"tools": ["error"], "response": text})
            else:
                continue
            dirty.add(self.step_count)
        for i, step in enumerate(self._steps):
            if step["number"] in dirty:
                self._slots[i].content = step_html(step, step["number"]) + _RUN.format(_FOLLOW)
        self._replied = (
            self._replied
            or bool(self._steps)
            or any(m["kind"] in {"model", "answer"} for m in messages)
        )
        phase = str(status.get("phase", self._phase))
        if phase == "running" and self._running_since is None:
            self._running_since = time.monotonic()
        self._phase = phase
        if status.get("label") or status.get("framework") or not self._label:
            self._label = planner_label(status)
        if self._running_since is not None and phase in {"running", "paused"}:
            self._elapsed_s = time.monotonic() - self._running_since
        self.render_header()

    def render_header(self) -> None:
        content = header_html(
            phase=self._phase,
            elapsed_s=self._elapsed_s,
            count=self.step_count,
            replied=self._replied,
            label=self._label,
        )
        if content != self._header:
            self._header = content
            self.header.content = content
