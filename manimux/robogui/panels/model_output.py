"""Assistant replies independent of Harness steps and policy plans."""

import html
import json
from typing import Any

from manimux.agents.visualization import agent_directory, inline_reply, load_replies

from .feed import _BIND, _FOLLOW, _KEEP, _RESIZE, _RUN, FeedPanel


def _reply_html(reply: dict) -> str:
    title = f"Turn {reply['turn']}"
    if reply.get("epoch"):
        title = f"Resume {reply['epoch']} · {title}"
    body = f"<b>{title}</b>"
    if reply["content"]:
        body += f"<pre>{html.escape(reply['content'])}</pre>"
    calls = reply.get("tool_calls")
    if isinstance(calls, list) and calls:
        raw = json.dumps(calls, ensure_ascii=False, indent=2)
        functions = [c.get("function") for c in calls if isinstance(c, dict)]
        preview = " · ".join(
            f"{f.get('name', '')} {f.get('arguments', '')}"
            for f in functions
            if isinstance(f, dict)
        )
        body += (
            f"<details><summary>tool_calls ({len(calls)})"
            f"<code>{html.escape(preview[:200])}</code></summary>"
            f"<pre>{html.escape(raw)}</pre></details>"
        )
    elif not reply["content"]:
        body += "Empty reply"
    return f'<article class="mx-model-turn">{body}</article>'


class ModelOutput(FeedPanel):
    """Display assistant turns independently of executed tools and action plans."""

    def __init__(self, gui: Any) -> None:
        super().__init__(gui)
        resize = _RESIZE.replace("--manimux-agent-feed-height", "--manimux-model-output-height")
        self.header.content = (
            '<div class="manimux-agent-feed-root manimux-model-output-root">'
            '<div class="manimux-agent-feed-grip" title="Drag to resize" '
            f'onmousedown="{resize}"></div>'
            f"<b>Model Output</b></div>{_RUN.format(_BIND)}"
        )
        self._replies = []
        self.reset()

    def reset(self, metadata: dict | None = None) -> None:
        for slot in self._slots[: len(self._replies)]:
            slot.content = ""
        self._replies = []
        self._folder = agent_directory(metadata or {})
        self._final = False
        self.sequence = 0

    def update(self, metadata: dict, since: int | None = None, *, final: bool = False) -> None:
        since = self.sequence if since is None else since
        messages = sorted(
            (
                m
                for m in metadata.get("panel_messages", metadata.get("agent_messages", ()))
                if m["sequence"] > since
            ),
            key=lambda m: m["sequence"],
        )
        if messages:
            self.sequence = messages[-1]["sequence"]
        finished = final or metadata.get("agent_status", {}).get("phase") in {
            "completed",
            "failed",
            "stopped",
        }
        # A gap means the short heartbeat tail may have missed earlier replies.
        new_reply = any(m["kind"] in {"answer", "model"} for m in messages) or (
            messages and (not since or messages[0]["sequence"] > since + 1)
        )
        if not (new_reply or final or (finished and not self._final)):
            return
        self._final = finished
        self._folder = agent_directory(metadata) or self._folder
        replies = load_replies(self._folder, final=finished) if self._folder else []
        if not replies:
            replies = list(self._replies)
            for message in messages:
                next_turn = replies[-1]["turn"] + 1 if replies else 1
                reply = inline_reply(message, next_turn, metadata.get("execution_mode"))
                if reply is not None:
                    replies.append(reply)
        if not replies:
            return
        self._ensure_slots()
        replies = replies[-_KEEP:]
        for index, reply in enumerate(replies):
            if index >= len(self._replies) or self._replies[index] != reply:
                self._slots[index].content = _reply_html(reply) + _RUN.format(_FOLLOW)
        for slot in self._slots[len(replies) : len(self._replies)]:
            slot.content = ""
        self._replies = replies
