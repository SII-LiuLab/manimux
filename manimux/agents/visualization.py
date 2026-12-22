"""Read-only adapters for older agent messages and local artifacts."""

import re
from pathlib import Path

from .fast_rua import visualization as fast_rua
from .rpent import visualization as rpent


def agent_directory(metadata: dict) -> Path | None:
    prefix = {"fast_rua": "fast-rua", "rpent": "rpent"}.get(metadata.get("execution_mode"))
    folder = Path(metadata.get("agent_run_dir") or "")
    root = Path(metadata.get("run_dir") or "")
    if not (
        root.is_absolute()
        and folder.parent == root / "agents"
        and prefix
        and re.fullmatch(prefix + r"-[0-9a-f]{32}", folder.name)
    ):
        return None
    return folder


def load_replies(folder: Path, *, final: bool) -> list[dict]:
    try:
        if folder.resolve() != folder:
            return []
        if re.fullmatch(r"rpent-[0-9a-f]{32}", folder.name):
            return rpent.replies(folder, final=final)
        if re.fullmatch(r"fast-rua-[0-9a-f]{32}", folder.name):
            return fast_rua.replies(folder, final=final)
    except (OSError, ValueError, RuntimeError):
        # Remote and missing artifacts must not interrupt live state.
        pass
    return []


def load_steps(metadata: dict, since: int) -> dict[str, dict]:
    """Read each changed cell once, outside the control lock. No image heartbeats."""
    if metadata.get("execution_mode") != "fast_rua":
        return {}
    tags = {
        m.get("tag", "")
        for m in metadata.get("agent_messages", ())
        if m.get("sequence", 0) > since and m.get("kind") in ("tool", "harness")
    }
    if not tags:
        return {}
    folder = agent_directory(metadata)
    if folder is None:
        return {}
    return fast_rua.steps_by_tag(folder, tags)


def inline_reply(message: dict, next_turn: int, mode: str | None) -> dict | None:
    """Normalize generic model messages and legacy remote planner answers."""
    if message["kind"] == "model" and ("content" in message or "tool_calls" in message):
        return {
            "turn": int(message.get("turn", next_turn)),
            "content": str(message.get("content") or ""),
            "tool_calls": message.get("tool_calls"),
        }
    if message["kind"] == "answer" and mode == "rpent":
        return {"turn": next_turn, "content": message["text"]}
    return None


def step_event(message: dict) -> tuple[str, str, str]:
    """Return event, grouping key and display text for legacy dispatch messages."""
    kind, tag = message["kind"], message.get("tag", "")
    text = message.get("text", "")
    if kind in {"harness", "tool"} and tag and "/" in tag:
        return ("call" if kind == "tool" else "step"), tag, text
    if kind == "tool":
        return rpent.tool_event(message), "", text
    return kind, str(message.get("step_id", "")), text
