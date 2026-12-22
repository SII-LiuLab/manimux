"""Translate complete planner transcript blocks into visible model turns."""

from pathlib import Path

from .transcript import parse_transcript


def replies(folder: Path, *, final: bool) -> list[dict]:
    replies = []
    paths = sorted((folder / "planner").glob("*_planner.txt"))
    if not paths or paths[0].resolve() != paths[0] or paths[0].stat().st_size > 16 << 20:
        return []
    blocks = parse_transcript(paths[0].read_text(errors="replace"))
    # The last planner block can still be growing until exit.
    for block in blocks if final else blocks[:-1]:
        if block["kind"] == "answer":
            replies.append(dict(turn=len(replies) + 1, content=block["text"]))
    return replies


def tool_event(message: dict) -> str:
    return "result" if message.get("tag") == "tool<-" else "call"
