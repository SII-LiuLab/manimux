"""Read Fast-RUA display artifacts without importing the model or robot SDK."""

import json
import re
from pathlib import Path


def replies(folder: Path, *, final: bool) -> list[dict]:
    replies = []
    epochs = [d for d in folder.glob("episode-*") if re.fullmatch(r"episode-[0-9]+", d.name)]
    for directory in sorted(epochs, key=lambda d: int(d.name[8:])):
        path = directory / "model-output.jsonl"
        if path.resolve() != path or not path.is_file() or path.stat().st_size > 4 << 20:
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                reply = json.loads(line)
                if (
                    isinstance(reply, dict)
                    and isinstance(reply.get("turn"), int)
                    and isinstance(reply.get("content"), str)
                ):
                    replies.append(dict(reply, epoch=int(directory.name[8:])))
    return replies


def steps_by_tag(folder: Path, tags: set[str]) -> dict[str, dict]:
    steps = {}
    for tag in tags:
        if not re.fullmatch(r"[0-9]+/[0-9]+", tag):
            continue
        epoch, cell = tag.split("/")
        path = folder / f"episode-{epoch}" / f"harness-{cell}.json"
        try:
            if path.resolve() != path or path.stat().st_size > 16 << 20:
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(record, dict) and str(record.get("cell")) == cell:
                steps[tag] = record
        except (OSError, ValueError, RuntimeError):
            # Missing local artifacts must not interrupt live state display.
            continue
    return steps
