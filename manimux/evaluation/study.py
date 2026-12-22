"""Study progress from recorded trials, independent of the operator UI."""
from __future__ import annotations

import hashlib
import json
import re
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple


def reference_task(task: str, available: tuple[str, ...]) -> str:
    """Match a task prompt to a gallery without guessing semantic synonyms."""
    def normalize(value: str) -> str:
        return re.sub(r"[^\w]+", "_", value.casefold()).strip("_")
    matches = [name for name in available if normalize(name) == normalize(task)]
    return matches[0] if len(matches) == 1 else ""


def next_repeat(used: set[int], limit: int | None) -> int:
    repeat = 1
    while repeat in used:
        repeat += 1
    if limit is not None and repeat > limit:
        raise ValueError(f"All {limit} repeats are scored for this layout. Choose another layout.")
    return repeat


def _score_only_progress_credit(episode: Path, meta: bytes, label: bytes) -> bool:
    """Accept an explicit, evidence-bound annotation; never infer credit from a label."""
    try:
        credit = json.loads((episode / "evaluation/progress-credit.json").read_text())
    except (OSError, ValueError):
        return False
    return (
        isinstance(credit, dict)
        and credit.get("schema") == "score-only-progress-v1"
        and credit.get("approved") is True
        and isinstance(credit.get("reason"), str) and bool(credit["reason"].strip())
        and credit.get("meta_sha256") == hashlib.sha256(meta).hexdigest()
        and credit.get("human_label_sha256") == hashlib.sha256(label).hexdigest()
    )


class StudyProgress(NamedTuple):
    completed: dict[tuple[str, str], set[int]]
    unscored: dict[str, Path]
    remaining: list[dict[str, Any]]


def _method(meta):
    return meta.get("experiment_name", ""), meta.get("condition", "")


def _scan(root, sessions, task):
    """Read each trial once. Invalid labels never turn back into pending reviews."""
    folders = set(sessions)
    if root is not None:
        folders.update(root.glob("session-*"))
    paths = {p.resolve() for folder in folders for p in folder.glob("rollout-*/meta.json")}
    scores, pending = {}, {}
    for path in sorted(paths, reverse=True):
        episode = path.parent
        result = episode / "result.json"
        label = episode / "evaluation/human-label.json"
        if not result.is_file():
            continue
        try:
            raw = path.read_bytes()
            meta = json.loads(raw)
            if (not isinstance(meta, dict) or not meta.get("experiment_mode")
                    or meta.get("task") != task):
                continue
            frozen = meta.get("identity_frozen") and not episode.name.endswith(".partial")
            slot, repeat = meta.get("layout_id", ""), meta.get("repeat_id")
            if not label.exists():
                outcome = json.loads(result.read_bytes())
                if not frozen or not isinstance(outcome, dict) or outcome.get("incomplete"):
                    continue
                steps = outcome.get("steps")
                if isinstance(steps, int) and steps > 0:
                    name = f"Layout {slot or '—'} · Repeat {repeat or '—'}"
                    pending[f"{name} · {episode.parent.name}/{episode.name}"] = episode
                continue
            data = label.read_bytes()
            rating = json.loads(data)
            if (not isinstance(rating, dict)
                    or rating.get("task_result") not in {"success", "failure"}):
                continue
            if not frozen and not _score_only_progress_credit(episode, raw, data):
                continue
            if type(repeat) is int and repeat > 0:
                key = (slot, (meta.get("reference_layout") or {}).get("sha256", ""))
                scores.setdefault(_method(meta), {}).setdefault(key, set()).add(repeat)
        except (OSError, ValueError):
            continue
    return scores, pending


def study_progress(root, task, defaults, *, history_sessions=(), choices=(), reference_sha=None):
    """Share scans and reference hashes within this refresh only."""
    @cache
    def scan(folder, sessions):
        return _scan(folder, sessions, task)

    @cache
    def digest(layout):
        try:
            return reference_sha(layout) if reference_sha else ""
        except (OSError, ValueError):
            return ""

    scores, pending = scan(root, tuple(history_sessions))
    rows = []
    for choice in choices:
        study = choice.get("study") or {}
        template = study.get("experiment_template") or {}
        layouts, repeats = template.get("layout_ids") or [], template.get("repeats")
        if choice.get("task") != task or not layouts or not repeats:
            continue
        sessions = tuple(Path(p) for p in study.get("history_sessions", []))
        by_method, _ = scan(Path(study["output_dir"]), sessions)
        history = by_method.get(_method(study.get("research_defaults", {})), {})
        missing = [
            (layout, repeat) for layout in layouts for repeat in range(1, repeats + 1)
            if repeat not in history.get((layout, digest(layout)), set())
        ]
        rows.append({"id": choice["id"], "label": choice["label"],
                     "total": len(layouts) * repeats, "missing": missing})
    return StudyProgress(scores.get(_method(defaults), {}), pending, rows)


def completed_repeats(root, task, defaults, *, history_sessions=()):
    return _scan(root, history_sessions, task)[0].get(_method(defaults), {})


def unscored_experiments(root, task, *, history_sessions=()):
    return _scan(root, history_sessions, task)[1]


def remaining_trials(choices, task, reference_sha):
    return study_progress(None, task, {}, choices=choices,
                          reference_sha=lambda slot: reference_sha.get(slot, "")).remaining
