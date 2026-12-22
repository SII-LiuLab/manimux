"""Derive stable choice IDs and operator labels from a frozen rubric."""


from typing import NamedTuple

from manimux.evaluation.rubric import count_result, stage_option


class Score(NamedTuple):
    result: str | None
    caption: str
    stage_id: str | None = None
    count: int | None = None


def selected_score(profile, stages, choice, count, invalid) -> Score:
    """Use the same result for the live preview and the submitted label."""
    if invalid:
        return Score("invalid", "Invalid trial · excluded from results.")
    if profile["kind"] == "binary":
        result = {"Completed": "success", "Not completed": "failure"}.get(choice)
        return Score(result, "Select Completed or Not completed." if not result else choice)
    if profile["kind"] == "stages":
        stage = stages.get(choice)
        if stage is None:
            return Score(None, "Select a result.")
        option = stage_option(profile, stage)
        result = "success" if option["success"] else "failure"
        title = f"Score {option['score']:g}"
        completed = None
    else:
        if count == "unlabeled":
            return Score(None, "Select a completed count.")
        completed, target = int(count), profile["target_count"]
        result = count_result(profile, completed)
        title = f"{completed}/{target} · {100 * completed / target:.1f}%"
        stage = None
    status = "Completed" if result == "success" else "Not completed"
    return Score(result, f"**{title}** · {status}", stage, completed)


def score_choices(profile: dict) -> tuple[dict, dict, dict]:
    stages, results, counts = {}, {}, {}
    if profile["kind"] == "stages":
        for option in profile["options"]:
            name, score = option["label"], option["score"]
            key = f"{name} · {score:g}"
            stages[key] = option["id"]
            results[key] = f"{score:.2f} · {name}"
    else:
        results = {"Completed": "1 · Completed", "Not completed": "0 · Not completed"}
    if profile["kind"] == "count":
        target = profile["target_count"]
        for value in range(target + 1):
            counts[str(value)] = f"{value / target:g} · {profile['count_label']}: {value}/{target}"
    return stages, results, counts
