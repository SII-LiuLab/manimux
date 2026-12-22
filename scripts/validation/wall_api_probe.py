"""Probe WALL with recorded inputs through a worker and an offline command sink.

No robot or camera driver is constructed. --model-state explicitly selects an
interface-only check when provider-frame transforms are not yet available.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from manimux.cli import load_config
from manimux.policies.response_log import response_log_path
from manimux.policies.worker import PolicyWorkerClient
from manimux.policy_adapter import build_policy_adapter
from manimux.policy_adapter.pose import PoseRequest
from manimux.runtime.timeline import ActionTimeline
from manimux.types import (
    ActionContext,
    InferenceRequest,
    ObservationSnapshot,
    RobotState,
    SensorFrame,
)
from scripts.validation.dream_api_probe import smooth_preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--local")
    parser.add_argument("--recorded-observation", type=Path, required=True)
    parser.add_argument(
        "--model-state",
        type=Path,
        help="JSON left_ee_pose/right_ee_pose [xyz,wxyz]; skips FK/IK/execution",
    )
    parser.add_argument("--task-prompt")
    parser.add_argument("--calls", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.calls <= 10:
        parser.error("--calls must be between 1 and 10")
    config = load_config(args.config, local=args.local)
    if config["policy"]["worker"] != "wall_api" or config["executor"]["type"] != "smooth":
        parser.error("Select a wall_api + Smooth configuration")
    if config["execution"]["ik"]["mode"] != "chunk":
        parser.error("This probe exercises chunk IK; select execution.ik.mode=chunk")
    if args.task_prompt:
        config["run"]["task_prompt"] = args.task_prompt
    with np.load(args.recorded_observation, allow_pickle=False) as archive:
        saved = {name: archive[name].copy() for name in archive.files}
    model_state = json.loads(args.model_state.read_text()) if args.model_state else None
    report = {
        "hardware_used": False,
        "input": str(args.recorded_observation.resolve()),
        "input_timestamps": "recorded observations replayed with current request timestamps",
        "mode": "interface_only" if model_state is not None else "offline_adapter_and_executor",
        "model_state_source": str(args.model_state) if args.model_state else "configured FK",
        "calls": [],
    }
    arrays = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    session = f"wall-api-probe-{time.time_ns()}"
    worker = PolicyWorkerClient(config["policy"], session)
    try:
        adapter = (
            None
            if model_state is not None
            else build_policy_adapter(
                config["robot"], config["policy"], ik_options=config["execution"]["ik"]
            )
        )
        worker.start()
        report["backend"] = worker.capabilities.backend_metadata
        for index in range(args.calls):
            now = time.monotonic_ns()
            state = RobotState(
                {g: saved[f"state__{g}"] for g in config["robot"]["group_dims"]}, now, index
            )
            frames = {
                name: SensorFrame(name, saved[f"image__{name}"], now, index)
                for name in config["policy"]["adapter"]["camera_map"].values()
            }
            source = InferenceRequest(
                session,
                index,
                now,
                now + round(config["policy"]["timeout_s"] * 1e9),
                ObservationSnapshot(state, frames),
                config["run"]["task_prompt"],
            )
            request = (
                adapter.prepare_request(source)
                if adapter is not None
                else PoseRequest(
                    session,
                    index,
                    now,
                    source.deadline_ns,
                    source.observation,
                    source.instruction,
                    model_state,
                    source,
                )
            )
            worker.submit_latest(request)
            response = None
            deadline = time.monotonic() + config["policy"]["timeout_s"] + 5
            while response is None:
                if time.monotonic() > deadline:
                    raise TimeoutError("WALL process worker did not finish")
                response = worker.poll()
                if response is None:
                    time.sleep(0.01)
            if response.error:
                raise RuntimeError(response.error)
            if (response.session_id, response.request_seq, response.observation_time_ns) != (
                session,
                index,
                now,
            ):
                raise RuntimeError("WALL worker lost request association")
            raw = response.raw_action
            row = {
                "index": index,
                "shapes": {g: list(v.shape) for g, v in raw["actions"].items()},
                "timing": raw["sampling_stats"]["wall_api"],
                "response_log": str(
                    response_log_path(
                        config["policy"]["options"].get("response_log_dir"), session, index
                    )
                ),
            }
            for group, values in raw["actions"].items():
                arrays[f"call_{index}_{group}_model_actions"] = values
            if adapter is not None:
                chunk = adapter.decode_action(
                    raw,
                    ActionContext(
                        index,
                        now,
                        response.finished_time_ns,
                        ik_seed=state,
                        observation_state=state,
                    ),
                )
                timeline = ActionTimeline(
                    config["robot"]["group_dims"],
                    action_start_mode=config["inference"]["action_start_mode"],
                )
                admission = timeline.commit(
                    chunk,
                    now_ns=response.finished_time_ns,
                    max_plan_age_ns=round(config["inference"]["max_plan_age_s"] * 1e9),
                    current_command=state.groups,
                    blend_steps=0,
                )
                row["admission"] = asdict(admission)
                row["ik"] = chunk.metadata.get("ik")
                if not admission.accepted:
                    raise ValueError(f"WALL plan rejected: {admission.reason}")
                preview = smooth_preview(config, chunk, state)
                for group, commands in preview.items():
                    arrays[f"call_{index}_{group}_commands"] = commands
                row["commands_finite"] = all(np.isfinite(v).all() for v in preview.values())
                row["command_rows"] = {g: len(v) for g, v in preview.items()}
            report["calls"].append(row)
            print(json.dumps(row), flush=True)
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        worker.close()
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        if arrays:
            np.savez(args.output.with_suffix(".npz"), **arrays)


if __name__ == "__main__":
    main()
