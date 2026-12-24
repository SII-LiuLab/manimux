from __future__ import annotations

import argparse
import hashlib
import json
import logging
import multiprocessing as mp
import signal
import subprocess
import uuid
from copy import deepcopy
from datetime import UTC, datetime
from json import dumps, loads
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from manimux.configuration import _merge as _merge
from manimux.configuration import _merge_executor as _merge_executor
from manimux.configuration import _resolve_camera_references as _resolve_camera_references
from manimux.configuration import read_camera_recipe as read_camera_recipe
from manimux.configuration import read_yaml as read_yaml
from manimux.experiment import control_profile_parameters as control_profile_parameters
from manimux.experiment import load_config as load_config
from manimux.experiment import load_runtime_config as _load_config
from manimux.experiment import prepare_experiment as prepare_experiment
from manimux.experiment import read_experiment as read_experiment
from manimux.experiment import run_parameters as run_parameters
from manimux.experiment import trial_config as _trial_config
from manimux.station import DEFAULT_LOCAL_PATH as DEFAULT_LOCAL_PATH
from manimux.station import bind_station as bind_station
from manimux.station import load_local as load_local
from manimux.station import resolve_local_path as resolve_local_path

if TYPE_CHECKING:
    from manimux.runtime.lock import RuntimeInstanceLock


def _handle_termination(_signum: int, _frame: object) -> None:
    """Route SIGTERM through the same orderly shutdown path as Ctrl-C."""

    raise KeyboardInterrupt


def _git_sha(workdir: Path | None = None) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=workdir,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _create_run_dir(config: dict, config_path: Path, *, mode: str,
                    experiment_selection: dict | None = None) -> Path:
    from manimux.recording.provenance import (
        capture_source_provenance,
        deployment_artifact_provenance,
    )

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"session-{timestamp}-{uuid.uuid4().hex[:8]}"
    run_dir = config["run"]["output_dir"] / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved_config = config_path.expanduser().resolve()
    config_sha256 = (experiment_selection["config_sha256"] if experiment_selection else
                     hashlib.sha256(resolved_config.read_bytes()).hexdigest())
    repository_root = Path(__file__).resolve().parents[1]
    recipe = config.get("policy_server", {})
    sources = capture_source_provenance(repository_root, policy_name=recipe.get("policy_name"))
    repositories = sources["repositories"]
    with (run_dir / "session-manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "session_id": run_id,
                "mode": mode,
                "workflow": "experiment" if experiment_selection else "trial",
                "created_at": datetime.now(UTC).isoformat(),
                "git_sha": repositories["manimux"].get("head"),
                "xpolicylab_git_sha": (
                    repositories["xpolicylab"].get("head") if "xpolicylab" in repositories
                    else _git_sha(repository_root / "third_party" / "XPolicyLab")
                ),
                "source_provenance": sources,
                "deployment_artifacts": deployment_artifact_provenance(recipe),
                "config_path": str(resolved_config),
                "config_sha256": config_sha256,
                "config": loads(dumps(deepcopy(config), default=str)),
                "config_sources": config.get("config_sources", {}),
                **({"collection": config["collection"]} if "collection" in config else {}),
                **({"experiment_selection": experiment_selection} if experiment_selection else {}),
            },
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
    return run_dir


def _run_once(
    config_path: Path, executor: str | None = None, *, local: Path | None = None,
    control_timing: bool = False, output_dir: Path | None = None,
) -> int:
    from manimux.runtime import build_runtime
    from manimux.runtime.lock import RuntimeLockError

    config = _trial_config(
        _load_config(config_path, executor, local=local, control_timing=control_timing),
        config_path, output_dir,
    )
    try:
        with _runtime_lock(config, config_path, mode="run"):
            run_dir = _create_run_dir(config, config_path, mode="run")
            result = build_runtime(config, run_dir, launch_mode="run").run()
    except KeyboardInterrupt:
        print("interrupted; robot shutdown and partial episode save completed")
        return 130
    except RuntimeLockError as exc:
        print(f"runtime not started: {exc}")
        return 2
    status = "completed" if result.run_completed else "FAULT"
    print(
        f"{status} {result.steps} steps; reason={result.terminal_reason}; "
        f"accepted={result.accepted_plans} rejected={result.rejected_plans}; "
        f"episode={result.episode_dir}"
    )
    return 0 if result.run_completed else 2


def _run_interactive(
    config_path: Path | None, executor: str | None = None, *, local: Path | None = None,
    control_timing: bool = False,
    collection: Path | None = None, experiment_id: str | None = None,
    output_dir: Path | None = None,
) -> int:
    # Session/recovery dependencies are only needed for the interactive service.
    from manimux.runtime.lock import RuntimeLockError
    from manimux.session import RuntimeSessionService

    catalog = None
    if collection is not None:
        from manimux.collections import load_collection
        if executor is not None or control_timing or output_dir is not None:
            raise ValueError(
                "Config-list runs own their output root and variant parameters; edit the YAML"
            )
        catalog = load_collection(collection, local=local, experiment=experiment_id)
        first = catalog.choices[catalog.default_id]
        config_path, config = first.path, deepcopy(first.config)
    else:
        config = _trial_config(
            _load_config(config_path, executor, local=local, control_timing=control_timing),
            config_path, output_dir,
        )
    if experiment_id is not None and collection is None:
        raise ValueError("--experiment-id requires --config-list")

    # Preserve the historical record/protocol mode; the public command is now run.
    def create_selection_dir(choice_id: str) -> Path:
        choice = catalog.choices[choice_id]
        return _create_run_dir(choice.config, choice.path, mode="serve",
                               experiment_selection=catalog.selection(choice_id))

    def create_pose_dir(selected: dict) -> Path:
        from manimux.configuration import initial_pose_metadata
        if catalog:
            choice_id = selected["collection"]["experiment_id"]
            choice = catalog.choices[choice_id]
            selection = {**catalog.selection(choice_id), "initial_pose": initial_pose_metadata(selected)}
            return _create_run_dir(selected, choice.path, mode="serve", experiment_selection=selection)
        return _create_run_dir(selected, config_path, mode="serve")

    try:
        with _runtime_lock(config, config_path, mode="serve"):
            run_dir = (create_selection_dir(catalog.default_id) if catalog else
                       _create_run_dir(config, config_path, mode="serve"))
            RuntimeSessionService(
                config, run_dir, experiment_list=catalog,
                selection_dir_factory=create_selection_dir if catalog else None,
                pose_dir_factory=create_pose_dir,
                allow_experiments=catalog is not None,
            ).serve()
    except KeyboardInterrupt:
        print("runtime service stopped by operator")
        return 130
    except RuntimeLockError as exc:
        print(f"runtime service not started: {exc}")
        return 2
    return 0


def _runtime_lock(
    config: dict,
    config_path: Path,
    *,
    mode: str,
) -> RuntimeInstanceLock:
    from manimux.runtime.lock import RuntimeInstanceLock

    identity = config["robogui"]["robot"].strip() or config["robot"]["type"]
    return RuntimeInstanceLock(identity, mode=mode, config_path=config_path)


def _add_runtime_arguments(parser: argparse.ArgumentParser, *, allow_list: bool = False) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    if allow_list:
        source.add_argument(
            "--config-list", type=Path, help="Config list with trial plan and recording root"
        )
        parser.add_argument("--experiment-id", help="Initially select this config-list entry")
    parser.add_argument(
        "--output-dir", type=Path,
        help="Trial recording root for --config only; default: <run.output_dir>/trials",
    )
    parser.add_argument(
        "--local", type=Path,
        help="Station bindings (default: manimux/configs/local/station.yaml)",
    )
    parser.add_argument("--executor", choices=("direct", "smooth", "mpc"))
    parser.add_argument(
        "--control-timing", action="store_true",
        help="Collect bounded per-cycle timings; save and summarize when the rollout ends",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Runtime diagnostic verbosity (default: INFO)",
    )


def _inspection_summary(config: dict[str, Any]) -> dict[str, Any]:
    """Describe effective settings without copying station bindings or provider options."""
    from manimux.policies.base import action_interval

    robot, run, policy = config["robot"], config["run"], config["policy"]
    steps, hz = run["max_control_steps"], robot["control_hz"]
    row = {
        "task": (config.get("experiment") or {}).get("task"),
        "robot": robot.get("type"),
        "execute": robot["options"].get("execute"),
        "move_to_start_on_connect": robot["options"].get("move_to_start_on_connect"),
        "execution_mode": run["execution_mode"],
        "worker": policy.get("worker"),
        "policy_name": (config.get("policy_server") or {}).get("policy_name"),
        "algorithm": config["inference"]["algorithm"],
        "request_trigger": config["inference"]["request_trigger"],
        "chunk_policy_steps": config["inference"]["chunk_policy_steps"],
        "executor": config["executor"]["type"],
        "action_interval_s": action_interval(policy),
        "horizon_policy_steps": policy["horizon_policy_steps"],
        "control_hz": hz,
        "max_control_steps": steps,
        "nominal_budget_s": steps / hz if steps else None,
        "video_fps": config["recording"]["video_fps"],
    }
    if "collection" in config:
        template = run.get("experiment_template") or {}
        layouts, repeats = len(template.get("layout_ids", [])), template.get("repeats")
        row.update(
            id=config["collection"]["experiment_id"],
            require_reference=template.get("require_reference", False),
            layout_count=layouts,
            repeats=repeats,
            planned_trials=layouts * repeats if layouts and repeats else None,
            rejected_history_count=len(config["collection"]["history_rejected"]),
        )
    return row


def _inspect(args: argparse.Namespace) -> None:
    if args.config is not None:
        if args.index or args.experiment_id:
            raise ValueError("--index and --experiment-id require --config-list")
        config = _trial_config(
            _load_config(args.config, local=args.local), args.config, args.output_dir
        )
        trial = (
            _inspection_summary(config) if args.summary else {"workflow": "trial", "config": config}
        )
        print(json.dumps(trial, indent=2, default=str, ensure_ascii=False))
        return

    if args.output_dir is not None:
        raise ValueError("--output-dir is for --config trials; config lists own recording.root")
    from manimux.collections import load_collection, write_inventory

    catalog = load_collection(args.config_list, local=args.local, experiment=args.experiment_id)
    rows = []
    for choice in catalog.choices.values():
        c = choice.config
        if args.summary:
            rows.append({**_inspection_summary(c), "selected": choice.id == catalog.default_id})
            continue
        rows.append(
            {
                **choice.metadata(),
                "output_dir": str(c["run"]["output_dir"]),
                "inference": c["inference"],
                "history_sessions": len(c["run"]["history_sessions"]),
                "history_rejected": c["collection"]["history_rejected"],
            }
        )
    print(json.dumps(rows, indent=2, default=str, ensure_ascii=False))
    if args.index:
        first = catalog.choices[catalog.default_id].config["collection"]
        print(write_inventory(Path(first["root"]) / first["id"]))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="manimux")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser(
        "run", help="try one config or manage a config list; --once exits after one trial"
    )
    _add_runtime_arguments(run_parser, allow_list=True)
    run_parser.add_argument(
        "--once", action="store_true",
        help=("Run one standalone --config rollout and exit; connects immediately "
              "(GUI still gates Start)"),
    )
    inspect_parser = subparsers.add_parser(
        "inspect", help="Validate configuration without starting services"
    )
    source = inspect_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--config-list", type=Path)
    inspect_parser.add_argument("--output-dir", type=Path, help="Trial recording root for --config")
    inspect_parser.add_argument("--local", type=Path)
    inspect_parser.add_argument("--experiment-id")
    output = inspect_parser.add_mutually_exclusive_group()
    output.add_argument("--index", action="store_true", help="Refresh derived record index")
    output.add_argument(
        "--summary", action="store_true", help="Print compact, read-only JSON for comparison"
    )
    engine = subparsers.add_parser("engine", help="Check or serve a local model engine")
    engine.add_argument("--config", type=Path, required=True, help="Engine recipe")
    engine.add_argument("--local", type=Path, required=True, help="Station paths")
    mode = engine.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Offline check with GPUs hidden")
    mode.add_argument("--serve", action="store_true", help="Serve in the foreground")
    from manimux.deployment import add_commands
    add_commands(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    mp.freeze_support()
    signal.signal(signal.SIGTERM, _handle_termination)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "engine":
        from manimux.engines import load_engine

        try:
            return load_engine(args.config).run(args.local, check=args.check)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.command in {"doctor", "up", "status", "attach"}:
        from manimux.deployment import main as deployment_main
        return deployment_main(args)
    if args.command == "run":
        if args.once and args.config_list is not None:
            parser.error(
                "--once requires a standalone --config; "
                "select a concrete variant with --config for a standalone trial"
            )
        if args.experiment_id is not None and args.config_list is None:
            parser.error("--experiment-id requires --config-list")
    if args.command == "inspect":
        try:
            _inspect(args)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            parser.error(str(exc))
        return 0
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.command == "run":
        if args.once:
            return _run_once(
                args.config, args.executor, local=args.local, control_timing=args.control_timing,
                output_dir=args.output_dir,
            )
        return _run_interactive(
            args.config, args.executor, local=args.local, control_timing=args.control_timing,
            collection=args.config_list, experiment_id=args.experiment_id,
            output_dir=args.output_dir,
        )
    raise AssertionError(f"unhandled command {args.command}")
