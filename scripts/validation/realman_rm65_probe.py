"""Load the RM65-6FB model, optionally sampling a read-only controller session."""

import argparse
import json
from pathlib import Path
from typing import Any

from manimux.cli import bind_station
from manimux.clock import SystemClock
from manimux.embodiments.robot import build_robot

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[2] / "manimux/configs/embodiment/robot/realman_rm65.yaml"
)


def robot_config(config: Path, local: Path | None = None) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "robot": {
            "type": "realman",
            "config": config,
            "group_dims": {"arm": 6},
            "options": {"execute": False},
        }
    }
    if local is not None:
        raw = bind_station(raw, local)
    return raw["robot"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--local", type=Path, help="private station YAML")
    parser.add_argument("--read-state", action="store_true", help="connect in read-only mode")
    args = parser.parse_args()
    if args.read_state and args.local is None:
        parser.error("--read-state requires --local")

    robot = build_robot(robot_config(args.config, args.local), SystemClock())
    if not args.read_state:
        dimensions = {
            name: model.num_coordinates for name, model in robot.kinematics.models.items()
        }
        print(json.dumps({"group_dims": dimensions}, sort_keys=True))
        return
    robot.connect()
    try:
        state = robot.get_state()
        print(json.dumps({"joints_rad": state.groups["arm"].tolist()}, allow_nan=False))
    finally:
        robot.close()


if __name__ == "__main__":
    main()
