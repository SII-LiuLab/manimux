"""One Fast-RUA process per operator-controlled rollout. EdgeRuntime owns all devices."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import signal
import subprocess
import threading
import uuid
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from manimux.runtime.dispatch import PolicyDispatch
from manimux.runtime.edge import EdgeRuntime
from manimux.runtime.motion import MotionTools
from manimux.servers.dispatch import DispatchServer, encode_observation

from .calibration import ARMS, VIEWS, validate
from .services import ROOT, UPSTREAM, healthy, profile


class YamDispatch(PolicyDispatch):
    """Fence every pre-pause decision even when Pause and Resume race the supervisor."""

    def __init__(self, config):
        super().__init__(config, policy_enabled=False)
        self.epoch = 0

    def before_tick(self, snapshot, *, paused, home, reference=None):
        with self._lock:
            if self._enabled and (paused or home):
                self.epoch += 1
            return super().before_tick(snapshot, paused=paused, home=home, reference=reference)

    def status(self):
        with self._lock:
            return {**super().status(), "epoch": self.epoch}


class YamMotion(MotionTools):
    """Apply the station workspace and IK checks, then check both TCP paths."""

    def __init__(self, kinematics, options, hz, cal, dispatch):
        super().__init__(kinematics, options, hz)
        self.cal = cal
        self.dispatch = dispatch

    def describe(self):
        return {**super().describe(), "tools": ["move_to", "set_gripper"]}

    def plan(self, tool, arguments, snapshot, reference):
        arguments = dict(arguments)
        if arguments.pop("epoch", None) != self.dispatch.epoch:
            raise ValueError("Stale Fast-RUA decision after Pause or Home")
        motion = super().plan(tool, arguments, snapshot, reference)
        positions = []
        for arm in ARMS:
            group = arm + "_arm"
            world = np.asarray(self.cal["world_from_base"][arm])
            model = self.models[group]
            positions.append(np.stack([(world @ model.fk(q))[:3, 3] for q in motion.groups[group]]))
        if (
            not np.isfinite(positions).all()
            or np.min(np.array(positions)[:, :, 2]) < self.cal["table_z"] + 0.01
        ):
            raise ValueError("YAM grasp point must clear the measured table by 10 mm")
        if np.min(np.linalg.norm(positions[0] - positions[1], axis=1)) < 0.12:
            raise ValueError("YAM grasp points must stay at least 120 mm apart")
        return motion


class FastRUARuntime:
    def __init__(self, config, run_dir, *, launch_mode="serve", offline=False):
        self.config = config = deepcopy(config)
        agent = config["agent"]
        path = Path(agent["config"])
        p = self.profile = profile(path)
        if (
            agent["policy_enabled"]
            or config["robot"]["type"] != "yam"
            or not config["robogui"]["enabled"]
        ):
            raise ValueError("Fast-RUA requires YAM, RoboGUI and no VLA worker")
        cameras = config["camera_server"]["cameras"]
        mapping = config["policy"]["adapter"]["camera_map"]
        hardware = config["robot"]["options"]["component_hardware"]
        serials = {}
        for view in VIEWS:
            camera = cameras[mapping[view]]
            opts = camera["options"]
            if (opts["width"], opts["height"], opts["flip"]) != (640, 480, False):
                raise ValueError(f"{view}: expected unflipped RGB 640x480")
            serials[view] = str(hardware[camera["component"]]["camera_serial"])
        if len(set(serials.values())) != 3:
            raise ValueError("Expected three distinct camera serials")
        cal = yaml.safe_load(p["calibration"].read_text()) if p["calibration"].exists() else None
        validate(cal, serials, motion=p["allow_motion"])
        if p["allow_motion"] and config["robot"]["options"].get("move_to_start_on_connect"):
            raise ValueError("Fast-RUA requires a stationary start")
        if p["allow_motion"] and not config["robot"]["options"]["execute"]:
            raise ValueError("Motion requires a physical execution recipe")
        self.env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join([str(ROOT), str(UPSTREAM / "harness/src")]),
            PYTHONUNBUFFERED="1",
            OPENAI_API_KEY="loopback",
            CUDA_VISIBLE_DEVICES="",
        )
        subprocess.run(
            [agent["python"], "-B", "-c", "import manimux.agents.fast_rua.harness"],
            cwd=ROOT,
            env=self.env,
            timeout=30,
            check=True,
        )
        if not offline:
            healthy(p)
        self.dispatch = YamDispatch(config)
        self.artifacts = (Path(run_dir) / "agents" / f"fast-rua-{uuid.uuid4().hex}").resolve()
        for source in (path, p["engine"], p["motion"], p["calibration"]):
            if source.is_file():
                config.setdefault("config_sources", {})[str(source)] = hashlib.sha256(
                    source.read_bytes()
                ).hexdigest()
        config["run"]["agent_run_dir"] = str(self.artifacts)
        self.options = dict(
            camera_map=mapping,
            serials=serials,
            calibration=cal,
            allow_motion=p["allow_motion"],
            gateway=p["gateway"],
            sam=p["sam"],
            instruction=config["run"]["task_prompt"],
            model=p["model"],
            control_hz=config["robot"]["control_hz"],
            session_id=self.dispatch.session_id,
        )
        self.runtime = EdgeRuntime(config, run_dir, dispatch=self.dispatch, launch_mode=launch_mode)
        kinematics = self.runtime._robot.kinematics
        self.models = kinematics.models
        if set(self.models) != {"left_arm", "right_arm"} or any(
            model.tcp_frame != "grasp_site" for model in self.models.values()
        ):
            raise ValueError("Expected YAM left_arm and right_arm grasp_site models")
        motion = YamMotion(
            kinematics,
            yaml.safe_load(p["motion"].read_text()),
            self.options["control_hz"],
            cal,
            self.dispatch,
        )
        if p["allow_motion"]:
            self.dispatch.motion_tools = motion
        self.stop = threading.Event()
        self.error = None
        self.offline = offline

    def _encode(self, snapshot):
        obs = encode_observation(snapshot)
        obs["tcp"] = {
            group: model.fk(snapshot.state.groups[group]).tolist()
            for group, model in self.models.items()
        }
        return obs

    def _supervise(self, endpoint, token):
        dispatch = self.dispatch
        dispatch.set_agent_status("waiting", framework="fast_rua")
        try:
            while not self.stop.wait(0.05):
                status = dispatch.status()
                if status["closed"] or dispatch.stop_requested:
                    return
                if (
                    status["ready"]
                    and status["enabled"]
                    and self._episode(endpoint, token, status["epoch"])
                ):
                    return
        except Exception as exc:
            self.error = exc
            dispatch.add_agent_messages([{"kind": "error", "text": str(exc)}])
            dispatch.set_agent_status("failed", framework="fast_rua", detail=str(exc))
            dispatch.fail_active("harness_failed")
            # Hold until the operator chooses Finish. A planner failure is not a Home request.

    def _episode(self, endpoint, token, epoch):
        dispatch = self.dispatch
        folder = self.artifacts / f"episode-{epoch}"
        folder.mkdir(parents=True)
        (folder / "episode.json").write_text(json.dumps(dict(self.options, epoch=epoch), indent=2))
        dispatch.set_agent_status("running", framework="fast_rua")
        with (
            (folder / "harness.log").open("w") as log,
            (folder / "tools.jsonl").open("w+") as events,
        ):
            process = subprocess.Popen(
                [
                    self.config["agent"]["python"],
                    "-B",
                    "-m",
                    "manimux.agents.fast_rua.harness",
                    endpoint,
                ],
                env=dict(self.env, MANIMUX_DISPATCH_TOKEN=token),
                cwd=folder,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                while not self.stop.wait(0.05):
                    status = dispatch.status()
                    if status["closed"] or dispatch.stop_requested:
                        return True
                    if status["epoch"] != epoch:
                        dispatch.set_agent_status("paused", framework="fast_rua")
                        return False
                    # Once exit is observed, drain the final complete cell before the verdict.
                    exited = process.poll() is not None
                    while True:
                        position = events.tell()
                        line = events.readline()
                        if not line.endswith("\n"):
                            events.seek(position)
                            break
                        dispatch.add_agent_messages([json.loads(line)])
                    if exited:
                        if process.returncode != 0:
                            raise RuntimeError(f"Fast-RUA failed. See {folder / 'harness.log'}")
                        result = json.loads((folder / "finish.json").read_text())
                        dispatch.add_agent_messages([{"kind": "answer", "text": result["summary"]}])
                        dispatch.set_agent_status("completed", framework="fast_rua", verdict=result)
                        return True
                return True
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()

    def run(self):
        if self.offline:
            raise RuntimeError("Offline checks cannot run a robot")
        token = secrets.token_urlsafe(32)
        with DispatchServer(
            self.dispatch, port=0, token=token, observation_encoder=self._encode
        ) as server:
            supervisor = threading.Thread(
                target=self._supervise,
                name="fast-rua-supervisor",
                args=(f"http://127.0.0.1:{server.port}", token),
            )
            supervisor.start()
            try:
                result = self.runtime.run()
            finally:
                self.dispatch.close("runtime_stopped")
                self.stop.set()
                supervisor.join()
            if self.error:
                raise RuntimeError(str(self.error)) from self.error
            return result


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    from manimux.experiment import load_runtime_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--local", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        config = load_runtime_config(args.config, local=args.local)
        runtime = FastRUARuntime(config, Path(folder), offline=True)
        print(json.dumps(runtime.options, indent=2))
