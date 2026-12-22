"""Physical YAM Session for the upstream Fast-RUA Episode and Python kernel."""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from rua_harness.errors import Refused
from rua_harness.kernel.host import CallFailed, Stop
from rua_harness.motion.pose import angles_of, rotation_of
from rua_harness.robot import results as R
from rua_harness.robot.host import PUBLIC, RobotHost
from rua_harness.runtime.episode import Episode, Settings
from rua_harness.runtime.session import Session
from rua_harness.vision.cameras import Camera, check_cam, triangulate
from rua_harness.vision.scene import Scene, View
from rua_harness.vision.spots import on_plane, pixel_of
from scipy.spatial.transform import Rotation

from manimux.agents.dispatch import DispatchClient

from .calibration import ARMS, VIEWS, target_in_base, tool_in_world, transform
from .prompt import render_prompt
from .trace import CellTrace, TracedGateway


class YamScene(Scene):
    table_words = "tabletop"

    def _hover_advice(self, shape, held_by):
        # Upstream hover hints run RoboDojo IK with a different arm model.
        return "Verify the measurement from a second camera before acting."

    def _area(self):
        return self.rig.table_x, self.rig.table_y

    def _grasp_pose(self, arm):
        return self.host.tools[arm]

    def _pictures(self, snap):
        # Do not project RoboDojo link meshes onto YAM. RGB-only masks carry no
        # simulated robot labels. World measurements use the live calibrated views.
        return {
            name: View(
                name,
                snap.seq,
                self.host.cameras[name],
                image,
                {},
                _robot=np.zeros(image.shape[:2], bool),
            )
            for name, image in snap.images.items()
        }


class YamHost(RobotHost):
    """Reuse the native robot API and vision tools, never its simulated driver."""

    def __init__(self, session, observation, scene, attach):
        self.session, self.scene, self.attach = session, scene, attach
        self.cal = session.options["calibration"]
        self.looked = {}
        self.goals = {}
        if self.cal:
            self.rig = SimpleNamespace(
                arms=ARMS,
                table_z=self.cal["table_z"],
                table_x=self.cal["table_x"],
                table_y=self.cal["table_y"],
            )
        self.refresh(observation)
        self.start = {a: p.copy() for a, p in self.tools.items()}
        scene.bind(self)

    def refresh(self, obs):
        self.tools, self.cameras, self.q = {}, {}, {}
        images = {}
        for arm in ARMS:
            group = arm + "_arm"
            q = np.asarray(obs["state"][group], float)
            if q.shape != (7,) or not np.isfinite(q).all():
                raise ValueError(f"{group}: expected 7 finite coordinates, got {q.shape}")
            self.q[arm] = q
            if self.cal:
                self.tools[arm] = tool_in_world(
                    self.cal["world_from_base"][arm], transform(obs["tcp"][group], group)
                )
        for name in VIEWS:
            frame = obs["frames"][self.session.options["camera_map"][name]]
            with Image.open(io.BytesIO(base64.b64decode(frame["data"], validate=True))) as im:
                if im.size != (640, 480) or im.mode != "RGB":
                    raise ValueError(f"{name}: expected RGB 640x480, got {im.mode} {im.size}")
                images[name] = np.array(im)
            if self.cal:
                camera = self.cal["cameras"][name]
                pose = (
                    camera["world_from_camera"]
                    if name == "head"
                    else np.asarray(self.cal["world_from_base"][name.split("_")[0]])
                    @ obs["tcp"][name.replace("_wrist", "_arm")]
                    @ camera["tcp_from_camera"]
                )
                self.cameras[name] = Camera.from_cv(name, camera["K"], pose, 640, 480)
            else:
                self.cameras[name] = SimpleNamespace(width=640, height=480)
        self.snap = SimpleNamespace(images=images, seq=obs["monotonic_ns"], step=self.session.step)

    def pictures_now(self, cams=None):
        return {name: self.snap.images[name] for name in cams or VIEWS}

    def cameras_now(self, cams=None):
        return {name: self.cameras[name] for name in cams or VIEWS}

    def pictures_shown(self):
        self.looked.clear()

    def _to_world(self, cam, xy, *, z=None, pair=None):
        cam = check_cam(cam)
        camera = self.cameras[cam]
        pixel = pixel_of(xy, camera)
        if z is not None:
            if pair is not None or not math.isfinite(float(z)):
                raise Refused("Use either finite z or a pixel pair")
            return on_plane(
                camera,
                pixel,
                float(z),
                "known plane",
                table_z=self.rig.table_z,
                area=(self.rig.table_x, self.rig.table_y),
            )
        if pair is not None:
            other = check_cam(pair[0])
            if other == cam:
                raise Refused("Choose a different camera")
            second = self.cameras[other]
            o1, d1 = camera.ray(pixel)
            o2, d2 = second.ray(pixel_of(pair[1], second))
            point, gap, angle = triangulate(o1, d1, o2, d2)
            if (
                not np.isfinite([*point, gap, angle]).all()
                or angle < 3
                or gap > 0.02
                or (point - o1) @ d1 <= 0
                or (point - o2) @ d2 <= 0
                or point[2] < self.rig.table_z - 0.01
            ):
                raise Refused("Inconsistent pixel pair. Verify both views.")
            return R.Spot(
                tuple(point), cam, pixel, f"{cam} + {other}", gap_mm=1000 * gap, angle_deg=angle
            )
        return self.scene.surface_spot(cam, pixel)

    def _state(self):
        arms = {}
        for arm, pose in self.tools.items():
            q = self.q[arm]
            delta = self.start[arm][:3, :3].T @ pose[:3, :3]
            arms[arm] = R.ArmStatus(
                arm,
                tuple(pose[:3, 3]),
                angles_of(pose[:3, :3]),
                float(q[6]),
                self.goals.get(arm, float(q[6])),
                None,
                tuple(q[:6]),
                float(np.linalg.norm(pose[:3, 3] - self.start[arm][:3, 3])),
                math.degrees(Rotation.from_matrix(delta).magnitude()),
            )
        return R.Status(self.session.step, self.session.step_limit, arms)

    def _task(self):
        poses = {arm: (tuple(p[:3, 3]), angles_of(p[:3, :3])) for arm, p in self.start.items()}
        return R.TaskInfo(
            self.session.instruction, self.session.step, self.session.step_limit, poses
        )

    def _motion(self, tool, arm, **args):
        result = self.session.client.motion(
            tool,
            {"group": arm + "_arm", "epoch": self.session.options["epoch"], **args},
            timeout_s=60,
        )
        if result["state"] != "completed":
            raise Stop(f"Motion ended: {result['state']} {result.get('reason')}")
        self.session.count += 1
        self.refresh(self.session.client.observe())
        return result["completed_motion_steps"]

    def _goto(
        self,
        arm,
        xyz=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        grip=None,
        path="auto",
        dry_run=False,
        contact=False,
        gentle=False,
    ):
        if (
            grip is not None
            or path != "auto"
            or dry_run is not False
            or contact is not False
            or gentle is not False
        ):
            raise Refused(
                "Use auto joint motion and a separate gripper call. No contact or dry run."
            )
        pose = self.tools[arm]
        target = pose.copy()
        for value, relative in ((xyz, False), (by, True)):
            if value is not None:
                v = np.asarray(getattr(value, "xyz", value), float)
                if v.shape != (3,) or not np.isfinite(v).all():
                    raise Refused("Expected 3 finite metres")
                target[:3, 3] = target[:3, 3] + v if relative else v
        angles = tuple(
            old if new is None else float(new)
            for old, new in zip(angles_of(pose[:3, :3]), (pitch, yaw, roll), strict=True)
        )
        if not np.isfinite(angles).all():
            raise Refused("Expected finite angles in degrees")
        if any(a is not None for a in (pitch, yaw, roll)):
            target[:3, :3] = rotation_of(*angles)
        local = target_in_base(self.cal["world_from_base"][arm], target)
        quat = Rotation.from_matrix(local[:3, :3]).as_quat()[[3, 0, 1, 2]]
        steps = self._motion(
            "move_to", arm, xyz=local[:3, 3].tolist(), quaternion_wxyz=quat.tolist()
        )
        actual = self.tools[arm]
        return R.Move(
            arm,
            True,
            True,
            tuple(target[:3, 3]),
            angles,
            tuple(actual[:3, 3]),
            angles_of(actual[:3, :3]),
            err_mm=float(np.linalg.norm(actual[:3, 3] - target[:3, 3]) * 1000),
            err_deg=math.degrees(
                Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3]).magnitude()
            ),
            steps=steps,
            path="joint",
        )

    def _gripper(self, arm, opening):
        goal = float({"open": 1, "close": 0}.get(opening, opening))
        if not 0 <= goal <= 1:
            raise Refused("Expected opening between 0 and 1")
        steps = self._motion("set_gripper", arm, opening=goal)
        self.goals[arm] = goal
        current = float(self.q[arm][-1])
        return R.Grip(arm, current, current * 0.095, None, steps=steps, goal=goal)

    def _wait(self, n):
        if type(n) is not int or not 1 <= n <= 60:
            raise Refused("Use 1..60 ticks")
        time.sleep(n / self.session.options["control_hz"])
        self.session.count += 1
        self.refresh(self.session.client.observe())
        return R.Waited(n, step_s=1 / self.session.options["control_hz"])

    def dispatch(self, name, args, kwargs):
        if name not in PUBLIC or name == "home":
            raise CallFailed("RobotError", "Unsupported operation. Home belongs to the operator.")
        if name in ("goto", "gripper"):
            if not self.session.options["allow_motion"] or not self.cal:
                raise CallFailed("NotExecuted", "Motion is disabled.")
            if not args or args[0] not in ARMS:
                raise CallFailed("NotExecuted", "Choose left or right")
        if not self.cal and name == "look" and kwargs.get("marks") is not None:
            raise CallFailed("RobotError", "World marks require calibration")
        if not self.cal and name not in ("image", "look", "find", "task", "wait"):
            raise CallFailed("RobotError", "World coordinates require camera and arm calibration")
        try:
            return getattr(self, "_" + name)(*args, **kwargs)
        except (ValueError, KeyError, TypeError, Refused, R.NotFound) as exc:
            raise CallFailed("RobotError", str(exc)) from None


class YamSession(Session):
    bench = "yam"
    deadline_budgets = 1

    def __init__(self, options, client):
        super().__init__({"task_name": "yam"})
        self.options, self.client, self.count = options, client, 0
        self.scene = None
        self.trace = None

    def prompt_folder(self):
        # Episode reads a directory of Markdown files. Keep each run's input isolated.
        folder = self.rec.dir / "system"
        folder.mkdir(exist_ok=True)
        (folder / "yam.md").write_text(render_prompt(), encoding="utf-8")
        return str(folder.resolve())

    def open(self, settings, rec, attach):
        self.rec = rec
        self.scene = YamScene(settings.sam3_url, log=rec.event)
        self.host = YamHost(self, self.client.observe(), self.scene, attach)
        self.perception = True

    def close(self):
        if self.scene:
            self.scene.close()

    def card(self, settings):
        cal = self.options["calibration"]
        facts = (
            f"Table Z = {cal['table_z']} m. State: {self.host._state()}"
            if cal
            else "Uncalibrated. Only image, look, find, task, wait and finish are available."
        )
        return (
            f"Task: {self.instruction}\nMotion enabled: {self.options['allow_motion']}. {facts}",
            {},
        )

    def dispatch(self, name, args, kwargs):
        if self.over:
            raise Stop(self.over_text())
        if self.trace is not None:
            return self.trace.call(self.host, name, args, kwargs)
        return self.host.dispatch(name, args, kwargs)

    def start_pictures(self):
        return list(self.frames().items())

    def frames(self):
        return self.host.pictures_now()

    def tools(self):
        tools = copy.deepcopy(super().tools())
        finish = next(t["function"] for t in tools if t["function"]["name"] == "finish")
        finish["parameters"]["properties"]["status"]["enum"].append("done")
        finish["description"] = "End the real episode. Report what you see."
        return tools

    def nudge_text(self):
        return "Use python to inspect or act within permissions, or finish with a summary."

    def finished_text(self):
        return "Ending this rollout. The operator evaluates the result."

    def report(self, finish):
        return {"success": None, "agent_report": finish, "session_id": self.client.session_id}

    def timing_note(self):
        return "this is a physical robot."

    def over_text(self):
        return "Action limit reached."

    def conclude(self, timeout_s):
        return self.verdict

    step = property(lambda self: self.count)
    step_limit = property(lambda self: 64)
    instruction = property(lambda self: self.options["instruction"])
    over = property(lambda self: self.count >= self.step_limit)
    verdict = property(lambda self: {"step": self.count, "step_limit": self.step_limit})


class YamEpisode(Episode):
    """Observe replies and cells without changing Fast-RUA's tool loop or model inputs."""

    def _setup(self):
        super()._setup()
        self.gateway = TracedGateway(
            self.gateway, self.rec.dir.parent, self.session.options["epoch"]
        )

    def _cell(self, code):
        start = len(self.turn_pictures)
        trace = CellTrace(
            self.rec.dir.parent, self.session.options["epoch"], self.turns, self.cells + 1, code
        )
        self.session.trace = trace
        try:
            output = super()._cell(code)
            trace.data["output"] = output
            return output
        finally:
            self.session.trace = None
            for picture in self.turn_pictures[start:]:
                trace.image(picture.caption, picture.data)
            trace.publish()


def main():
    options = json.loads(Path("episode.json").read_text())
    client = DispatchClient(sys.argv[1], token=os.environ.pop("MANIMUX_DISPATCH_TOKEN"))
    if client.session_id != options["session_id"] or client.status()["epoch"] != options["epoch"]:
        raise RuntimeError("Dispatch identity mismatch")
    settings = Settings(
        api_base=options["gateway"],
        api_key_file="",
        model=options["model"],
        max_turns=24,
        max_tokens=1024,
        stream=False,
        reasoning_effort="",
        sam3_url=options["sam"],
        images_max=6,
        images_low=6,
        request_timeout_s=120,
        budget_s=600,
        cell_total_s=120,
    )
    episode = YamEpisode(YamSession(options, client), settings, Path.cwd())
    episode.run()
    result = json.loads((episode.rec.dir / "result.json").read_text())
    if result["errors"] or result["end"] != "finish" or not result["finish"]:
        raise RuntimeError(f"Incomplete Fast-RUA episode: {episode.rec.dir}")
    Path("finish.json").write_text(json.dumps(result["finish"]))


if __name__ == "__main__":
    main()
