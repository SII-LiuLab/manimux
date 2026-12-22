"""YAM arm kinematics on the bundled i2rt model assets.

One implementation serves both consumers: the robogui renders end-effector trails
with :meth:`fk`, and pose-space policy adapters (XR-1 and friends) additionally
solve :meth:`ik`. Forward kinematics needs nothing but ``mujoco`` so it works in
the robogui's slim environment; the IK solver is imported lazily because ``mink``
only lives in the robot environment.

The joint -> ``qpos`` mapping matches i2rt's ``MujocoControlInterface`` and the
recorder that produced the datasets' ``ee_pos`` / ``ee_rotm``: the gripper is a
normalized [0, 1] fraction of the slide joint's stroke, and joint equality
constraints drive the mimic finger.
"""

from __future__ import annotations

import threading
import time
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np

from manimux.kinematics.base import (
    FloatArray,
    IKResult,
    KinematicCoordinate,
    ManipulatorKinematicsBase,
    rigid_transform,
)

EE_SITE = "grasp_site"
DEFAULT_ASSETS_ROOT = Path(__file__).resolve().parent / "assets"


def combined_model_xml(assets_root: Path, arm: str, gripper: str) -> str:
    """Splice the gripper body onto the arm's kinematic chain, meshes resolved."""
    models = assets_root / "i2rt/robot_models"
    arm_path = models / f"arm/{arm}/{arm}.xml"
    gripper_path = models / f"gripper/{gripper}/{gripper}.xml"
    for path in (arm_path, gripper_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"YAM model asset not found: {path}. "
                "Pass assets_root with the i2rt model checkout path."
            )

    arm_root = ET.parse(arm_path).getroot()
    gripper_root = ET.parse(gripper_path).getroot()
    arm_asset = arm_root.find("asset")
    if arm_asset is None:
        raise RuntimeError(f"asset section is missing from {arm_path}")
    for mesh in arm_asset.findall("mesh"):
        filename = Path(mesh.get("file", "")).name
        mesh.set("file", str((arm_path.parent / "assets" / filename).resolve()))
    gripper_asset = gripper_root.find("asset")
    if gripper_asset is not None:
        for mesh in gripper_asset.findall("mesh"):
            copy = deepcopy(mesh)
            filename = Path(mesh.get("file", "")).name
            copy.set("file", str((gripper_path.parent / "assets" / filename).resolve()))
            arm_asset.append(copy)
    compiler = arm_root.find("compiler")
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)
    body = arm_root.find("worldbody/body")
    if body is None:
        raise RuntimeError(f"root body is missing from {arm_path}")
    while body.find("body") is not None:
        child = body.find("body")
        assert child is not None
        body = child
    gripper_body = gripper_root.find("worldbody/body[@name='gripper']")
    if gripper_body is None:
        raise RuntimeError(f"gripper body is missing from {gripper_path}")
    body.append(deepcopy(gripper_body))
    for tag in ("equality", "contact"):
        element = gripper_root.find(tag)
        if element is not None:
            arm_root.append(deepcopy(element))
    return ET.tostring(arm_root, encoding="unicode")


class YamKinematics:
    """FK (always) and IK (when ``mink`` is installed) for one YAM arm."""

    def __init__(
        self,
        arm_type: str = "yam",
        gripper_type: str = "linear_4310",
        num_arm_joints: int = 6,
        *,
        assets_root: Path | str | None = None,
        ee_site: str = EE_SITE,
        pos_threshold: float | None = 1e-4,
        ori_threshold: float = 1e-4,
        max_iters: int = 200,
        recovery_ori_threshold: float | None = None,
        recovery_max_joint_delta: float = 0.35,
    ) -> None:
        self._num_arm_joints = int(num_arm_joints)
        # None disables final position acceptance only. Keep optimizing position
        # at the normal tolerance rather than stopping on orientation alone.
        self._check_position_error = pos_threshold is not None
        self._pos_threshold = 1e-4 if pos_threshold is None else float(pos_threshold)
        self._ori_threshold = float(ori_threshold)
        if not all(np.isfinite(value) and value > 0 for value in (
            self._pos_threshold, self._ori_threshold,
        )):
            raise ValueError("IK tolerances must be finite and positive; pos_threshold may be None")
        self._max_iters = int(max_iters)
        if recovery_ori_threshold is not None and not 0 < recovery_ori_threshold <= np.pi / 18:
            raise ValueError("recovery_ori_threshold must be in (0, 10 degrees]")
        if recovery_max_joint_delta <= 0:
            raise ValueError("recovery_max_joint_delta must be positive")
        self._recovery_ori_threshold = recovery_ori_threshold
        self._recovery_max_joint_delta = float(recovery_max_joint_delta)
        self._assets_root = Path(assets_root) if assets_root else DEFAULT_ASSETS_ROOT
        self._arm_type = arm_type
        self._gripper_type = gripper_type

        self._xml = combined_model_xml(self._assets_root, arm_type, gripper_type)
        self.model = mujoco.MjModel.from_xml_string(self._xml)
        self.data = mujoco.MjData(self.model)
        if not isinstance(ee_site, str) or not ee_site.strip():
            raise ValueError("ee_site must name a site in the configured YAM model")
        self.ee_site = ee_site
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, ee_site)
        if self.site_id < 0:
            raise ValueError(f"YAM ee_site {ee_site!r} is missing from the {arm_type} model")

        # mujoco's MjData and mink's Configuration are both single-writer.
        self._lock = threading.Lock()
        self._solver: object | None = None
        self._limits: list | None = None
        self._bounded_configuration: object | None = None
        self._arm_limits = self._model_joint_limits()

    @property
    def num_arm_joints(self) -> int:
        return self._num_arm_joints

    @property
    def state_dim(self) -> int:
        return self._num_arm_joints + 1

    def robot_state_to_qpos(self, joints: FloatArray, gripper: float) -> FloatArray:
        """Map [arm joints, normalized gripper] onto the MuJoCo qpos vector."""
        joints = np.asarray(joints, dtype=np.float64).reshape(-1)
        grip = float(np.asarray(gripper, dtype=np.float64).reshape(-1)[0])
        if joints.shape != (self._num_arm_joints,):
            raise ValueError(
                f"expected {self._num_arm_joints} arm joints, got shape {joints.shape}"
            )
        if not np.isfinite(joints).all() or not np.isfinite(grip):
            raise ValueError("joint/gripper values must be finite")

        width = self.state_dim
        qpos = np.zeros(self.model.nq, dtype=np.float64)
        qpos[: self._num_arm_joints] = joints
        # The gripper is a normalized fraction of the slide joint's stroke.
        qpos[self._num_arm_joints] = np.clip(grip, 0.0, 1.0)

        for joint_id in range(self.model.njnt):
            address = int(self.model.jnt_qposadr[joint_id])
            if address < width and self.model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_SLIDE:
                lower, upper = self.model.jnt_range[joint_id]
                qpos[address] = lower + qpos[address] * (upper - lower)
        for equality_id in range(self.model.neq):
            if self.model.eq_type[equality_id] != mujoco.mjtEq.mjEQ_JOINT:
                continue
            joint_1 = int(self.model.eq_obj1id[equality_id])
            joint_2 = int(self.model.eq_obj2id[equality_id])
            address_1 = int(self.model.jnt_qposadr[joint_1])
            address_2 = int(self.model.jnt_qposadr[joint_2])
            coefficients = self.model.eq_data[equality_id, :5][::-1]
            qpos[address_2] = np.polyval(coefficients, qpos[address_1])
        return qpos

    def fk(self, joints: FloatArray, gripper: float) -> FloatArray:
        """Joint positions -> configured control-site transform in the arm base frame."""
        qpos = self.robot_state_to_qpos(joints, gripper)
        with self._lock:
            self.data.qpos[:] = qpos
            mujoco.mj_forward(self.model, self.data)
            transform = np.eye(4, dtype=np.float64)
            transform[:3, :3] = self.data.site_xmat[self.site_id].reshape(3, 3)
            transform[:3, 3] = self.data.site_xpos[self.site_id]
        return transform

    def flange_from_tcp(self, gripper: float) -> FloatArray:
        """Configured control site relative to the bundled arm's link6 flange.

        Resolve intrinsic tool geometry from the loaded model, including a custom
        control site. This is not a provider/training frame calibration.
        """
        if not np.isfinite(gripper) or not 0 <= gripper <= 1:
            raise ValueError("YAM gripper must be a normalized opening in [0,1]")
        flange = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link6")
        if flange < 0:
            raise ValueError("YAM model has no link6 flange")
        body = int(self.model.site_bodyid[self.site_id])
        while body != flange and body != 0:
            body = int(self.model.body_parentid[body])
        if body != flange:
            raise ValueError("YAM control site must belong to the flange/tool subtree")
        qpos = self.robot_state_to_qpos(np.zeros(self._num_arm_joints), gripper)
        with self._lock:
            self.data.qpos[:] = qpos
            mujoco.mj_forward(self.model, self.data)
            base_flange, base_tcp = np.eye(4), np.eye(4)
            base_flange[:3, :3] = self.data.xmat[flange].reshape(3, 3)
            base_flange[:3, 3] = self.data.xpos[flange]
            base_tcp[:3, :3] = self.data.site_xmat[self.site_id].reshape(3, 3)
            base_tcp[:3, 3] = self.data.site_xpos[self.site_id]
        return np.linalg.inv(base_flange) @ base_tcp

    def min_singular_value(self, joints: FloatArray, gripper: float) -> float:
        """Smallest singular value of the 6D site Jacobian over the arm joints (m, rad mixed)."""
        qpos = self.robot_state_to_qpos(joints, gripper)
        jacobian = np.zeros((6, self.model.nv))
        with self._lock:
            self.data.qpos[:] = qpos
            mujoco.mj_forward(self.model, self.data)
            mujoco.mj_jacSite(self.model, self.data, jacobian[:3], jacobian[3:], self.site_id)
        return float(np.linalg.svd(jacobian[:, :self._num_arm_joints], compute_uv=False)[-1])

    def pose(self, configuration: FloatArray) -> FloatArray:
        """FK from one packed ``[joints..., gripper]`` vector (robogui entry point)."""
        values = np.asarray(configuration, dtype=np.float64).reshape(-1)
        if values.size != self.state_dim:
            raise ValueError(f"expected {self.state_dim} YAM values, got {values.size}")
        return self.fk(values[: self._num_arm_joints], float(values[-1]))

    def joint_position_limits(self) -> tuple[FloatArray, FloatArray]:
        """Return lower/upper limits for the canonical arm-joint vector."""
        return self._arm_limits[0].copy(), self._arm_limits[1].copy()

    def _model_joint_limits(self) -> tuple[FloatArray, FloatArray]:
        lower = np.full(self._num_arm_joints, -np.inf, dtype=np.float64)
        upper = np.full(self._num_arm_joints, np.inf, dtype=np.float64)
        for qpos_index in range(self._num_arm_joints):
            matches = np.flatnonzero(self.model.jnt_qposadr == qpos_index)
            if matches.size != 1:
                raise RuntimeError(
                    f"YAM qpos {qpos_index} does not map to exactly one joint"
                )
            joint_id = int(matches[0])
            if bool(self.model.jnt_limited[joint_id]):
                lower[qpos_index], upper[qpos_index] = self.model.jnt_range[joint_id]
        return lower, upper

    def clip_arm_joints(self, joints: FloatArray) -> FloatArray:
        """Project arm joints onto the model's finite position limits."""
        values = np.asarray(joints, dtype=np.float64).reshape(-1)
        if values.shape != (self._num_arm_joints,) or not np.isfinite(values).all():
            raise ValueError(
                f"expected {self._num_arm_joints} finite arm joints, got {values.shape}"
            )
        lower, upper = self.joint_position_limits()
        return np.clip(values, lower, upper)

    def joint_limit_margins(self, joints: FloatArray) -> FloatArray:
        """Signed distance from each arm joint to its nearest position limit."""
        values = np.asarray(joints, dtype=np.float64).reshape(-1)
        if values.shape != (self._num_arm_joints,) or not np.isfinite(values).all():
            raise ValueError(
                f"expected {self._num_arm_joints} finite arm joints, got {values.shape}"
            )
        lower, upper = self.joint_position_limits()
        return np.minimum(values - lower, upper - values)

    def pose_error(
        self,
        target_pose: FloatArray,
        joints: FloatArray,
        gripper: float,
    ) -> tuple[float, float]:
        """Return translational and rotational FK residuals for IK diagnostics."""
        target = np.asarray(target_pose, dtype=np.float64)
        if target.shape != (4, 4) or not np.isfinite(target).all():
            raise ValueError(f"target_pose must be a finite 4x4 transform, got {target.shape}")
        actual = self.fk(joints, gripper)
        position_error_m = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
        relative_rotation = actual[:3, :3].T @ target[:3, :3]
        cosine = float(np.clip((np.trace(relative_rotation) - 1.0) / 2.0, -1.0, 1.0))
        orientation_error_rad = float(np.arccos(cosine))
        return position_error_m, orientation_error_rad

    def _joint_limits(self) -> list:
        import mink

        if self._limits is None:
            self._limits = [mink.ConfigurationLimit(self.model)]
        return self._limits

    def _get_solver(self) -> object:
        if self._solver is None:
            import tempfile

            from i2rt.robots.kinematics import Kinematics

            # i2rt's solver loads from a path; hand it the same spliced model.
            with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as handle:
                handle.write(self._xml)
                xml_path = handle.name
            try:
                self._solver = Kinematics(xml_path, self.ee_site)
            finally:
                Path(xml_path).unlink(missing_ok=True)
        return self._solver

    def ik(
        self,
        target_pose: FloatArray,
        init_joints: FloatArray,
        gripper: float,
    ) -> tuple[bool, FloatArray]:
        """4x4 configured control-site target -> (converged, joint positions).

        ``init_joints`` seeds the differential solver, so passing the measured
        joints keeps the solution on the branch the arm is already on.
        """
        target = np.asarray(target_pose, dtype=np.float64)
        if target.shape != (4, 4) or not np.isfinite(target).all():
            raise ValueError(f"target_pose must be a finite 4x4 transform, got {target.shape}")
        init_qpos = self.robot_state_to_qpos(init_joints, gripper)
        with self._lock:
            solver = self._get_solver()
            converged, qpos = solver.ik(  # type: ignore[attr-defined]
                target,
                site_name=self.ee_site,
                init_q=init_qpos,
                # Without limits the differential solver happily integrates past
                # the joint stops while chasing an unreachable target.
                limits=self._joint_limits(),
                pos_threshold=self._pos_threshold,
                ori_threshold=self._ori_threshold,
                max_iters=self._max_iters,
            )
        joints = np.asarray(qpos, dtype=np.float64)[: self._num_arm_joints].copy()
        # mink's ConfigurationLimit still leaks ~1 mrad past a stop; clip so the
        # commanded joints stay inside the same range SafetyGuard enforces.
        joints = self.clip_arm_joints(joints)
        if not self._check_position_error:
            pos, rot = self.pose_error(target, joints, gripper)
            converged = self._accept_residual(pos, rot, self._ori_threshold)
        return bool(converged), joints

    def _accept_residual(self, pos: float, rot: float, ori_threshold: float) -> bool:
        return bool(
            np.isfinite(pos) and np.isfinite(rot)
            and (not self._check_position_error or pos <= self._pos_threshold)
            and rot <= ori_threshold
        )

    def ik_bounded(
        self, target_pose: FloatArray, init_joints: FloatArray, gripper: float,
        *, deadline_ns: int,
    ) -> tuple[bool, FloatArray, dict[str, object]]:
        accepted, joints, info = self._ik_bounded_task(
            target_pose, init_joints, gripper, deadline_ns=deadline_ns,
            orientation_cost=1.0, orientation_threshold=self._ori_threshold,
        )
        if accepted or self._recovery_ori_threshold is None or time.monotonic_ns() >= deadline_ns:
            return accepted, joints, info
        strict_info = dict(info)
        # Keep the position tolerance and physical joint bounds. Only soften
        # orientation, and reject branch changes relative to this waypoint's seed.
        for cost in (0.1, 0.02):
            if time.monotonic_ns() >= deadline_ns:
                break
            ok, candidate, recovery = self._ik_bounded_task(
                target_pose, joints, gripper, deadline_ns=deadline_ns,
                orientation_cost=cost, orientation_threshold=self._recovery_ori_threshold,
            )
            delta = float(np.max(np.abs(candidate - np.asarray(init_joints))))
            info = {**recovery, "strict_result": strict_info, "recovery_used": True,
                    "recovery_max_joint_delta_rad": delta}
            if ok and delta <= self._recovery_max_joint_delta:
                info["reason"] = "recovered_orientation"
                return True, candidate, info
            if ok:
                info["reason"] = "recovery_joint_delta_exceeded"
        # An unconstrained recovery can leave the seed's allowed neighborhood
        # even when a valid nearby solution exists. Search inside that region
        # before rejecting the waypoint, keeping successful existing solves intact.
        seed = self.clip_arm_joints(init_joints)
        lower, upper = self.joint_position_limits()
        bounds = (np.maximum(lower, seed - self._recovery_max_joint_delta),
                  np.minimum(upper, seed + self._recovery_max_joint_delta))
        for cost in (0.1, 0.02):
            if time.monotonic_ns() >= deadline_ns:
                break
            ok, candidate, recovery = self._ik_bounded_task(
                target_pose, seed, gripper, deadline_ns=deadline_ns,
                orientation_cost=cost, orientation_threshold=self._recovery_ori_threshold,
                joint_bounds=bounds,
            )
            delta = float(np.max(np.abs(candidate - np.asarray(init_joints))))
            info = {**recovery, "strict_result": strict_info, "recovery_used": True,
                    "recovery_method": "seed_box",
                    "recovery_max_joint_delta_rad": delta}
            if ok and delta <= self._recovery_max_joint_delta:
                info["reason"] = "recovered_orientation"
                return True, candidate, info
        return False, joints, info

    def ik_nearby(
        self, target_pose: FloatArray, init_joints: FloatArray, gripper: float,
        *, max_joint_step: float, joint_motion_cost: float | None = None,
    ) -> tuple[bool, FloatArray, dict[str, object]]:
        """Solve inside a box of max_joint_step around the seed; never changes branch.

        Unlike ik(), the closest pose inside the box is returned even when it
        misses the tolerance; info carries its residual for the caller to judge.
        joint_motion_cost regularizes the arm joints toward the seed.
        """
        seed = self.clip_arm_joints(init_joints)
        lower, upper = self.joint_position_limits()
        bounds = (np.maximum(lower, seed - max_joint_step), np.minimum(upper, seed + max_joint_step))
        return self._ik_bounded_task(
            target_pose, seed, gripper, deadline_ns=None,
            orientation_cost=1.0, orientation_threshold=self._ori_threshold,
            joint_bounds=bounds, joint_motion_cost=joint_motion_cost,
        )

    def _ik_bounded_task(
        self, target_pose: FloatArray, init_joints: FloatArray, gripper: float,
        *, deadline_ns: int | None, orientation_cost: float, orientation_threshold: float,
        joint_bounds: tuple[FloatArray, FloatArray] | None = None,
        joint_motion_cost: float | None = None,
    ) -> tuple[bool, FloatArray, dict[str, object]]:
        """Same Mink objective/limits, with a cooperative deadline and stall exit.

        A single native QP cannot be preempted here; the decoder process client
        separately bounds how long publication waits for that process.
        """
        import mink

        target = np.asarray(target_pose, dtype=np.float64)
        if target.shape != (4, 4) or not np.isfinite(target).all():
            raise ValueError("target_pose must be a finite 4x4 transform")
        qpos = self.robot_state_to_qpos(self.clip_arm_joints(init_joints), gripper)
        reason, iterations = "max_iters", 0
        with self._lock:
            if self._bounded_configuration is None:
                self._bounded_configuration = mink.Configuration(self.model)
            configuration = self._bounded_configuration
            configuration.update(qpos)
            task = mink.FrameTask(
                frame_name=self.ee_site, frame_type="site", position_cost=1.0,
                orientation_cost=orientation_cost, lm_damping=1.0,
            )
            task.set_target(mink.SE3.from_matrix(target))
            tasks = [task]
            if joint_motion_cost:
                cost = np.zeros(self.model.nv)
                cost[:self._num_arm_joints] = joint_motion_cost
                posture = mink.PostureTask(self.model, cost=cost)
                posture.set_target(qpos)
                tasks.append(posture)
            limits = self._joint_limits()
            if joint_bounds is not None:
                local_limit = mink.ConfigurationLimit(self.model)
                local_limit.lower[:self._num_arm_joints] = joint_bounds[0]
                local_limit.upper[:self._num_arm_joints] = joint_bounds[1]
                limits = [local_limit]
            best, stale = float("inf"), 0
            for iteration in range(self._max_iters + 1):
                error = task.compute_error(configuration)
                pos, rot = float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:]))
                # Like the original i2rt solver, take at least one update. Using
                # the convergence tolerance as a seed deadband quantizes small
                # moving targets into repeated holds followed by larger jumps.
                if iteration > 0 and pos <= self._pos_threshold and rot <= orientation_threshold:
                    reason = "converged"
                    break
                if deadline_ns is not None and time.monotonic_ns() >= deadline_ns:
                    reason = "budget_exceeded"
                    break
                if iteration == self._max_iters:
                    break
                score = max(pos / self._pos_threshold, rot / orientation_threshold)
                if score < best * (1.0 - 1e-4):
                    best, stale = score, 0
                else:
                    stale += 1
                if stale >= 12:
                    reason = "stagnation"
                    break
                velocity = mink.solve_ik(configuration, tasks, .01, "quadprog",
                                         damping=1e-4, limits=limits)
                configuration.integrate_inplace(velocity, .01)
                iterations += 1
            joints = self.clip_arm_joints(configuration.q[:self._num_arm_joints])
            if joint_bounds is not None:
                joints = np.clip(joints, *joint_bounds)
        # Validate the actual clipped command, not the solver's unclipped state.
        pos, rot = self.pose_error(target, joints, gripper)
        converged = self._accept_residual(pos, rot, orientation_threshold)
        if converged:
            reason = "converged" if pos <= self._pos_threshold else "position_check_disabled"
        elif reason == "converged":
            reason = "clipped_residual"
        return converged, joints, {
            "reason": reason, "iterations": iterations,
            "position_error_m": pos, "rotation_error_rad": rot,
            "position_error_check_enabled": self._check_position_error,
            "joint_limit_margin_rad": float(np.min(self.joint_limit_margins(joints))),
        }


def visual_configuration(configuration):
    """Gripper control uses 0=closed and 1=open; the two URDF finger joints use meters.

    Retain the original YAM RoboGUI travel mapping of -0.04695 m, for display only.
    i2rt targets always retain a single normalized gripper value.
    """
    q = np.asarray(configuration, dtype=np.float64)
    finger = np.clip(q[6], 0.0, 1.0) * -0.04695
    return np.r_[q[:6], finger, finger]


class YamManipulatorKinematics(ManipulatorKinematicsBase):
    """Six joints in radians plus one normalized gripper; the integrated model includes the TCP.

    Kinematics reuses the existing MuJoCo/i2rt solver. IK holds gripper fixed while
    solving the six arm joints; fixed_coordinates uses {"gripper": opening}.
    Pass parameters directly under this contract; Python reports unknown or missing arguments.
    """

    coordinates = tuple(KinematicCoordinate(f"joint{i}", "rad") for i in range(1, 7)) + (
        KinematicCoordinate("gripper", "normalized"),
    )
    base_frame = "arm_base"
    tcp_frame = "grasp_site"

    def __init__(self, **options):
        self.solver = YamKinematics(**options)
        self.tcp_frame = self.solver.ee_site

    def fk(self, configuration):
        return self.solver.pose(configuration)

    def flange_target(self, target_tcp, tool_state):
        """Convert a base-frame TCP target to the model's link6 flange target."""
        tool_state = np.asarray(tool_state, dtype=float)
        if tool_state.shape != (1,):
            raise ValueError("YAM flange_target requires one normalized gripper coordinate")
        return rigid_transform(target_tcp, "target_tcp") @ np.linalg.inv(
            self.solver.flange_from_tcp(float(tool_state[0]))
        )

    def ik(self, target_tcp, seed_configuration, *, fixed_coordinates):
        return self._ik(target_tcp, seed_configuration, **fixed_coordinates)

    def ik_deadline(self, target_tcp, seed_configuration, *, fixed_coordinates, deadline_ns):
        """Use the configured YAM solver with a shared execution-tick deadline."""
        if set(fixed_coordinates) != {"gripper"}:
            raise ValueError("YAM IK requires the gripper coordinate")
        gripper = fixed_coordinates["gripper"]
        ok, joints, info = self.solver.ik_bounded(
            target_tcp, np.asarray(seed_configuration)[:6], gripper,
            deadline_ns=deadline_ns,
        )
        if ok:
            return IKResult(True, joints=np.r_[joints, gripper])
        return IKResult(False, reason=info.get("reason", "no_solution"))

    def ik_nearby(
        self, target_tcp, seed_configuration, *, fixed_coordinates, max_joint_step,
        joint_motion_cost=None,
    ):
        """(converged, configuration, info); the configuration is the closest pose even on a miss."""
        if set(fixed_coordinates) != {"gripper"}:
            raise ValueError("YAM IK requires the gripper coordinate")
        gripper = fixed_coordinates["gripper"]
        ok, joints, info = self.solver.ik_nearby(
            target_tcp, np.asarray(seed_configuration)[:6], gripper, max_joint_step=max_joint_step,
            joint_motion_cost=joint_motion_cost,
        )
        return ok, np.r_[joints, gripper], info

    def min_singular_value(self, configuration):
        q = np.asarray(configuration, dtype=np.float64)
        return self.solver.min_singular_value(q[:6], float(q[6]))

    def _ik(self, target, seed, *, gripper):
        # Pass the target gripper value before solving so FK and IK use the same complete configuration.
        ok, joints = self.solver.ik(target, np.asarray(seed)[:6], gripper)
        if ok:
            return IKResult(True, joints=np.r_[joints, gripper])
        return IKResult(False, reason="no_solution")
