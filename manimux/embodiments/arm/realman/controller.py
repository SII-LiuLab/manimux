"""Own the RealMan SDK session and convert its degree-valued joint API."""

from collections.abc import Callable, Mapping
from importlib import import_module
from threading import RLock
from typing import Any, TypeVar

import numpy as np
from numpy.typing import ArrayLike

from manimux.clock import Clock, SystemClock
from manimux.embodiments.arm.base import ArmController, ArmState
from manimux.kinematics.base import FloatArray

_T = TypeVar("_T")


def _check(operation: str, code: int) -> None:
    if code != 0:
        raise RuntimeError(f"RealMan {operation} failed (SDK code {code})")


def _read(query: Callable[[], tuple[int, _T]]) -> _T:
    code, value = query()
    _check(query.__name__, code)
    return value


class RealManController(ArmController):
    """One RM65 TCP session. Joint targets are submitted only when idle."""

    def __init__(
        self,
        *,
        host: str | None = None,
        joint_limits: ArrayLike,
        port: int = 8080,
        channel: str = "arm",
        speed: int = 1,
        clock: Clock | None = None,
        execute: bool = False,
    ) -> None:
        if host is not None and (not isinstance(host, str) or not host.strip()):
            raise ValueError("RealMan host must be a non-empty controller address")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("RealMan port must be an integer in [1, 65535]")
        if type(speed) is not int or not 1 <= speed <= 100:
            raise ValueError("RealMan speed must be an integer percentage in [1, 100]")
        self.channel = channel
        self.host = host
        self.port = port
        self.speed = speed
        self._bounds = np.array(joint_limits, dtype=float, copy=True)
        if (
            self._bounds.shape != (6, 2)
            or not np.isfinite(self._bounds).all()
            or np.any(self._bounds[:, 0] >= self._bounds[:, 1])
        ):
            raise ValueError("RealMan requires six finite, ordered joint limit pairs")
        self._clock = clock if clock is not None else SystemClock()
        self._execute = execute is True
        self._lock = RLock()
        self._arm: Any = None
        self._ready = False
        self._motion_pending = False
        self._sequence = 0

    def connect(self) -> None:
        with self._lock:
            if self._ready:
                return
            if self._arm is not None:
                raise RuntimeError("close the incomplete RealMan session before reconnecting")

            if self.host is None:
                raise ValueError("RealMan requires robot.components.arm.host in the station file")
            try:
                sdk = import_module("Robotic_Arm.rm_robot_interface")
            except ModuleNotFoundError as error:
                if error.name not in {"Robotic_Arm", "Robotic_Arm.rm_robot_interface"}:
                    raise
                raise RuntimeError("Install the RealMan Python SDK in this environment") from error

            arm = sdk.RoboticArm(sdk.rm_thread_mode_e.RM_TRIPLE_MODE_E)
            handle = arm.rm_create_robot_arm(self.host, self.port)
            if not handle or handle.id < 0:
                raise ConnectionError(f"RealMan SDK could not connect to {self.host}:{self.port}")
            self._arm = arm
            try:
                info = _read(arm.rm_get_robot_info)
                if (
                    info.get("arm_model") != "RM_65"
                    or info.get("arm_dof") != 6
                    or info.get("force_type") != "6FB"
                    or info.get("robot_controller_version") != 3
                ):
                    raise ValueError(
                        f"expected a six-axis RM65-6FB with a V3 controller, got {info}"
                    )
                if getattr(arm, "arm_dof", None) != 6:
                    raise RuntimeError("RealMan SDK failed to initialize its six-axis session")
            except Exception as error:
                try:
                    self.close()
                except Exception as cleanup_error:
                    raise ExceptionGroup(
                        "RealMan setup and disconnect failed", [error, cleanup_error]
                    ) from None
                raise
            self._ready = True

    def _connected_arm(self) -> Any:
        if not self._ready:
            raise RuntimeError("RealMan controller is disconnected")
        return self._arm

    def get_states(self) -> Mapping[str, ArmState]:
        with self._lock:
            arm = self._connected_arm()
            joint_deg = _read(arm.rm_get_current_arm_state)["joint"]
            received_ns = self._clock.now_ns()
            joints = np.asarray(joint_deg, dtype=float)
            if joints.shape != (6,):
                raise ValueError("RealMan feedback must contain six joints")
            state = ArmState(np.radians(joints), received_ns, self._sequence + 1)
            self._sequence = state.sequence
            return {self.channel: state}

    def command_bounds(self) -> Mapping[str, FloatArray]:
        return {self.channel: self._bounds.copy()}

    def validate_commands(self, targets: Mapping[str, FloatArray]) -> None:
        self._target(targets)

    def _target(self, targets: Mapping[str, FloatArray]) -> FloatArray:
        if set(targets) != {self.channel}:
            raise ValueError(f"RealMan command must select channel {self.channel!r}")
        joints = np.array(targets[self.channel], dtype=float, copy=True)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError("RealMan command must contain six finite joint angles in radians")
        low, high = self._bounds.T
        if np.any(joints < low) or np.any(joints > high):
            raise ValueError("RealMan target exceeds RM65 model joint limits")
        return joints

    @staticmethod
    def _idle(arm: Any) -> bool:
        trajectory = arm.rm_get_arm_current_trajectory()
        _check("rm_get_arm_current_trajectory", trajectory["return_code"])
        return int(trajectory["trajectory_type"]) == 0

    def send_commands(self, targets: Mapping[str, FloatArray]) -> None:
        with self._lock:
            arm = self._connected_arm()
            joints = self._target(targets)
            if not self._execute:
                return
            if not self._idle(arm):
                raise RuntimeError("RealMan controller is already executing a trajectory")
            self._motion_pending = False
            state = _read(arm.rm_get_current_arm_state)
            err = state["err"]
            if (err["err_len"], err["err"]) not in ((0, []), (1, ["0"])):
                raise RuntimeError(f"RealMan controller reports an alarm: {err}")
            if (
                _read(arm.rm_get_arm_run_mode) != 1
                or _read(arm.rm_get_arm_power_state) != 1
                or _read(arm.rm_get_joint_en_state) != [1] * 6
            ):
                raise RuntimeError("RealMan must be in real mode, powered, and enabled")
            target = np.degrees(joints)
            lower = np.asarray(_read(arm.rm_get_joint_min_pos))
            upper = np.asarray(_read(arm.rm_get_joint_max_pos))
            if (
                lower.shape != (6,)
                or upper.shape != (6,)
                or not np.isfinite([lower, upper]).all()
                or np.any(lower >= upper)
                or np.any(target < lower)
                or np.any(target > upper)
            ):
                raise ValueError("RealMan target or controller joint limits are invalid")
            # A failed transport reply can leave dispatch uncertain.
            self._motion_pending = True
            _check("rm_movej", arm.rm_movej(target.tolist(), self.speed, 0, 0, 0))

    def stop(self) -> None:
        with self._lock:
            if self._motion_pending:
                try:
                    idle = self._idle(self._arm)
                except RuntimeError:
                    idle = False
                if not idle:
                    _check("rm_set_arm_stop", self._arm.rm_set_arm_stop())
                    if not self._idle(self._arm):
                        raise RuntimeError(
                            "RealMan stop returned before the trajectory became idle"
                        )
                self._motion_pending = False

    def close(self) -> None:
        with self._lock:
            if self._arm is not None:
                self.stop()
                # A failed delete leaves a handle for cleanup, not for more commands.
                self._ready = False
                _check("rm_delete_robot_arm", self._arm.rm_delete_robot_arm())
                self._arm = None
