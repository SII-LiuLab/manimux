"""Offline RM65-6FB geometry and the arm component."""

from pathlib import Path
from typing import Any

from manimux.embodiments.arm.base import ArmBase, ArmController, ArmModel
from manimux.kinematics.urdf_manipulator import URDFManipulatorKinematics

MODEL_PATH = Path(__file__).parent / "assets" / "rm65_6fb.urdf"


class RealManArm(ArmBase):
    num_joints = 6

    def __init__(
        self, controller: ArmController, *, channel: str, kinematics: URDFManipulatorKinematics
    ) -> None:
        self._controller = controller
        self._channel = channel
        self._kinematics = kinematics

    @property
    def controller(self) -> ArmController:
        return self._controller

    @property
    def channel(self) -> str:
        return self._channel

    @property
    def kinematics(self) -> URDFManipulatorKinematics:
        return self._kinematics

    @classmethod
    def load_model(cls, **options: Any) -> ArmModel:
        path = Path(options.pop("urdf_path", MODEL_PATH)).expanduser().resolve()
        if options:
            raise ValueError(f"unknown RealMan model options: {sorted(options)}")
        model = URDFManipulatorKinematics(
            path,
            base_frame="base_link",
            tcp_frame="link_6",
            joint_names=[f"joint_{i}" for i in range(1, 7)],
            gripper_coordinate=False,
        )
        return ArmModel(model, model.coordinates, path, "link_6", base_frame=model.base_frame)
