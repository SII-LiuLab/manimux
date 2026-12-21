"""Assemble a single RM65-6FB through ManiMux's shared robot lifecycle."""

from collections.abc import Mapping
from typing import Any

from manimux.clock import Clock
from manimux.embodiments.arm.realman import RealManArm, RealManController
from manimux.embodiments.robot.base import RobotBase, RobotModel
from manimux.kinematics.urdf_manipulator import URDFManipulatorKinematics
from manimux.plugins import load_plugin


class RealManRobot(RobotBase):
    def __init__(
        self,
        model: RobotModel,
        *,
        clock: Clock,
        component_hardware: Mapping[str, Mapping[str, Any]] | None = None,
        execute: bool = False,
    ) -> None:
        if len(model.groups) != 1 or len(model.components) != 1 or model.home_joints:
            raise ValueError("RealMan requires one bare RM65 arm and no configured Home")
        name, group = next(iter(model.groups.items()))
        component = model.components[group.arm_name]
        arm_type = component["class"]
        kinematics = group.arm.kinematics
        if not issubclass(arm_type, RealManArm) or not isinstance(
            kinematics, URDFManipulatorKinematics
        ):
            raise ValueError("RealMan assembly requires a RealMan arm model")

        bindings = component_hardware or {}
        if set(bindings) - {group.arm_name}:
            raise ValueError("RealMan station bindings must select the configured arm component")
        controller_type: type[RealManController] = load_plugin(
            component["controller"], group="manimux.controllers", builtins={}
        )
        options = {**component["hardware"], **bindings.get(group.arm_name, {})}
        controller = controller_type(
            **options, joint_limits=kinematics.joint_bounds, clock=clock, execute=execute
        )
        super().__init__(
            arm_components={
                name: arm_type(controller, channel=controller.channel, kinematics=kinematics)
            },
            models={name: group.kinematics},
            model=model,
            clock=clock,
            execute=execute,
        )


def build_robot(config: Mapping[str, Any], clock: Clock) -> RealManRobot:
    model = RobotModel.from_config(config["config"])
    if config["group_dims"] != {
        name: group.kinematics.num_coordinates for name, group in model.groups.items()
    }:
        raise ValueError("group_dims must match the RealMan assembly")
    return RealManRobot(model, clock=clock, **config.get("options", {}))
