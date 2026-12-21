# RealMan RM65-6FB component

`RealManArm` and `RealManController` provide a single six-axis RM65-6FB
with a V3 controller through `ArmBase`, `ArmController`, and `RobotBase`.
The arm and assembly YAML declare one `arm` group with six absolute joint
positions in radians, in J1–J6 order. There is no gripper coordinate.

## Model

The packaged URDF uses `base_link` and `link_6` as its base and nominal
flange. The model is derived from
[RealManRobot/rm_models](https://github.com/RealManRobot/rm_models/tree/cff49bb40f5ed0728505c03bff0e521a0dc21acd/RM65/urdf/RM65-6FB),
revision `cff49bb40f5ed0728505c03bff0e521a0dc21acd`. It preserves joint origins,
axes, and limits for offline FK and bounded IK. The licensed asset contains
kinematics only. Tool calibration, collisions, and RoboGUI visuals are outside
this example.

## SDK and lifecycle

- Install the RealMan Python SDK that exposes `Robotic_Arm.rm_robot_interface`
  in the ManiMux environment. C API 1.1.4 was used for the hardware check.
  Model-only checks require no vendor SDK.
- Connect opens a TCP session and checks the arm identity. Read-only mode is
  the default. It polls measured joint positions in degrees, converts them to
  radians, and records host response time and a local sequence. The poll does
  not provide a device acquisition timestamp.
- The joint command API checks the model and controller limits, checks alarms
  and readiness, then converts the requested angles to degrees and submits one
  nonblocking `rm_movej` to an idle controller. Wait for measured arrival and
  idle before another target. Use one control owner for the station.
- Stop checks for an outstanding command submitted by this session and verifies
  idle before clearing it. Close stops owned motion before deleting its SDK
  handle. Cleanup failures propagate and can be retried. Read-only sessions
  never send stop or move commands. This driver does not enable actuators,
  change controller modes, clear alarms, or define Home.

This example validates point-to-point joint control. Continuous policy streaming,
Home, recovery, and RoboGUI integration are outside its scope. See the
[public guide](../../../../guideline.html#realman-rm65-example) for the
station template and read-only commands.
