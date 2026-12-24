# Integrated YAM arm and gripper component

`YamArm` / `YamController` in `arm.py` call the installed i2rt directly, without another
`YAMRobot` wrapper or a copied SDK. `kinematics.py` provides the complete TCP interface,
existing MuJoCo FK / i2rt-Mink IK and visual coordinate mapping; model files live in `assets/`.

## Environment

Run from the repository root on Linux with Git, uv and a C++17 toolchain.
Skip the first command if the YAM environment already exists.

```bash
uv venv --python 3.12 envs/yam/.venv
CC=gcc CXX=g++ CMAKE_BUILD_PARALLEL_LEVEL=2 uv pip install --python envs/yam/.venv/bin/python \
  --build-constraints scripts/setup/yam-build-constraints.txt \
  -e '.[replay,realsense,xpolicylab,video]' \
  'i2rt @ https://github.com/i2rt-robotics/i2rt/archive/5d47b358bafb30c65e397f2ece506550a0db4594.zip'
uv pip check --python envs/yam/.venv/bin/python
```

The SDK pins Ruckig 0.15.3. It builds from source and uses the old `cmake.targets`
setting. Keep the [build constraint](../../../../scripts/setup/yam-build-constraints.txt)
when installing i2rt. It applies only to the build environment. Adjust `CC` and
`CXX` if your compiler names differ.

For an existing environment with working OpenCV, omit `video` and
[verify MP4 recording](../../../../skills/manimux-station-setup/references/environments.md#before-handoff).
The SDK baseline is i2rt 1.1.2 at the revision above. The SDK manages CAN, motor loops, gravity compensation and
gripper normalization. This version has a 50 N linear-gripper force limit and no `gripper_force_limit` constructor argument.
Hardware processes do not need learned models; model services use their own XPolicyLab environments.
These are independent venvs; do not overwrite them with root dependencies using `uv sync`.

## Interface

- Each arm state and target is `[joint1 … joint6, gripper]`: joints in radians; gripper 0 closed, 1 open.
- `end_effector: null` means no additional tool and retains the built-in gripper.
- Construction and `load_model()` do not open CAN; `connect()` creates the i2rt object.
- State copies SDK feedback directly; timestamps are host monotonic times after reading, not motor sampling times.
- `stop()` submits current feedback positions; `close()` waits for service and motor threads before releasing CAN.
  Device references are retained if threads fail to exit, preserving existing shutdown-failure handling.
- TCP is `grasp_site`; FK/IK use each arm's base frame with positions in meters.
- IK fixes `fixed_coordinates={"gripper": opening}` and returns all seven coordinates on success.
- Visualization expands the gripper into two finger joints in the eight-coordinate URDF; hardware commands do not use this expansion.

Component configuration is `manimux/configs/embodiment/arm/yam.yaml`. The robot's
`component_hardware` or local configuration binds CAN channels. For dual-arm assembly, see
[the robot guide](../../robot/yam/README.md).

Teleoperation and demonstration collection are maintained outside this repository.

Raw CAN bypass recording and lock-timing probes were removed. Normal SDK state reads, images, measured joints and
submitted actions remain in episode recordings; historical raw feedback remains available for offline analysis.
