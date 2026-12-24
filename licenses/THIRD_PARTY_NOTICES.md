# Third-party notices

## Ora

`third_party/Ora` pins [Amazon FAR's Ora](https://github.com/amazon-far/Ora/tree/c7198cb8c6ff0d595ae7601c99a8643bfa03511e)
under the [Apache License 2.0](https://github.com/amazon-far/Ora/blob/c7198cb8c6ff0d595ae7601c99a8643bfa03511e/LICENSE).
`manimux/policies/ora/sglang.patch` adapts the upstream launcher for ManiMux.

## Fast-RUA

`third_party/Fast-RUA` pins [Fast-RUA](https://github.com/roboterax/Fast-RUA/tree/5fcb7f31287f9276d87aa2b83fcdd54bbccd96e1)
by RobotEra Team. The YAM prompts adapt its RoboDojo RGB templates.
The [Apache License 2.0](../manimux/agents/fast_rua/templates/LICENSE) and
[notices](../manimux/agents/fast_rua/templates/NOTICE) accompany the templates.

## Hugging Face LeRobot

The optional integration uses [LeRobot v0.4.4](https://github.com/huggingface/lerobot/tree/8fff0fde7c79f23a93d845d1a50e985de01f8b8a), pinned in `third_party/LeRobot`. Its [upstream license](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/LICENSE) includes the Apache License 2.0 and notices for included components. Checkpoint weights are obtained separately.

## Flexiv Rizon4s model assets

`manimux/embodiments/arm/flexiv/model.urdf` and `meshes/` contain the generated
Rizon4s model and meshes from `flexivrobotics/flexiv_description`, `humble-v1`
revision `92ef7865d76585e6e08d291bdfe652d32f7740f4`. The model was generated with
no gripper or external force sensor; mesh references were made relative. The
upstream Apache-2.0 license is retained in that component's `LICENSE.txt`.
RDK libraries and the local Python binding are not distributed with ManiMux.

## RealMan RM65-6FB model asset

`manimux/embodiments/arm/realman/assets/rm65_6fb.urdf` derives from
[RealManRobot/rm_models](https://github.com/RealManRobot/rm_models/tree/cff49bb40f5ed0728505c03bff0e521a0dc21acd/RM65/urdf/RM65-6FB),
revision `cff49bb40f5ed0728505c03bff0e521a0dc21acd`, Copyright 2024
realman-robotics, Apache-2.0. Joint origins, axes, and limits are preserved.
Visual, collision, and inertial elements are omitted. The component's
`assets/` directory retains the upstream notice and Apache-2.0 license.
No RealMan SDK code, binaries, or meshes are distributed with ManiMux.

## ChunkTrust PI-family AHS numerical core

`manimux/runtime/chunktrust/_pi_ahs.py` is copied byte-for-byte from
`hf618/ChunkTrust`, revision `a9fd57412b3a19a0728cd726b0558dd89395fb84`,
`src/chunktrust/_pi_ahs.py` (SHA-256
`44ee901b6397c77405e073cc5909d18e869dd64f96aea7e2c17d94475481b8bd`).
ChunkTrust's source manifest identifies its source as
`Reflex/RoboTwin/eval_rebuttal/12_chunktrust_rtc_pi0_pi05_fft50_ready_20260918/runtime/selector.py`.
The numerical methods were extracted from its PI/OpenPI integrations; extraction
does not replace the applicable upstream license. ChunkTrust's MIT license is
retained in `licenses/chunktrust-MIT.txt` and OpenPI's Apache-2.0 license in
`licenses/chunktrust-openpi-Apache-2.0.txt`.

The ManiMux adapter supplies explicit typed parameter mapping, speculative state,
acceptance/reset, input validation and external execution history. It does not
modify the copied file, vendor a model implementation, or reproduce the historical
RoboDriver controller. The OpenPI upstream revision recorded by ChunkTrust is
`650c5b0283a49c42784fb5055a0507da2c6d347d`; ChunkTrust's source snapshot and
file hash identify its research modifications. Model weights and datasets retain
their own terms. Frozen-code provenance is available from
`manimux.runtime.chunktrust.provenance`.

## Dream Labs YAM training-reference geometry

`manimux/policy_adapter/assets/dream_yam.urdf` is derived from
`dream_ik/assets/yam.urdf` in the official `dreamlabs` 1.0.5 wheel
(https://pypi.org/project/dreamlabs/1.0.5/). Dream Labs' distribution is
Copyright 2026 Dream Labs, Apache License 2.0; its notice attributes the YAM
description to i2rt, MIT License, Copyright (c) I2RT Robotics.
See `licenses/dreamlabs-Apache-2.0.txt` and `licenses/i2rt-MIT.txt`.
The source hash is recorded in the derived file. Visual, collision and inertial
elements were removed; joint origins, axes and limits were preserved.
This reference encodes the hosted model's proprioceptive inputs only. It does
not replace the configured physical robot geometry or establish calibration.

## Franka FR3 v2.1 model assets

`manimux/embodiments/arm/franka/assets/` contains a reduced URDF, eight collision
meshes and eight detailed visual scenes derived from `frankarobotics/franka_description`, revision
`7aeeddc449edf8d62b594f9e36a81da53e7796f9`, under Apache-2.0. The upstream license
and copyright notice are retained as `assets/LICENSE` and `assets/NOTICE`.
Collision meshes are unchanged. Visual scenes are converted from Collada to binary
glTF with their node transforms, materials and triangle counts retained; source and
output hashes are recorded in `visual-sources.json`. The URDF preserves joint
transforms, limits and mesh origins, and omits inertials, ROS plugins and accessories.
These resources support nominal FK/IK and display, not collision checking or a
claim of calibrated physical geometry. Franky and pylibfranka are separate optional
dependencies; no native control SDK is vendored here.

## Robotiq 2F-85 visual assets

`manimux/embodiments/end_effector/robotiq/assets/2f_85/` contains model resources
from `robotiq/ros`, revision `c39cd970a3f950c8be206d0e4340c7b69e018d7a`.
The upstream BSD-3-Clause notices are retained as `LICENSE` (Copyright 2022,
PickNik Robotics) and `LICENSE.robotiq` (Copyright 2026, Robotiq).
Visual scenes are converted from Collada to binary glTF without mesh decimation;
collision meshes are unchanged. The standalone URDF preserves joint origins,
axes, limits and mimic relationships, and removes the external mounting joint,
inertials, simulator surface parameters and ROS control declarations. `sources.json`
records the upstream paths and content hashes. The linkage is a nominal display,
not a measurement of fingertip contact or a physical calibration.

## XPolicyLab

`third_party/XPolicyLab/` is a Git submodule tracking the `Cuzyoung/XPolicyLab` fork of
`third_party/XPolicyLab/XPolicyLab`. It remains a separately versioned project and retains
its own license and third-party notices inside the submodule.

## StarVLA

`third_party/StarVLA/` is a separately versioned Git submodule tracking the
`GuHaomingcs/starVLA` fork of `starVLA/starVLA`. The integration is based on upstream
revision `312fac890ab75b7651d2bc4f8f8c8dbb5e055184`; the parent gitlink identifies
its exact version. Source and sampler licenses remain in that submodule.

`manimux/policies/starvla/wire.py` implements StarVLA's native array encoding from
`deployment/model_server/tools/msgpack_numpy.py`. The upstream MIT notice is
retained in `licenses/starvla-MIT.txt`.

## i2rt YAM model assets

`manimux/embodiments/arm/yam/assets/i2rt/robot_models/` contains the YAM and linear_4310 model
geometry from `i2rt-robotics/i2rt` at commit
`5d47b358bafb30c65e397f2ece506550a0db4594`. These assets are used only for
robogui rendering and forward/inverse kinematics. The upstream project is under the MIT
License; see `licenses/i2rt-MIT.txt`.

The browser tutorial uses simplified, quantized meshes and joint transforms
from the same YAM model in `website/assets/tutorial/yam.bin`. The published
site includes the MIT notice in `website/assets/tutorial/NOTICES.txt`.

## Inter subset for the RoboGUI tutorial

`website/assets/tutorial/robo-inter.woff` is a Latin subset of the Inter font
used by RoboGUI (Copyright 2020 The Inter Project Authors,
https://github.com/rsms/inter). The SIL Open Font License 1.1 is included
in `website/assets/tutorial/NOTICES.txt`.

## RoboTwin ALOHA-AgileX follower-arm assets

`manimux/embodiments/arm/aloha_agilex/assets/robotwin/` contains two extracted
follower-arm URDFs and nine DAE meshes from `TianxingChen/RoboTwin2.0`, revision
`d513175169bcdcdb6ddf3de08f10cddc55ad91f1`. The dataset card declares MIT;
the RoboTwin project's notice is retained at
`manimux/embodiments/arm/aloha_agilex/assets/LICENSE.txt`.
Relative mesh references, fixed TCP links and removal of unavailable textures
are documented in the component README. These are offline visual/kinematic
resources, not hardware calibration or a complete mobile-robot simulation.

ARX and PiPER SDKs are separately installed local dependencies. No SDK source
or native library is vendored into the ManiMux package by this integration.

## ARX X5 (2023) kinematic model

`manimux/embodiments/arm/arx_x5/model.urdf` is derived from `ARXroboticsX/X5`
at revision `9a255e38156e3f5a263f341df209ab028d49dad9`, under BSD-3-Clause.
Its notice is retained at `manimux/embodiments/arm/arx_x5/LICENSE.txt`.

This model omits visual/collision meshes while preserving the upstream joint
geometry, inertia and source limits. It does not establish physical calibration
or collision-free motion.

## Standard PiPER model assets

`manimux/embodiments/arm/piper/model.urdf` and ten STL files in
`manimux/embodiments/arm/piper/assets/meshes/` are derived from
`agilexrobotics/piper_ros/src/piper_description` at revision
`ac41fcbcdda598f01b51cf6175ed9a24d0dacadc`, under MIT. Its notice is retained at
`manimux/embodiments/arm/piper/LICENSE.txt`.

Meshes are copied unchanged. The URDF uses relative mesh paths and omits
collision elements; upstream joint geometry, inertia, visual origins and
materials remain unchanged. These resources support offline rendering and
FK/IK, not physical calibration or collision-free motion. Preparation and
model scope are documented in `skills/manimux-station-setup/references/piper.md`.

## Tianji Marvin model assets

The Tianji Marvin CAD exports (arm and stand URDF/STL) are not distributed with this
repository; stations install them locally under `manimux/embodiments/arm/tianji/assets/`
and `manimux/embodiments/robot/tianji_taccap/assets/`. The DH parameters and joint limits
in `manimux/kinematics/tianji.py` are copied from the vendor SDK's
`CommonConfig/ccs_m6_40.MvKDCfg`.

## Tianji differential IK

The differential velocity QP in `manimux/kinematics/tianji_diff.py` and the
flange Jacobian in `tianji.py` are adapted from `SII-LiuLab/tianji-control`
revision `1e7dfdbc94c62f87501d6485b8c0e43ce6dbf513` (`algos/diff_ik.py`,
`algos/kinematics.py`, and the joint-limit objective in `algos/nullspace.py`).
Tracking-lag guard semantics follow CalibWrist revision
`f17a62a2ab77207de54fdca73dc8ff4d76f87cdb`. See `skills/manimux-development/references/tianji-diff-ik.md` for the
port boundaries and numerical validation. The source tianji-control checkout
does not include a project-level license file; no different license is asserted
for this derived code here.

## README Earth model and architecture animation

`assets/architecture/earth-clouds.glb` derives from NASA's
[Earth with Clouds 3D Model](https://science.nasa.gov/resource/earth-with-clouds-3d-model/),
credited to NASA Visualization Technology Applications and Development (VTAD).
The mesh and UVs are retained; the color texture is downsampled and the normal map
removed. The README animation and static diagram render this model with custom
lighting. NASA's [media usage guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/)
apply to this material; it is not relicensed under MIT. No NASA endorsement is
implied. Source hashes and reproduction instructions are in `assets/architecture/`.
