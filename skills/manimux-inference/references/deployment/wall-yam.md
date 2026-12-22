# WALL API on YAM

This is a hosted API integration, not a local Wall-X checkpoint deployment.
The official [WALL-OSS-1.0 release](https://x2robot.com/blogs/wall-oss-1-en/)
and [public API contract](https://x2robot.com/docs/quantax1pro/v1/model-development/wallx-api/api-usage-instruction)
were inspected on 2026-12-07; the authenticated endpoint was exercised on
2026-12-08. The documented handshake has `model: wall-x`, but the live service
returns `env: x2robot` and capability metadata without a model field. The client
accepts that form only with the public YAM mapping, 32-row horizon, 31 valid rows
and 0.0337-second interval. Backend metadata records whether identity came from
the provider model field or the configured endpoint and YAM capability contract.
Neither form attests an immutable WALL-OSS checkpoint revision. Preserve the full
provider metadata and per-response sampling/service identity.

The client is `manimux/policies/wall/`; the recipe is
`manimux/configs/policy/wall-oss/yam/api.yaml`, selected by
`manimux/configs/experiments/example-yam-wall/serial.yaml`.
Install transport into the runtime environment with `pip install -e '.[wall]'`.
YAM chunk IK also needs the existing YAM environment's i2rt/Mink dependencies.
There is no model server, model environment, checkpoint download or GPU requirement.

## Contract

`wall_api` uses authenticated binary MessagePack over
`wss://maas-api.x2robot.com/v1/vla/wallx`. It consumes the first handshake frame
before inference. Credentials come only from `WALLX_API_KEY`; the empty template
is `manimux/configs/credentials/wall.env.example`. Keep a populated copy under
`.local/credentials/wall.env` and source it in the runtime terminal.

The YAM mapping is:

| Field | ManiMux source / meaning |
| --- | --- |
| `front` | `d405_front`, RGB encoded as JPEG at original dimensions |
| `left_wrist`, `right_wrist` | `d405_left`, `d405_right` |
| `left_ee`, `right_ee` | `left_arm`, `right_arm`; six joint radians and normalized gripper |
| `position`, `rotation_rpy` | Absolute bare flange in the provider training frame; metres, extrinsic xyz radians |
| `gripper` | Normalized aperture, 0 closed / 1 open; out-of-range output rejected |
| Runtime action | Grouped `format: pose`, xyz + quaternion wxyz + aperture |
| Timing | 32 returned rows (indices 0..31), 0.0337 seconds between rows |

Live YAM responses contain 32 rows even though they declare `valid_rows=31` and
`output_source=master`. The handshake's `rtc.row_zero` describes the observation
anchor, and `rtc.valid_last_index` is 31. Keep all 32 source rows, including row
zero, on their original grid (31 intervals, 1.0447 seconds); do not interpret
`valid_rows` as the wire-array length or silently drop an endpoint. Both the policy
horizon and the Serial example select 32 rows. The codec checks all source rows,
including the last one, and records returned length and retained source indices.
Source rows are neither padded nor resampled. This does not qualify RTC semantics.

Only default sampling is exposed, supporting Serial and ordinary single-inflight
Async scheduling. The provider documents RTC/history, but its trained-prefix RTC
wire semantics are not ManiMux's soft-mask RTC. RTC, train-time RTC, PAINT, BID,
AAC and AutoHorizon requests are refused by this integration. Optional
`options.use_history` uses the provider's socket-scoped observation history;
it defaults to false. Reset and instruction changes open a fresh socket. A failed
exchange closes the connection; no retry can mistake a late response for new work.

## Geometry qualification still required

The shared `PoseAdapter` uses `absolute_model_flange_xyz_wxyz` with explicit
per-group `model_frames`. All transforms are `[x,y,z,qw,qx,qy,qz]`:

```
T_model_tool = T_model_base @ T_base_tcp @ inverse(T_flange_tcp) @ T_flange_model_tool
T_base_tcp = inverse(T_model_base) @ T_model_tool @ inverse(T_flange_model_tool) @ T_flange_tcp
```

`model_from_base` supplies `T_model_base`; `flange_from_model_tool` supplies
`T_flange_model_tool` and must be rotation-only for the same bare flange centre.
Intrinsic `T_flange_tcp` comes from the configured robot geometry, not another
policy calibration. For the bundled YAM `grasp_site`, link6-to-TCP is
translation `[0,0,-0.1347]` with rotation `diag(1,-1,-1)`. The adapter uses the
actual selected model, including a different control site or tool state.

The provider's YAM zero flange position is `[0.110598,0,0.164001]`, while the
bundled model's flange height is about `0.173502` metres. Their orientation
conventions also differ. The published single zero pose does not uniquely
determine both base and tool rotations or prove that their link geometries agree.
The local station contains no WALL frame specification. Do not infer transforms
from this one sample, substitute Dream's reference URDF, or use GUI placement.
Obtain the provider's training-frame definition/reference geometry and verify
multiple joint poses. The template intentionally leaves both transforms null
for both arms; adapter construction fails until they are explicitly configured.

## Disconnected validation

`manimux inspect` resolves configuration without contacting the provider or
hardware. It does not validate missing geometric transforms. The probe below
constructs only offline geometry, a policy worker and timeline/Smooth execution;
it never constructs a hardware driver. Provide an NPZ with
`image__d405_front`, `image__d405_left`, `image__d405_right` uint8 RGB arrays and
`state__left_arm`, `state__right_arm` seven-number joint/aperture vectors.
Keep capture timestamps/provenance alongside the file. The probe uses replay
timestamps and does not establish live sensor synchronization.

```
python -m manimux inspect --config /path/to/qualified-wall.yaml --local /path/to/station.yaml
python -m scripts.validation.wall_api_probe --config /path/to/qualified-wall.yaml --local /path/to/station.yaml --recorded-observation /path/to/observation.npz --calls 3 --output /path/to/wall-probe.json
```

For an explicit interface-only check, add `--model-state /path/to/state.json`
containing `left_ee_pose` and `right_ee_pose` in xyz/wxyz provider coordinates.
This mode skips FK/IK and command generation; it is not station qualification.
The shared response recorder retains raw replies before parsing/rejection and
links them to session, request sequence, observation identity and timing.
The probe writes a JSON report and NPZ actions/would-be commands.

Local tests use a loopback provider, real YAM geometry/IK and a disconnected
command sink, including the shared Async runtime. They do not establish remote
API inference, provider coordinate agreement, physical tracking or task success.

The 2026-12-08 live interface probe used recorded three-camera RGB images with
explicitly synthetic documented-zero flange states. Three consecutive requests
passed authenticated MessagePack inference through the process worker, with
client RTTs of about 1.58--2.29 seconds and provider-reported inference of
61.6--65.5 milliseconds. These are one local network sample, not a performance
guarantee. The probe did not exercise qualified
station FK/IK or hardware. A response declared `grip_check.status: clipped` yet
returned a right gripper value of approximately 1.00434 at source index 31.
The client rejected and recorded the complete response. Provider-side clipping
metadata is not a substitute for checking every numeric target locally.

## Operator services after qualification

Use the same qualified experiment and private station in each terminal. Verify
the target-host interpreter and absolute paths first. Check the camera service
with `python -m manimux.servers.camera.server --config /path/to/qualified-wall.yaml
--local /path/to/station.yaml --check`; this reads configuration only.
The service set is camera server, RoboGUI and runtime; there is no local model
service. The corresponding entry points are `manimux.servers.camera.server`,
`manimux.robogui.dashboard --robot yam`, and `manimux run --config ... --local ...`.
Generate standalone target-host commands only after geometric and provider
validation; reuse compatible services already owned by the operator.
Do not connect or move hardware to test this integration. The operator owns
Prepare, Warmup, Start, Finish and recovery.
