# Local Python environments

`envs/` is a conventional location for local virtual environments, such as
`envs/yam/.venv`. It does not contain robot IPs, CAN bindings or experiment YAML.
Cloning the repository does not create these environments. Their contents are local
and ignored by Git; follow the selected deployment guide to create them.

| Location | Purpose |
| --- | --- |
| Root `.venv/` | ManiMux core, development tools and offline RoboGUI; managed by the root project |
| `envs/yam/.venv/` | YAM runtime, i2rt, cameras, RoboGUI and optional offline replay dependencies |
| `envs/tianji/.venv/` | Tianji/TacCap hardware dependencies, prepared with the body runbook |
| `envs/aloha/.venv/` | ALOHA/PiPER RoboGUI and optional ARX/PiPER SDKs; hardware validation pending |
| Model-specific environment | XPolicyLab model inference/training, such as `third_party/XPolicyLab/policy/Pi_05/openpi/.venv/` |
| `third_party/RPent/.venv/` | RPent planner (`manimux-rpent run`, RoboGUI `agent.python`); the runtime keeps its robot environment |
| Existing `envs/umi_dp/`, `envs/xr1/`, etc. | Local environment conventions still referenced by some model launchers; follow their runbooks |

The hardware process does not need torch/JAX to consume Pi05 predictions from a separate
model service. An interpreter path alone does not identify the imported ManiMux checkout:
that depends on its installation and import path. Install the intended checkout into the
appropriate environment instead of treating an old interpreter path as a source migration.

## Before handoff

1. Locate the checkout and the interpreters on the target host. Check Python
   3.11/3.12, uv and the root lockfile. In a fresh clone, run
   `uv sync --locked --no-dev` for the core CLI. A working root CLI says nothing
   about the robot SDK or model environment.
2. Use the chosen runbook. For YAM, use the [complete SDK install](../../../manimux/embodiments/arm/yam/README.md#environment)
   including its Ruckig build constraint. Verify `uv pip check` against the same
   interpreter. Check `git submodule status -- third_party/XPolicyLab`
   for Pi05, for example. A leading `-` means the checkout is missing. Initialize
   only the required path with `git submodule update --init -- third_party/XPolicyLab`.
   Preserve existing work and report mismatched revisions. Hosted APIs and the
   synthetic example do not need a local policy checkout.
3. Verify each interpreter, the ManiMux import location, and the selected SDK
   and transport packages. Check from outside the repo so the working directory
   cannot mask a missing install. For example, use the absolute runtime Python
   with `-I -c "import manimux, sys; print(sys.executable, manimux.__file__)"`.
   Check the actual checkpoint and normalization files, or the presence of the
   provider key, without exposing secrets. Never import a driver that opens devices.
4. When `video_fps > 0`, test `import cv2` and a temporary MP4 write/read with
   synthetic RGB frames in the **runtime** environment. If OpenCV is missing,
   include the `video` extra below. Use only one OpenCV distribution per environment.
   A working SDK-provided OpenCV can replace this extra. The standalone desktop
   preview using `cv2.imshow` needs a GUI-capable build instead of headless OpenCV.

For a fresh setup, create isolated environments and install the required project
dependencies. For unavailable SDKs or credentials, report the blocker and give
the next setup step for the affected interpreter. Do not rebuild an existing SDK
environment or present a template path as verified.

## Installation entry points

- First connection to your own robot: [local station setup](station.md).
- YAM SDK: [YAM component README](../../../manimux/embodiments/arm/yam/README.md).
- Offline assets: [ALOHA](aloha.md) · [PiPER](piper.md).
- ARX/PiPER: [SDK installation](robot-sdks.md) · [controller adapters](can-arms.md).
- Cameras: [RealSense README](../../../manimux/embodiments/sensor/realsense/README.md).
- Tianji/TacCap: [deployment runbook](../../manimux-inference/references/deployment/umi-dp-tianji-taccap.md).
- Models: [deployment runbook index](../../../guideline.html#support).

Hardware/model environments are usually created with `uv venv`, then populated with
`uv pip install --python`. When adding dependencies, target the interpreter explicitly:

```bash
uv pip install --python envs/yam/.venv/bin/python -e '.[replay,realsense,xpolicylab,video]'
```

Do not point root-project `uv sync` or `UV_PROJECT_ENVIRONMENT` at an existing independent
hardware/model environment: syncing the root lockfile can remove SDK/model dependencies
not declared there. Manage the root development environment through the root project normally.

## Different from configuration

- `manimux/configs/`: experiments, assemblies, inference, executors, model-service settings
  and station templates. The private `manimux/configs/local/station.yaml` binds local devices.
- [Policy recipes](../../../manimux/configs/policy/README.md#model-layout-passed-to-xpolicylab): model-side action dimensions
  and batch size, passed to XPolicyLab through experiment configuration.

Environment locations and all model launchers have not been unified into one layout.
They should not be confused with the robot's CAN, serial and IP bindings.

## Offline regression tests

Tests, fixtures and test launchers are local development resources and are excluded
from Git. Keep useful regression checks locally; do not force-add them to commits.
A fresh clone does not include `tests/`, so the commands below require a local test
suite. Formatting and lint commands are listed in [Contributing](../../manimux-development/references/README.md#contributing)
and work without that directory.

Run runtime and component tests with the runtime interpreter, from the repository root:

```bash
envs/yam/.venv/bin/python -m pytest tests/unit
envs/yam/.venv/bin/python -m pytest tests/integration/test_xpolicylab_worker.py
```

These tests use synthetic observations, fake devices and local test servers. They do
not establish real-robot readiness. Tests that require the private Tianji SDK or
TacCap geometry explicitly skip when those resources are absent; generic interface
tests still run. Use `-rs` to see the missing prerequisites.

Model-side checks need the matching model environment. For example:

```bash
third_party/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python -m pytest tests/unit/test_pi05_yam_eef.py
```

That module skips in a runtime environment without OpenPI. Installing model packages
into the hardware environment is not required. Inspect old local tests for obsolete
interfaces before including them in a regression run.
