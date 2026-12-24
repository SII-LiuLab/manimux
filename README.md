<div align="center">

<p>
  <a href="https://sii-liulab.github.io/manimux/">
    <img src="assets/manimux-teaser.png" alt="ManiMux — Everyone's Real-Robot Deployment Platform" width="100%">
  </a>
</p>

<p>
  Deploy <strong>20+ VLA / WAM / Omni-Action policies</strong>, <strong>Robot-Use Agents</strong> (<code>Fast-RUA</code>, <code>RPent</code>, <code>Ora</code>), <strong>high-throughput serving</strong> (<code>XPolicyLab</code>, <code>vLLM</code>, <code>SGLang</code>, <code>TRT-LLM</code>, <code>StarVLA</code>), and <strong>Cloud APIs</strong> (<code>Dream-1</code>, <code>WALL-OSS</code>, <code>Poke-Aurora</code>) across <strong>10+ robot embodiments</strong> with <strong>12+ real-time inference strategies</strong>.
</p>

<p>
  <a href="https://sii-liulab.github.io/manimux/"><strong>Website</strong></a> ·
  <a href="https://sii-liulab.github.io/manimux/guideline.html"><strong>Guide</strong></a> ·
  <a href="#quick-start"><strong>Quick Start</strong></a> ·
  <a href="#try-robogui-offline"><strong>Offline GUI</strong></a> ·
  <a href="#feature-matrix"><strong>Ecosystem</strong></a> ·
  <a href="#projects"><strong>Projects</strong></a> ·
  <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3B82F6?style=flat&labelColor=334155&logo=python&logoColor=FFD43B" alt="Python: 3.11 | 3.12"></a>
  <a href="#feature-matrix"><img src="https://img.shields.io/badge/Policies%20%26%20Agents-20%2B-8B5CF6?style=flat&labelColor=334155" alt="Policies & Agents: 20+"></a>
  <a href="#feature-matrix"><img src="https://img.shields.io/badge/Serving-XPolicyLab%20%7C%20vLLM%20%7C%20SGLang%20%7C%20TRT--LLM-10B981?style=flat&labelColor=334155" alt="Serving: XPolicyLab | vLLM | SGLang | TRT-LLM"></a>
  <a href="#feature-matrix"><img src="https://img.shields.io/badge/Embodiments-10%2B-F97316?style=flat&labelColor=334155" alt="Embodiments: 10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-06B6D4?style=flat&labelColor=334155" alt="License: MIT"></a>
  <a href="https://github.com/SII-LiuLab/manimux/stargazers"><img src="https://img.shields.io/github/stars/SII-LiuLab/manimux?style=flat&label=Stars&color=F59E0B&labelColor=334155&logo=github&logoColor=white" alt="GitHub stars"></a>
</p>

</div>

## News

- **2026-12** — [**Ora**](skills/manimux-inference/references/deployment/ora-yam.md) (**SGLang** / **TRT-LLM** host), [**Fast-RUA**](skills/manimux-inference/references/deployment/fast-rua-yam.md) (**vLLM** local planner), [**WALL-OSS API**](skills/manimux-inference/references/deployment/wall-yam.md), [**RealMan RM65-6FB**](manimux/embodiments/arm/realman/README.md), adaptive Async/TrainRTC horizons, and **Flash UMI (`ReClock`)** ([Retimed RTC](https://sii-liulab.github.io/manimux/guideline.html#retimed-rtc) + [Sigmoid handoff](https://sii-liulab.github.io/manimux/guideline.html#sigmoid-handoff) + [joint position lead](https://sii-liulab.github.io/manimux/guideline.html#position-lead)).
- **2026-11** — [**MolmoAct2**](skills/manimux-inference/references/deployment/molmoact2-yam.md) (CUDA Graph), [**InternW0-Delta**](skills/manimux-inference/references/deployment/internw0-yam.md), `VLASH`, dual-arm [**Flexiv Rizon 4s + OmniGripper**](skills/manimux-inference/references/deployment/pi05-flexiv.md), [**SmolVLA**](skills/manimux-inference/references/deployment/smolvla-offline.md), and [**LeRobotDataset v3** export](https://sii-liulab.github.io/manimux/guideline.html#lerobot-export).
- **2026-10** — [**ChunkTrust AHS**](https://sii-liulab.github.io/manimux/guideline.html#chunktrust), [**Poke-Aurora**](https://sii-liulab.github.io/manimux/guideline.html#poke-api) & [**Dream-1**](manimux/configs/experiments/example-yam-dream1/README.md) Cloud APIs, [**Franka FR3 + Robotiq**](https://sii-liulab.github.io/manimux/guideline.html#franka-deployment), and [**RPent**](https://sii-liulab.github.io/manimux/guideline.html#agent-integrations) physical agents (local **vLLM** / **Fast-RUA**, Codex, Claude Code).

> [!IMPORTANT]
> **First Usage Instructions**
>
> ManiMux is **semi-interactive by design**: open **Claude Code** or **Codex** in this repository and paste one of the two prompts below. The agent automatically reads [`AGENTS.md`](AGENTS.md) & `skills/`, guides you step by step (**1. Robot Station → 2. Model → 3. Recommended Default Inference Strategy → 4. Offline Check**), confirms anything uncertain with you so you know what happens at every step, and **never touches or moves real hardware on its own**.
>
> **Option 1 · Run a Demo / Free Rollout** *(no study rubric or layout setup; write `"offline demo"` if you have no hardware yet)*
> ```text
> Help me set up a ManiMux demo on [<your robot, or "offline demo">] with [<your model / Cloud API>]. Walk me step by step through robot binding, model setup, and the recommended default inference strategy, confirm anything uncertain with me, run offline checks, and give me the manual launch commands.
> ```
>
> **Option 2 · Run a Scaled Experiment Study** *(the agent will also ask for your tasks, compared methods, layouts, repeats, and scoring rubric)*
> ```text
> Help me build a scaled ManiMux experiment study on [<your robot>] with [<your model(s) / Cloud API>]. Walk me step by step through robot binding, model setup, inference strategies, and the study protocol (tasks, layouts, repeats, scoring rubric), confirm uncertain details with me, validate offline, and give me the manual launch commands.
> ```
>
> **Launch & operate:** Copy the **4 standalone commands** returned by the agent (expanded to your machine's verified absolute paths) into 4 separate terminals to start *(or 1 command for hardware-free `--demo`)*:
> ```bash
> # 1. Camera
> /abs/runtime/bin/python -m manimux.servers.camera.server --config /abs/exp.yaml --local /abs/station.yaml
> # 2. Model (omitted for hosted Cloud APIs)
> PYTHONPATH=/abs/manimux /abs/model/bin/python -m manimux.servers.policy --config /abs/exp.yaml --local /abs/station.yaml
> # 3. RoboGUI
> /abs/runtime/bin/python -m manimux.robogui.dashboard --robot yam --host 127.0.0.1 --port 8086
> # 4. Runtime (always stop this terminal first with Ctrl-C)
> /abs/runtime/bin/python -m manimux run --config /abs/exp.yaml --local /abs/station.yaml
> ```
> Open **http://127.0.0.1:8086** with a physical E-Stop in reach to click **Prepare → Warmup → Start → Finish** manually.

<a id="what-you-can-do"></a>
<a id="integrate"></a>
<a id="included-integrations"></a>
<a id="integrations"></a>
<a id="feature-matrix"></a>

## Ecosystem

<sub>Hover over any item for details · Full catalog &amp; compatibility: <a href="https://sii-liulab.github.io/manimux/guideline.html#support">Support &amp; Sampling Matrix</a> · <a href="skills/manimux-inference/references/deployment/xpolicylab.md">XPolicyLab Recipes</a> (<a href="https://github.com/Cuzyoung/XPolicyLab/blob/cb32f9f66a70acfe322e8477c8c345d11a354377/README.md">Upstream Zoo</a>) · <code>*</code> experimental hardware.</sub>

<table>
  <thead>
    <tr>
      <th align="left" width="32%">Embodiments</th>
      <th align="left" width="36%">Models, Engines &amp; APIs</th>
      <th align="left" width="32%">Inference &amp; Control</th>
    </tr>
  </thead>
  <tbody>
    <tr valign="top">
      <td>
        <strong>Arms &amp; Stations</strong><br>
        <a href="manimux/embodiments/arm/yam/README.md" title="Single &amp; bimanual CAN station">YAM</a>&nbsp;·
        <a href="manimux/embodiments/robot/tianji_taccap/README.md" title="Dual-arm Tianji + TacCap station">Tianji</a>&nbsp;·
        <a href="manimux/embodiments/arm/franka/README.md" title="Franka FR3 via FCI / Franky">Franka&nbsp;FR3</a>&nbsp;·
        <a href="manimux/embodiments/robot/flexiv/README.md" title="Dual-arm Flexiv Rizon 4s via RDK">Flexiv&nbsp;Rizon&nbsp;4s</a>&nbsp;·
        <a href="manimux/embodiments/arm/realman/README.md" title="6-DoF point-to-point joint control example">RealMan&nbsp;RM65</a>&nbsp;·
        <span title="Experimental RoboGUI &amp; CAN assembly">ALOHA*</span>&nbsp;·
        <a href="manimux/embodiments/arm/arx_x5/README.md" title="Experimental CAN arm">ARX&nbsp;X5*</a>&nbsp;·
        <a href="manimux/embodiments/arm/piper/README.md" title="Experimental CAN arm">PiPER*</a>
      </td>
      <td>
        <strong>Cloud APIs &amp; Featured VLAs</strong><br>
        <a href="manimux/configs/experiments/example-yam-dream1/README.md" title="Zero-GPU 30 Hz bimanual YAM joint API">Dream-1</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/wall-yam.md" title="Zero-GPU WALL-OSS-1.0 streaming MessagePack API">WALL-OSS</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#poke-api" title="Zero-GPU OpenAI-compatible flange-pose VLA API">Poke-Aurora</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/pi05-yam.md" title="Pi0.5 &amp; Pi0-FAST (JAX / PyTorch)">π0.5&nbsp;/&nbsp;FAST</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/molmoact2-yam.md" title="MolmoAct2 with native CUDA Graph replay">MolmoAct2</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/internw0-yam.md" title="InternW0-Delta video+action DiT with episode memory">InternW0</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/openwam-yam.md" title="OpenWAM &amp; FastWAM world-action models">OpenWAM</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/xiaomi-xr1-yam.md" title="Xiaomi Robotics 1">XR-1</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/lingbot-vla2-yam.md" title="LingBot-VLA2">LingBot</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/gr00t-yam.md" title="NVIDIA GR00T N1.7">GR00T</a>
      </td>
      <td>
        <strong>Scheduling &amp; Continuation</strong><br>
        <a href="https://sii-liulab.github.io/manimux/guideline.html#serial" title="Execute chunk prefix before next observation">Serial</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#async" title="Overlap inference &amp; execution (refill / progress / multi-inflight)">Async</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#rtc" title="Real-Time Chunking guided continuation">RTC</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#retimed-rtc" title="Flash UMI (ReClock): geometry-equalized multi-arm retiming &amp; pose-progress handoff">ReClock&nbsp;(Retimed&nbsp;RTC)</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#train-time-rtc" title="Prefix-trained continuation with optional prefix repair">Train-Time&nbsp;RTC</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#paint" title="Prefix-conditioned flow inversion &amp; regeneration">PAINT</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#train-time-rtc" title="Observation-relative action conditioning">VLASH</a>
      </td>
    </tr>
    <tr valign="top">
      <td>
        <strong>Grippers</strong><br>
        <a href="manimux/embodiments/end_effector/robotiq/README.md" title="Robotiq 2F-85 / Modbus">Robotiq</a>&nbsp;·
        <a href="manimux/embodiments/end_effector/taccap/README.md" title="Visuotactile gripper">TacCap</a>&nbsp;·
        <a href="manimux/embodiments/end_effector/omnigripper" title="Flexiv USB2CAN OmniGripper">OmniGripper</a>&nbsp;·
        <span title="Native YAM parallel gripper">YAM</span>
      </td>
      <td>
        <strong>Serving Backends</strong><br>
        <a href="skills/manimux-inference/references/deployment/xpolicylab.md" title="Isolated VLA/WAM policy serving over MessagePack/WebSocket">XPolicyLab</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#agent-integrations" title="Local OpenAI-compatible RUA planners">vLLM</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/ora-yam.md" title="Ora BF16/FP8/NVFP4 serving with DFlash2 speculative decoding">SGLang</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/ora-yam.md" title="Low-latency Ora action serving">TRT-LLM</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/starvla-offline.md" title="QwenFast (FAST) / OFT / GR00T / PI server">StarVLA</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#smolvla-worker" title="Supervised SmolVLA worker &amp; LeRobotDataset v3 export">LeRobot</a>
      </td>
      <td>
        <strong>Adaptive Horizon &amp; Selection</strong><br>
        <a href="https://sii-liulab.github.io/manimux/guideline.html#autohorizon" title="Third-step action self-attention horizon selector">AutoHorizon</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#chunktrust" title="Denoising velocity-trace adaptive horizon">ChunkTrust&nbsp;AHS</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#aac" title="Candidate dispersion adaptive chunking">AAC</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#bid-backward" title="Backward-consistency candidate selection">BID</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#act-temporal-ensemble" title="Composable temporal ensembling across overlapping chunks">ACT&nbsp;Ensemble</a>
      </td>
    </tr>
    <tr valign="top">
      <td>
        <strong>Sensors</strong><br>
        <a href="manimux/embodiments/sensor/realsense/README.md" title="Intel RealSense D405 / D435">RealSense</a>&nbsp;·
        <a href="manimux/embodiments/sensor/orbbec/README.md" title="Orbbec RGB-D">Orbbec</a>&nbsp;·
        <a href="manimux/embodiments/sensor/taccap" title="TacCap tactile camera">TacCap&nbsp;Cam</a>
      </td>
      <td>
        <strong>Omni-Action &amp; Agents</strong><br>
        <a href="skills/manimux-inference/references/deployment/ora-yam.md" title="9B Realtime Omni Action Model (1M context) served via SGLang / TRT-LLM">Ora</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/fast-rua-yam.md" title="Real-time Robot-Use Agent served locally via vLLM">Fast-RUA</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#agent-integrations" title="Recursive Physical Agent harness (vLLM / Codex / Claude Code)">RPent</a>
      </td>
      <td>
        <strong>Handoff &amp; IK</strong><br>
        <a href="https://sii-liulab.github.io/manimux/guideline.html#sigmoid-handoff" title="Smooth sigmoid / cosine / waypoint transitions">Sigmoid&nbsp;/&nbsp;Cosine</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#position-lead" title="Filtered joint velocity feedforward">Position&nbsp;Lead</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#step-ik" title="Per-tick Step IK &amp; pre-commit Chunk IK">Step&nbsp;/&nbsp;Chunk&nbsp;IK</a>
      </td>
    </tr>
  </tbody>
</table>

<details>
<summary><strong>📐 Architecture &amp; runtime contracts</strong></summary>

<br>

ManiMux decouples model/agent serving from hardware control: frameworks own inference; ManiMux owns adapters, `HELLO` capability checks, timeline scheduling, safety bounds, and Zarr/MP4 recording; RoboGUI owns operator control.

![ManiMux architecture](assets/architecture/manimux-architecture.gif)

- **Capability checks:** Startup `HELLO` handshakes verify supported `sampling_modes` (including [Train-Time RTC prefix repair](https://sii-liulab.github.io/manimux/guideline.html#train-time-rtc) and denoising traces) before connecting hardware.
- **Pause & IK timing:** [AAC](https://sii-liulab.github.io/manimux/guideline.html#aac) requires `inline` decoding; AAC, AutoHorizon, ACT, and PAINT discard pending plans on Pause. Run `python -m scripts.validation.retimed_rtc_probe` for an offline synthetic check of Retimed RTC, Sigmoid handoff, and Position Lead.
- References: [Extension Protocols](skills/manimux-development/references/README.md) · [Static Diagram](assets/architecture/manimux-architecture.png) · [Algorithm Compositions](https://sii-liulab.github.io/manimux/guideline.html#optional-algorithm-composition).

</details>

<a id="projects"></a>

## Projects Powered by ManiMux

<sub>Research projects conducting real-robot experiments with ManiMux · Using ManiMux in your real-robot study? Open a <a href="https://github.com/SII-LiuLab/manimux/pulls">PR</a> or <a href="https://github.com/SII-LiuLab/manimux/issues">Issue</a> to list your work!</sub>

| Project / Paper | Venue | Affiliation | Highlight | Links |
| --- | --- | --- | --- | --- |
| **[Demo2Eval](https://sii-liulab.github.io/Demo2Eval/)**<br><sub>*From a Single Demonstration to Faithful Real-World Robot Policy Evaluation*</sub> | arXiv 2026 | Shanghai Innovation Institute | Real2Sim as Evaluation Proxy | [Paper](https://arxiv.org/abs/2612.33436)&nbsp;·&nbsp;[Project](https://sii-liulab.github.io/Demo2Eval/) |
| **[SAP](https://github.com/Ericonaldo/SpatialAlignPolicy)**<br><sub>*Action-Free Spatial Supervision Boosts Hand-Eye Generalization*</sub> | arXiv 2026 | Shanghai Innovation Institute | Hand-Eye Spatial Generalization | [Paper](https://arxiv.org/abs/2612.19323)&nbsp;·&nbsp;[Project](https://github.com/Ericonaldo/SpatialAlignPolicy) |
| **[HACo](https://opendrivelab.github.io/Haco-Page/)**<br><sub>*Learning Haptic Active Compliance for Force-Aware Dexterous Manipulation*</sub> | arXiv 2026 | The University of Hong Kong | Force-Aware Dexterous Manipulation | [Paper](https://arxiv.org/abs/2609.36596)&nbsp;·&nbsp;[Project](https://opendrivelab.github.io/Haco-Page/) |

<a id="quick-start"></a>

## Quick Start

Requires **Python 3.11 or 3.12** and [**uv**](https://docs.astral.sh/uv/).

<a id="try-robogui-offline"></a>

### 1 · Offline RoboGUI Demo (No Hardware, No Weights)

```bash
git clone https://github.com/SII-LiuLab/manimux.git && cd manimux
uv sync --dev
uv run manimux-robogui --robot yam --demo --host 127.0.0.1 --port 8086
```

Open **http://127.0.0.1:8086** (also try `--robot franka_fr3_robotiq`, `piper`, `aloha`, or `--list-robots`).

### 2 · Offline Closed-Loop Trial Study

Run **Prepare → Start → Pause (`P`) → Finish (`F`) → Scoring & Recording** with a synthetic robot and policy (stop `--demo` first; run in two terminals):

```bash
uv run manimux-robogui --robot yam --host 127.0.0.1 --port 8086
uv run manimux run --config-list manimux/configs/lists/example-synthetic.yaml
```

<a id="start-the-services-by-hand"></a>

### 3 · Real-Robot Deployment (Recommended: 4 Standalone Terminals)

Bind private device addresses & paths once in git-ignored `station.yaml` ([Station Guide](skills/manimux-station-setup/references/station.md)), run disconnected preflight checks (`inspect` / `--check` / `doctor`), then start each backend in its own terminal (**stop Terminal 4 `Runtime` first** when shutting down):

```bash
# One-time station template & read-only preflight (no hardware connection)
cp manimux/configs/local/yam_example.yaml manimux/configs/local/station.yaml
uv run manimux inspect --config <experiment.yaml>
uv run manimux doctor --config <experiment.yaml> \
  --runtime-python <abs-runtime-env>/bin/python --policy-python <abs-model-env>/bin/python

# Terminal 1 — Camera server
<abs-runtime-env>/bin/python -m manimux.servers.camera.server --config <abs-exp.yaml> --local <abs-station.yaml>
# Terminal 2 — Model / Engine server (omit for hosted Cloud APIs; export API key in Terminal 4)
<abs-model-env>/bin/python -m manimux.servers.policy --config <abs-exp.yaml> --local <abs-station.yaml>
# Terminal 3 — RoboGUI
<abs-runtime-env>/bin/python -m manimux.robogui.dashboard --robot yam --host 127.0.0.1 --port 8086
# Terminal 4 — Runtime (waits for operator Prepare → Warmup → Start in RoboGUI; stop this terminal first)
<abs-runtime-env>/bin/python -m manimux run --config <abs-exp.yaml> --local <abs-station.yaml>
```

<sub>For multi-method studies, pass `--config-list <abs-study.yaml>` (and matching `--experiment-id` when switching checkpoints) to Camera, Model, and Runtime.</sub>

<details>
<summary><strong>🛠️ Optional: Single-config <code>tmux</code> launcher (<code>manimux up</code>)</strong></summary>

<br>

For a single already-qualified XPolicyLab or Cloud API config, `manimux up` can supervise the four services in `tmux` (`Ctrl-C` stops runtime first):

```bash
uv run manimux up --config <experiment.yaml> \
  --runtime-python envs/yam/.venv/bin/python --policy-python <model-env>/bin/python --open
```

</details>

<a id="dream-1-hosted-inference"></a>

## Guides & Agent Skills

| Workflow | Start Here |
| --- | --- |
| **Deploy local VLA / WAM / Ora** | [Station Setup](https://sii-liulab.github.io/manimux/guideline.html#configuration) · [Pi05](manimux/configs/experiments/example-yam-pi05/README.md) · [MolmoAct2](skills/manimux-inference/references/deployment/molmoact2-yam.md) · [Ora (SGLang)](skills/manimux-inference/references/deployment/ora-yam.md) · [Flexiv](skills/manimux-inference/references/deployment/pi05-flexiv.md) |
| **Run Cloud APIs or Agents** | [Dream-1](manimux/configs/experiments/example-yam-dream1/README.md) · [WALL-OSS](skills/manimux-inference/references/deployment/wall-yam.md) · [Poke-Aurora](https://sii-liulab.github.io/manimux/guideline.html#poke-api) · [RPent / Fast-RUA (vLLM)](https://sii-liulab.github.io/manimux/guideline.html#agent-integrations) |
| **Compare methods & export data** | [Experiment Guide](https://sii-liulab.github.io/manimux/guideline.html#experiments) · [Records & Reports](https://sii-liulab.github.io/manimux/guideline.html#records) · [LeRobotDataset v3 Export](https://sii-liulab.github.io/manimux/guideline.html#lerobot-export) |
| **AI Coding-Agent Skills** | Built-in under [`skills/`](AGENTS.md) (`station-setup`, `deploy`, `inference`, `experiments`, `development`) for Claude Code & Codex |

<a id="contributing"></a>
<a id="developer-community"></a>

## Community, Safety & License

- **Contributing:** PRs for robots, models, serving backends, inference algorithms, and RoboGUI are welcome — see [CONTRIBUTING.md](.github/CONTRIBUTING.md).
- **Safety:** ManiMux drives physical robots *"as is"* without warranty ([LICENSE](LICENSE)). Always start new configs with `execute: false` and read-only checks, keep a physical E-Stop within reach, clear the workspace before Prepare/Warmup/Start, and never leave an executing robot unattended.
- **License:** [MIT](LICENSE) · [Third-Party Notices](licenses/THIRD_PARTY_NOTICES.md).

<details open>
<summary><strong>💬 Developer WeChat Group &amp; BibTeX Citation</strong></summary>

<br>

<p align="center">
  <img src="assets/community/wechat-developers-20261029.jpg" alt="ManiMux developer WeChat group QR code" width="220"><br>
  <sub>If the QR code has expired, please open a <a href="https://github.com/SII-LiuLab/manimux/issues">GitHub Issue</a>.</sub>
</p>

```bibtex
@misc{manimux2026,
  title        = {{ManiMux}: Everyone's Real-Robot Deployment Platform},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/SII-LiuLab/manimux}
}
```

Please also cite upstream frameworks used in your work: [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab), [Ora](https://github.com/amazon-far/Ora), [RPent](https://github.com/RLinf/RPent), [Fast-RUA](https://github.com/roboterax/Fast-RUA), and [StarVLA](https://github.com/starVLA/starVLA).

</details>
