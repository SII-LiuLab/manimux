<div align="center">

<p>
  <a href="https://sii-liulab.github.io/manimux/">
    <img src="assets/manimux-teaser.png" alt="ManiMux — Everyone's Real-Robot Deployment Platform" width="100%">
  </a>
</p>

<p>
  统一部署 <strong>20+ VLA / WAM / 全模态动作策略</strong>、<strong>具身操作智能体</strong>（<code>Fast-RUA</code>、<code>RPent</code>、<code>Ora</code>）、<strong>高吞吐推理引擎</strong>（<code>XPolicyLab</code>、<code>vLLM</code>、<code>SGLang</code>、<code>TRT-LLM</code>、<code>StarVLA</code>）与 <strong>云端 API</strong>（<code>Dream-1</code>、<code>WALL-OSS</code>、<code>Poke-Aurora</code>），支持 <strong>10+ 机器人本体</strong>与 <strong>12+ 实时推理策略</strong>。
</p>

<p>
  <a href="https://sii-liulab.github.io/manimux/"><strong>网站</strong></a> ·
  <a href="https://sii-liulab.github.io/manimux/guideline.html"><strong>指南</strong></a> ·
  <a href="#快速开始"><strong>快速开始</strong></a> ·
  <a href="#离线体验-robogui"><strong>离线 GUI</strong></a> ·
  <a href="#feature-matrix"><strong>全栈生态</strong></a> ·
  <a href="#projects"><strong>真机项目</strong></a> ·
  <a href="README.md"><strong>English</strong></a>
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

## 动态

- **2026-12** — 新增 [**Ora**](skills/manimux-inference/references/deployment/ora-yam.md)（**SGLang** / **TRT-LLM** 服务）、[**Fast-RUA**](skills/manimux-inference/references/deployment/fast-rua-yam.md)（本地 **vLLM** 规划智能体）、[**WALL-OSS API**](skills/manimux-inference/references/deployment/wall-yam.md)、[**RealMan RM65-6FB**](manimux/embodiments/arm/realman/README.md)、自适应 Async/TrainRTC 执行步长，以及 **Flash UMI (`ReClock`)**（[Retimed RTC](https://sii-liulab.github.io/manimux/guideline.html#retimed-rtc) + [Sigmoid 衔接](https://sii-liulab.github.io/manimux/guideline.html#sigmoid-handoff) + [关节速度前馈补偿](https://sii-liulab.github.io/manimux/guideline.html#position-lead)）。
- **2026-11** — 集成 [**MolmoAct2**](skills/manimux-inference/references/deployment/molmoact2-yam.md)（CUDA Graph）、[**InternW0-Delta**](skills/manimux-inference/references/deployment/internw0-yam.md)、`VLASH`、双臂 [**Flexiv Rizon 4s + OmniGripper**](skills/manimux-inference/references/deployment/pi05-flexiv.md)、[**SmolVLA**](skills/manimux-inference/references/deployment/smolvla-offline.md) 与 [**LeRobotDataset v3** 导出](https://sii-liulab.github.io/manimux/guideline.html#lerobot-export)。
- **2026-10** — 新增 [**ChunkTrust AHS**](https://sii-liulab.github.io/manimux/guideline.html#chunktrust)、[**Poke-Aurora**](https://sii-liulab.github.io/manimux/guideline.html#poke-api) 与 [**Dream-1**](manimux/configs/experiments/example-yam-dream1/README.md) 云端 API、[**Franka FR3 + Robotiq**](https://sii-liulab.github.io/manimux/guideline.html#franka-deployment)，以及 [**RPent**](https://sii-liulab.github.io/manimux/guideline.html#agent-integrations) 智能体（支持本地 **vLLM** / **Fast-RUA**、Codex、Claude Code）。

> [!IMPORTANT]
> **First Usage Instructions（首次使用指南）**
>
> ManiMux 采用**半交互式（Human-in-the-Loop）工作流**：在仓库根目录打开 **Claude Code** 或 **Codex**，直接复制下方两条 Prompt 之一发送。Agent 会自动读取 [`AGENTS.md`](AGENTS.md) 与 `skills/`，严格按 **1. 机器人绑定 → 2. 模型配置 → 3. 推荐默认推理算法 → 4. 离线只读校验** 逐步推进，不确定的信息先与你确认（确保每一步你都清楚发生了什么），且**绝不会主动连接或移动真机**。
>
> **场景 1 · 跑 Demo / 自由试跑** *（无需配置评分与多布局进度；若暂无真机可直接填“无硬件离线预览”）*
> ```text
> 帮我在 [<你的机械臂型号，或“无硬件离线预览”>] 上用 [<模型或云端 API 名>] 跑一个 ManiMux Demo。请按顺序带我确认机器人绑定、模型配置和默认推荐的推理算法，不确定的地方先问我，完成离线校验后给我手动启动命令。
> ```
>
> **场景 2 · 做规模化对比实验** *（Agent 会进一步向你确认任务指令、对比算法、布局数、重复次数与评分标准）*
> ```text
> 帮我在 [<你的机械臂型号>] 上用 [<模型或云端 API 名>] 搭建一套 ManiMux 规模化对比实验。请按顺序带我确认机器人绑定、模型配置、推理算法以及实验方案（任务、布局数、重复次数与评分标准），不确定的地方先问我，完成离线校验后给我手动启动命令。
> ```
>
> **启动与操作：** 复制 Agent 回复中的 **4 条独立命令**（Agent 会自动展开为你本机已校验的绝对路径），分别在四个终端粘贴启动*（无硬件 `--demo` 仅需 1 条命令）*：
> ```bash
> # 1. Camera
> /abs/runtime/bin/python -m manimux.servers.camera.server --config /abs/exp.yaml --local /abs/station.yaml
> # 2. Model（托管云端 API 无需此终端）
> PYTHONPATH=/abs/manimux /abs/model/bin/python -m manimux.servers.policy --config /abs/exp.yaml --local /abs/station.yaml
> # 3. RoboGUI
> /abs/runtime/bin/python -m manimux.robogui.dashboard --robot yam --host 127.0.0.1 --port 8086
> # 4. Runtime（结束停机时务必先在此终端按 Ctrl-C）
> /abs/runtime/bin/python -m manimux run --config /abs/exp.yaml --local /abs/station.yaml
> ```
> 手边备好物理急停，打开 **http://127.0.0.1:8086** 在 **RoboGUI** 中手动点击 **Prepare → Warmup → Start → Finish**。

<a id="feature-matrix"></a>

## 全栈生态

<sub>鼠标悬浮任一条目可查看简介 · 完整目录与兼容性：<a href="https://sii-liulab.github.io/manimux/guideline.html#support">支持目录与采样矩阵</a> · <a href="skills/manimux-inference/references/deployment/xpolicylab.md">XPolicyLab 部署配方</a>（<a href="https://github.com/Cuzyoung/XPolicyLab/blob/cb32f9f66a70acfe322e8477c8c345d11a354377/README.md">上游模型库</a>）· <code>*</code> 实验性硬件。</sub>

<table>
  <thead>
    <tr>
      <th align="left" width="32%">硬件本体</th>
      <th align="left" width="36%">模型、引擎与 API</th>
      <th align="left" width="32%">推理与控制算法</th>
    </tr>
  </thead>
  <tbody>
    <tr valign="top">
      <td>
        <strong>机械臂与工位</strong><br>
        <a href="manimux/embodiments/arm/yam/README.md" title="单臂 / 双臂 CAN 真机工位">YAM</a>&nbsp;·
        <a href="manimux/embodiments/robot/tianji_taccap/README.md" title="天机双臂 + TacCap 工位">Tianji</a>&nbsp;·
        <a href="manimux/embodiments/arm/franka/README.md" title="Franka FR3 (FCI / Franky)">Franka&nbsp;FR3</a>&nbsp;·
        <a href="manimux/embodiments/robot/flexiv/README.md" title="非夕 Rizon 4s 双臂 (RDK)">Flexiv&nbsp;Rizon&nbsp;4s</a>&nbsp;·
        <a href="manimux/embodiments/arm/realman/README.md" title="睿尔曼六轴点位控制示例">RealMan&nbsp;RM65</a>&nbsp;·
        <span title="实验性 RoboGUI 与 CAN 组件">ALOHA*</span>&nbsp;·
        <a href="manimux/embodiments/arm/arx_x5/README.md" title="实验性 CAN 机械臂">ARX&nbsp;X5*</a>&nbsp;·
        <a href="manimux/embodiments/arm/piper/README.md" title="实验性 CAN 机械臂">PiPER*</a>
      </td>
      <td>
        <strong>云端 API 与代表 VLA</strong><br>
        <a href="manimux/configs/experiments/example-yam-dream1/README.md" title="免本地显卡 30 Hz 双臂关节云端 API">Dream-1</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/wall-yam.md" title="WALL-OSS-1.0 鉴权流式 MessagePack API">WALL-OSS</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#poke-api" title="OpenAI 兼容法兰位姿工具调用 API">Poke-Aurora</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/pi05-yam.md" title="Pi0.5 与 Pi0-FAST (JAX / PyTorch)">π0.5&nbsp;/&nbsp;FAST</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/molmoact2-yam.md" title="支持原生 CUDA Graph 重放的 MolmoAct2">MolmoAct2</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/internw0-yam.md" title="带回合记忆的 InternW0-Delta 视频动作 DiT">InternW0</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/openwam-yam.md" title="OpenWAM 与 FastWAM 世界动作模型">OpenWAM</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/xiaomi-xr1-yam.md" title="Xiaomi Robotics 1">XR-1</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/lingbot-vla2-yam.md" title="LingBot-VLA2">LingBot</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/gr00t-yam.md" title="NVIDIA GR00T N1.7">GR00T</a>
      </td>
      <td>
        <strong>调度与条件续写</strong><br>
        <a href="https://sii-liulab.github.io/manimux/guideline.html#serial" title="执行完当前前缀后再采样">Serial</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#async" title="边执行边推理 (refill / progress / multi-inflight)">Async</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#rtc" title="Real-Time Chunking 轨迹引导续写">RTC</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#retimed-rtc" title="Flash UMI (ReClock)：多臂几何重定时与位姿进度衔接">ReClock&nbsp;(Retimed&nbsp;RTC)</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#train-time-rtc" title="前缀训练续写与可选前缀修复">Train-Time&nbsp;RTC</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#paint" title="流反演前缀条件重生成">PAINT</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#train-time-rtc" title="观测相对动作条件续写">VLASH</a>
      </td>
    </tr>
    <tr valign="top">
      <td>
        <strong>末端夹爪</strong><br>
        <a href="manimux/embodiments/end_effector/robotiq/README.md" title="Robotiq 2F-85">Robotiq</a>&nbsp;·
        <a href="manimux/embodiments/end_effector/taccap/README.md" title="TacCap 视触觉夹爪">TacCap</a>&nbsp;·
        <a href="manimux/embodiments/end_effector/omnigripper" title="非夕 OmniGripper">OmniGripper</a>&nbsp;·
        <span title="YAM 平行夹爪">YAM</span>
      </td>
      <td>
        <strong>推理服务后端</strong><br>
        <a href="skills/manimux-inference/references/deployment/xpolicylab.md" title="独立环境隔离的 VLA/WAM 策略服务">XPolicyLab</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#agent-integrations" title="本地 OpenAI 兼容 RUA 规划器推理">vLLM</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/ora-yam.md" title="Ora BF16/FP8/NVFP4 高吞吐服务 + DFlash2 投机解码">SGLang</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/ora-yam.md" title="Ora 低延迟推理后端">TRT-LLM</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/starvla-offline.md" title="QwenFast (FAST) / OFT / GR00T / PI 服务">StarVLA</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#smolvla-worker" title="SmolVLA 进程托管与 LeRobotDataset v3 导出">LeRobot</a>
      </td>
      <td>
        <strong>自适应步长与优选</strong><br>
        <a href="https://sii-liulab.github.io/manimux/guideline.html#autohorizon" title="基于动作自注意力动态决定步长">AutoHorizon</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#chunktrust" title="基于去噪速度场轨迹的自适应步长">ChunkTrust&nbsp;AHS</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#aac" title="基于末端增量离散度的自适应动作块">AAC</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#bid-backward" title="后向一致性多候选优选">BID</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#act-temporal-ensemble" title="可叠加在各基础算法上的时序加权融合">ACT&nbsp;Ensemble</a>
      </td>
    </tr>
    <tr valign="top">
      <td>
        <strong>传感器</strong><br>
        <a href="manimux/embodiments/sensor/realsense/README.md" title="Intel RealSense D405 / D435">RealSense</a>&nbsp;·
        <a href="manimux/embodiments/sensor/orbbec/README.md" title="奥比中光 RGB-D">Orbbec</a>&nbsp;·
        <a href="manimux/embodiments/sensor/taccap" title="TacCap 视触觉相机">TacCap&nbsp;Cam</a>
      </td>
      <td>
        <strong>全模态与智能体</strong><br>
        <a href="skills/manimux-inference/references/deployment/ora-yam.md" title="9B 实时全模态动作模型 (1M 上下文)，通过 SGLang / TRT-LLM 部署">Ora</a>&nbsp;·
        <a href="skills/manimux-inference/references/deployment/fast-rua-yam.md" title="通过本地 vLLM 实时推理的 Robot-Use Agent">Fast-RUA</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#agent-integrations" title="具身递归智能体框架 (支持 vLLM / Codex / Claude Code)">RPent</a>
      </td>
      <td>
        <strong>平滑衔接与逆解</strong><br>
        <a href="https://sii-liulab.github.io/manimux/guideline.html#sigmoid-handoff" title="Sigmoid / Cosine / Waypoint 微分 IK 衔接">Sigmoid&nbsp;/&nbsp;Cosine</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#position-lead" title="关节速度滤波前馈补偿">Position&nbsp;Lead</a>&nbsp;·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#step-ik" title="控制步级 Step IK 与整块 Chunk IK">Step&nbsp;/&nbsp;Chunk&nbsp;IK</a>
      </td>
    </tr>
  </tbody>
</table>

<details>
<summary><strong>📐 点击查看数据流架构与运行时契约</strong></summary>

<br>

ManiMux 将模型服务与机器人控制完全解耦：模型框架负责推理；ManiMux 负责观测/动作适配、`HELLO` 启动能力握手、时间轴调度、安全限幅与录制；RoboGUI 提供操作与打分工作台。

![ManiMux architecture](assets/architecture/manimux-architecture.gif)

- **启动能力握手：** 连接真机前自动校验后端声明的 `sampling_modes`（含 [Train-Time RTC 前缀修复](https://sii-liulab.github.io/manimux/guideline.html#train-time-rtc) 与去噪轨迹支持），不兼容配置直接拦截。
- **暂停与合成自检：** [AAC](https://sii-liulab.github.io/manimux/guideline.html#aac) 需使用 `inline` 解码；AAC、AutoHorizon、ACT 与 PAINT 暂停时会丢弃旧计划。运行 `python -m scripts.validation.retimed_rtc_probe` 可无硬件验证 Retimed RTC、Sigmoid 衔接与速度前馈。
- 参考：[扩展协议](skills/manimux-development/references/README.md) · [静态架构图](assets/architecture/manimux-architecture.png) · [算法组合规则](https://sii-liulab.github.io/manimux/guideline.html#optional-algorithm-composition)。

</details>

<a id="projects"></a>

## 使用 ManiMux 开展真机实验的项目

<sub>基于 ManiMux 完成物理真机部署与评测的研究工作 · 如果你的论文或项目使用了 ManiMux 进行真机实验，欢迎提交 <a href="https://github.com/SII-LiuLab/manimux/pulls">PR</a> 或 <a href="https://github.com/SII-LiuLab/manimux/issues">Issue</a> 收录展示！</sub>

| 项目 / 论文 | 会议 / 状态 | 第一单位 | 核心方向 | 链接 |
| --- | --- | --- | --- | --- |
| **[Demo2Eval](https://sii-liulab.github.io/Demo2Eval/)**<br><sub>*From a Single Demonstration to Faithful Real-World Robot Policy Evaluation*</sub> | arXiv 2026 | 上海创智学院 (SII) | Real2Sim 真机策略代理评测 | [论文](https://arxiv.org/abs/2612.33436)&nbsp;·&nbsp;[项目](https://sii-liulab.github.io/Demo2Eval/) |
| **[SAP](https://github.com/Ericonaldo/SpatialAlignPolicy)**<br><sub>*Action-Free Spatial Supervision Boosts Hand-Eye Generalization*</sub> | arXiv 2026 | 上海创智学院 (SII) | 手眼与跨视角空间泛化策略 | [论文](https://arxiv.org/abs/2612.19323)&nbsp;·&nbsp;[项目](https://github.com/Ericonaldo/SpatialAlignPolicy) |
| **[HACo](https://opendrivelab.github.io/Haco-Page/)**<br><sub>*Learning Haptic Active Compliance for Force-Aware Dexterous Manipulation*</sub> | arXiv 2026 | 香港大学 (HKU) | 力控主动柔顺灵巧操作 | [论文](https://arxiv.org/abs/2609.36596)&nbsp;·&nbsp;[项目](https://opendrivelab.github.io/Haco-Page/) |

<a id="快速开始"></a>

## 快速开始

需要 **Python 3.11 或 3.12** 以及 [**uv**](https://docs.astral.sh/uv/)。

<a id="离线体验-robogui"></a>

### 1 · 零硬件离线体验 RoboGUI

```bash
git clone https://github.com/SII-LiuLab/manimux.git && cd manimux
uv sync --dev
uv run manimux-robogui --robot yam --demo --host 127.0.0.1 --port 8086
```

浏览器打开 **http://127.0.0.1:8086**（也可换 `--robot franka_fr3_robotiq`、`piper`、`aloha`，或用 `--list-robots` 查看全部预设）。

### 2 · 离线跑通完整实验闭环

用合成机器人与合成策略跑通 **Prepare → Start → Pause (`P`) → Finish (`F`) → 打分与录制**（先停掉 `--demo`，分两个终端运行）：

```bash
uv run manimux-robogui --robot yam --host 127.0.0.1 --port 8086
uv run manimux run --config-list manimux/configs/lists/example-synthetic.yaml
```

### 3 · 真机部署（推荐：分四个终端手动启动后端）

首次上机在 Git 忽略的私有 `station.yaml` 中绑定硬件与路径（[工位指南](skills/manimux-station-setup/references/station.md)），跑完只读体检（`inspect` / `--check` / `doctor`）后，分四个终端独立启动各后端服务（**停机时请先停终端 4 `Runtime`**）：

```bash
# 首次创建私有工位配置并完成离线只读体检（不连接硬件）
cp manimux/configs/local/yam_example.yaml manimux/configs/local/station.yaml
uv run manimux inspect --config <experiment.yaml>
uv run manimux doctor --config <experiment.yaml> \
  --runtime-python <abs-runtime-env>/bin/python --policy-python <abs-model-env>/bin/python

# 终端 1 — 相机服务 (Camera)
<abs-runtime-env>/bin/python -m manimux.servers.camera.server --config <abs-exp.yaml> --local <abs-station.yaml>
# 终端 2 — 模型 / 引擎服务 (Model / Engine；托管云端 API 跳过此步，在终端 4 导出 API Key)
<abs-model-env>/bin/python -m manimux.servers.policy --config <abs-exp.yaml> --local <abs-station.yaml>
# 终端 3 — 可视化控制台 (RoboGUI)
<abs-runtime-env>/bin/python -m manimux.robogui.dashboard --robot yam --host 127.0.0.1 --port 8086
# 终端 4 — 实时运行时 (Runtime；等待操作员在 RoboGUI 点击 Prepare → Warmup → Start；停机先停此终端)
<abs-runtime-env>/bin/python -m manimux run --config <abs-exp.yaml> --local <abs-station.yaml>
```

<sub>多方法正式对比实验可将 `--config` 换为 `--config-list <abs-study.yaml>`（换模型权重时在模型与 Runtime 终端传入相同 `--experiment-id`）。</sub>

<details>
<summary><strong>🛠️ 可选：单配置 <code>tmux</code> 托管启动（<code>manimux up</code>）</strong></summary>

<br>

对于已验证通过的单一 XPolicyLab 或云端 API 配置，也可使用 `manimux up` 在 `tmux` 中托管拉起（按 `Ctrl-C` 会先停 Runtime）：

```bash
uv run manimux up --config <experiment.yaml> \
  --runtime-python envs/yam/.venv/bin/python --policy-python <model-env>/bin/python --open
```

</details>

## 常用入口与 Agent Skills

| 目标 | 入口 |
| --- | --- |
| **部署本地 VLA / WAM / Ora** | [工位配置](https://sii-liulab.github.io/manimux/guideline.html#configuration) · [Pi05](manimux/configs/experiments/example-yam-pi05/README.md) · [MolmoAct2](skills/manimux-inference/references/deployment/molmoact2-yam.md) · [Ora (SGLang)](skills/manimux-inference/references/deployment/ora-yam.md) · [Flexiv](skills/manimux-inference/references/deployment/pi05-flexiv.md) |
| **直连云端 API 或具身 Agent** | [Dream-1](manimux/configs/experiments/example-yam-dream1/README.md) · [WALL-OSS](skills/manimux-inference/references/deployment/wall-yam.md) · [Poke-Aurora](https://sii-liulab.github.io/manimux/guideline.html#poke-api) · [RPent / Fast-RUA (vLLM)](https://sii-liulab.github.io/manimux/guideline.html#agent-integrations) |
| **方法对比与数据集导出** | [实验流程](https://sii-liulab.github.io/manimux/guideline.html#experiments) · [记录与报告](https://sii-liulab.github.io/manimux/guideline.html#records) · [导出 LeRobotDataset v3](https://sii-liulab.github.io/manimux/guideline.html#lerobot-export) |
| **AI Coding-Agent Skills** | 内置于 [`skills/`](AGENTS.md)（`station-setup`、`deploy`、`inference`、`experiments`、`development`），支持 Claude Code 与 Codex |

<a id="contributing"></a>

## 社区、安全与许可

- **贡献：** 欢迎提交硬件驱动、模型与引擎集成、推理算法与 RoboGUI 贡献，详见 [CONTRIBUTING.md](.github/CONTRIBUTING.md)。
- **安全须知：** ManiMux 会向真实机器人发送指令，按“现状”提供且无任何担保（见 [LICENSE](LICENSE)）。新配置务必先用 `execute: false` 完成只读检查，手边备好物理急停，Prepare/Warmup/Start 前清空工作区，执行期间严禁离开。
- **许可证：** [MIT](LICENSE) · [Third-Party Notices](licenses/THIRD_PARTY_NOTICES.md)。

<details open>
<summary><strong>💬 开发者微信群二维码与 BibTeX 引用</strong></summary>

<br>

<p align="center">
  <img src="assets/community/wechat-developers-20261029.jpg" alt="ManiMux 开发者微信群二维码" width="220"><br>
  <sub>若二维码已过期，请提交 <a href="https://github.com/SII-LiuLab/manimux/issues">GitHub Issue</a> 获取新邀请。</sub>
</p>

```bibtex
@misc{manimux2026,
  title        = {{ManiMux}: Everyone's Real-Robot Deployment Platform},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/SII-LiuLab/manimux}
}
```

相关上游工作请另引：[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)、[Ora](https://github.com/amazon-far/Ora)、[RPent](https://github.com/RLinf/RPent)、[Fast-RUA](https://github.com/roboterax/Fast-RUA)、[StarVLA](https://github.com/starVLA/starVLA)。

</details>
