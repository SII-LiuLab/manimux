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
  <a href="README.md"><strong>English</strong></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-27303F?style=flat&labelColor=10141B&logo=python&logoColor=white" alt="Python: 3.11 | 3.12"></a>
  <a href="#feature-matrix"><img src="https://img.shields.io/badge/Policies%20%26%20Agents-20%2B-27303F?style=flat&labelColor=10141B" alt="Policies & Agents: 20+"></a>
  <a href="#feature-matrix"><img src="https://img.shields.io/badge/Serving-XPolicyLab%20%7C%20vLLM%20%7C%20SGLang%20%7C%20TRT--LLM-27303F?style=flat&labelColor=10141B" alt="Serving: XPolicyLab | vLLM | SGLang | TRT-LLM"></a>
  <a href="#feature-matrix"><img src="https://img.shields.io/badge/Embodiments-10%2B-27303F?style=flat&labelColor=10141B" alt="Embodiments: 10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-4B5565?style=flat&labelColor=10141B" alt="License: MIT"></a>
  <a href="https://github.com/SII-LiuLab/manimux/stargazers"><img src="https://img.shields.io/github/stars/SII-LiuLab/manimux?style=flat&label=Stars&color=158060&labelColor=10141B&logo=github&logoColor=white" alt="GitHub stars"></a>
</p>

</div>

## 动态

- **2026-12** — 新增 [**Ora**](skills/manimux-inference/references/deployment/ora-yam.md)（**SGLang** / **TRT-LLM** 服务）、[**Fast-RUA**](skills/manimux-inference/references/deployment/fast-rua-yam.md)（本地 **vLLM** 规划智能体）、[**WALL-OSS API**](skills/manimux-inference/references/deployment/wall-yam.md)、[**RealMan RM65-6FB**](manimux/embodiments/arm/realman/README.md)、自适应 Async/TrainRTC 执行步长，以及 **Flash UMI (`ReClock`)**（[Retimed RTC](https://sii-liulab.github.io/manimux/guideline.html#retimed-rtc) + [Sigmoid 衔接](https://sii-liulab.github.io/manimux/guideline.html#sigmoid-handoff) + [关节速度前馈补偿](https://sii-liulab.github.io/manimux/guideline.html#position-lead)）。
- **2026-11** — 集成 [**MolmoAct2**](skills/manimux-inference/references/deployment/molmoact2-yam.md)（CUDA Graph）、[**InternW0-Delta**](skills/manimux-inference/references/deployment/internw0-yam.md)、`VLASH`、双臂 [**Flexiv Rizon 4s + OmniGripper**](skills/manimux-inference/references/deployment/pi05-flexiv.md)、[**SmolVLA**](skills/manimux-inference/references/deployment/smolvla-offline.md) 与 [**LeRobotDataset v3** 导出](https://sii-liulab.github.io/manimux/guideline.html#lerobot-export)。
- **2026-10** — 新增 [**ChunkTrust AHS**](https://sii-liulab.github.io/manimux/guideline.html#chunktrust)、[**Poke-Aurora**](https://sii-liulab.github.io/manimux/guideline.html#poke-api) 与 [**Dream-1**](manimux/configs/experiments/example-yam-dream1/README.md) 云端 API、[**Franka FR3 + Robotiq**](https://sii-liulab.github.io/manimux/guideline.html#franka-deployment)，以及 [**RPent**](https://sii-liulab.github.io/manimux/guideline.html#agent-integrations) 智能体（支持本地 **vLLM** / **Fast-RUA**、Codex、Claude Code）。

> [!IMPORTANT]
> **用 Codex 或 Claude Code 配置实验**
>
> 在仓库根目录打开 Agent，直接描述需求。[操作指南](AGENTS.md)按任务选择检查项目。可以先试下面任意一句。
>
> - “离线查看 `example-synthetic`，每种方法计划做几次试验？”
> - “把我的实验列表中 Serial 的每个布局改成 5 次，保留已有记录，告诉我计划总数。”
> - “用现有 YAM 工位和 π₀.₅ 准备一次试跑。离线验证配置，给我手动启动命令。”
>
> 查看和编辑配置无需启动服务。连接真机或执行动作需要明确授权。上机时由操作员在 RoboGUI 中控制，确保物理急停触手可及。

<a id="feature-matrix"></a>

## 全栈生态

<sub>鼠标悬浮任一条目可查看简介；点击下方折叠栏展开 20+ 已集成模型与推理引擎图卡及技术说明。</sub>

<table>
  <thead>
    <tr>
      <th width="30%">硬件本体</th>
      <th width="38%">模型、引擎与 API</th>
      <th width="32%">推理与控制算法</th>
    </tr>
  </thead>
  <tbody>
    <tr valign="top">
      <td>
        <strong>机械臂与工位</strong><br>
        <a href="manimux/embodiments/arm/yam/README.md" title="单臂 / 双臂 CAN 真机工位">YAM</a> ·
        <a href="manimux/embodiments/robot/tianji_taccap/README.md" title="天机双臂 + TacCap 工位">Tianji</a> ·
        <a href="manimux/embodiments/arm/franka/README.md" title="Franka FR3 (FCI / Franky)">Franka FR3</a> ·
        <a href="manimux/embodiments/robot/flexiv/README.md" title="非夕 Rizon 4s 双臂 (RDK)">Flexiv Rizon 4s</a> ·
        <a href="manimux/embodiments/arm/realman/README.md" title="睿尔曼六轴点位控制示例">RealMan RM65</a> ·
        <span title="实验性 RoboGUI 与 CAN 组件">ALOHA*</span> ·
        <a href="manimux/embodiments/arm/arx_x5/README.md" title="实验性 CAN 机械臂">ARX X5*</a> ·
        <a href="manimux/embodiments/arm/piper/README.md" title="实验性 CAN 机械臂">PiPER*</a>
        <br><br>
        <strong>末端夹爪</strong><br>
        <a href="manimux/embodiments/end_effector/robotiq/README.md" title="Robotiq 2F-85">Robotiq</a> ·
        <a href="manimux/embodiments/end_effector/taccap/README.md" title="TacCap 视触觉夹爪">TacCap</a> ·
        <a href="manimux/embodiments/end_effector/omnigripper" title="非夕 OmniGripper">OmniGripper</a> ·
        <span title="YAM 平行夹爪">YAM</span>
        <br><br>
        <strong>传感器</strong><br>
        <a href="manimux/embodiments/sensor/realsense/README.md" title="Intel RealSense D405 / D435">RealSense</a> ·
        <a href="manimux/embodiments/sensor/orbbec/README.md" title="奥比中光 RGB-D">Orbbec</a> ·
        <a href="manimux/embodiments/sensor/taccap" title="TacCap 视触觉相机">TacCap Cam</a>
      </td>
      <td>
        <strong>全模态与智能体</strong><br>
        <a href="skills/manimux-inference/references/deployment/ora-yam.md" title="9B 实时全模态动作模型 (1M 上下文)，通过 SGLang / TRT-LLM 部署">Ora</a> ·
        <a href="skills/manimux-inference/references/deployment/fast-rua-yam.md" title="通过本地 vLLM 实时推理的 Robot-Use Agent">Fast-RUA</a> ·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#agent-integrations" title="具身递归智能体框架 (支持 vLLM / Codex / Claude Code)">RPent</a>
        <br><br>
        <strong>推理服务后端</strong><br>
        <a href="skills/manimux-inference/references/deployment/xpolicylab.md" title="独立环境隔离的 VLA/WAM 策略服务">XPolicyLab</a> ·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#agent-integrations" title="本地 RUA 规划器推理与 PRM-as-a-Judge 评测">vLLM</a> ·
        <a href="skills/manimux-inference/references/deployment/ora-yam.md" title="Ora BF16/FP8/NVFP4 高吞吐服务 + DFlash2 投机解码">SGLang</a> ·
        <a href="skills/manimux-inference/references/deployment/ora-yam.md" title="Ora 低延迟推理后端">TRT-LLM</a> ·
        <a href="skills/manimux-inference/references/deployment/starvla-offline.md" title="QwenFast (FAST) / OFT / GR00T / PI 服务">StarVLA</a> ·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#smolvla-worker" title="SmolVLA 进程托管与 LeRobotDataset v3 导出">LeRobot</a>
        <br><br>
        <strong>云端 API 与代表 VLA</strong><br>
        <a href="manimux/configs/experiments/example-yam-dream1/README.md" title="免本地显卡 30 Hz 双臂关节云端 API">Dream-1</a> ·
        <a href="skills/manimux-inference/references/deployment/wall-yam.md" title="WALL-OSS-1.0 鉴权流式 MessagePack API">WALL-OSS</a> ·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#poke-api" title="OpenAI 兼容法兰位姿工具调用 API">Poke-Aurora</a> ·
        <a href="skills/manimux-inference/references/deployment/pi05-yam.md" title="Pi0.5 与 Pi0-FAST (JAX / PyTorch)">π0.5 / FAST</a> ·
        <a href="skills/manimux-inference/references/deployment/molmoact2-yam.md" title="支持原生 CUDA Graph 重放的 MolmoAct2">MolmoAct2</a> ·
        <a href="skills/manimux-inference/references/deployment/internw0-yam.md" title="带回合记忆的 InternW0-Delta 视频动作 DiT">InternW0</a> ·
        <a href="skills/manimux-inference/references/deployment/openwam-yam.md" title="OpenWAM 与 FastWAM 世界动作模型">OpenWAM</a> ·
        <a href="skills/manimux-inference/references/deployment/xiaomi-xr1-yam.md" title="Xiaomi Robotics 1">XR-1</a> ·
        <a href="skills/manimux-inference/references/deployment/lingbot-vla2-yam.md" title="LingBot-VLA2">LingBot</a> ·
        <a href="skills/manimux-inference/references/deployment/gr00t-yam.md" title="NVIDIA GR00T N1.7">GR00T</a>
      </td>
      <td>
        <strong>调度与条件续写</strong><br>
        <a href="https://sii-liulab.github.io/manimux/guideline.html#serial" title="执行完当前前缀后再采样">Serial</a> ·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#async" title="边执行边推理 (refill / progress / multi-inflight)">Async</a> ·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#rtc" title="Real-Time Chunking 轨迹引导续写">RTC</a> ·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#retimed-rtc" title="Flash UMI (ReClock)：多臂几何重定时与位姿进度衔接">ReClock (Retimed RTC)</a> ·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#train-time-rtc" title="前缀训练续写与可选前缀修复">Train-Time RTC</a> ·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#paint" title="流反演前缀条件重生成">PAINT</a> ·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#train-time-rtc" title="观测相对动作条件续写">VLASH</a>
        <br><br>
        <strong>自适应步长与优选</strong><br>
        <a href="https://sii-liulab.github.io/manimux/guideline.html#autohorizon" title="基于动作自注意力动态决定步长">AutoHorizon</a> ·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#chunktrust" title="基于去噪速度场轨迹的自适应步长">ChunkTrust AHS</a> ·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#aac" title="基于末端增量离散度的自适应动作块">AAC</a> ·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#bid-backward" title="后向一致性多候选优选">BID</a> ·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#act-temporal-ensemble" title="可叠加在各基础算法上的时序加权融合">ACT Ensemble</a>
        <br><br>
        <strong>平滑衔接、逆解与评测</strong><br>
        <a href="https://sii-liulab.github.io/manimux/guideline.html#sigmoid-handoff" title="Sigmoid / Cosine / Waypoint 微分 IK 衔接">Sigmoid / Cosine</a> ·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#position-lead" title="关节速度滤波前馈补偿">Position Lead</a> ·
        <a href="https://sii-liulab.github.io/manimux/guideline.html#step-ik" title="控制步级 Step IK 与整块 Chunk IK">Step / Chunk IK</a> ·
        <a href="https://github.com/YuyangLiu2003/PRM-as-a-Judge" title="基于 vLLM 的 Robo-Dopamine 自动轨迹评测">PRM Judge</a>
      </td>
    </tr>
  </tbody>
</table>

<details>
<summary><strong>📦 点击展开全部 20+ 已集成模型、推理引擎与 API 视觉图卡</strong></summary>

<br>

![ManiMux 20+ 已集成模型与推理引擎目录](assets/manimux-models.png)

<sub>模型配方与部署文档：<a href="skills/manimux-inference/references/deployment/xpolicylab.md">XPolicyLab 部署配方</a>（可通过统一协议扩展至 <a href="https://github.com/Cuzyoung/XPolicyLab/blob/cb32f9f66a70acfe322e8477c8c345d11a354377/README.md">XPolicyLab 上游模型库</a>）· <a href="skills/manimux-inference/references/deployment/ora-yam.md">Ora (SGLang)</a> · <a href="skills/manimux-inference/references/deployment/starvla-offline.md">StarVLA</a> · <a href="skills/manimux-inference/references/deployment/smolvla-offline.md">LeRobot SmolVLA</a> · <a href="https://sii-liulab.github.io/manimux/guideline.html#support">支持目录与采样矩阵</a>。<code>*</code> 表示待完整工位标定的实验性硬件。</sub>

</details>

<details>
<summary><strong>📐 点击查看数据流架构与运行时契约</strong></summary>

<br>

ManiMux 将模型服务与机器人控制完全解耦：模型框架负责推理；ManiMux 负责观测/动作适配、`HELLO` 启动能力握手、时间轴调度、安全限幅与录制；RoboGUI 提供操作与打分工作台。

![ManiMux architecture](assets/architecture/manimux-architecture.gif)

- **启动能力握手：** 连接真机前自动校验后端声明的 `sampling_modes`（含 [Train-Time RTC 前缀修复](https://sii-liulab.github.io/manimux/guideline.html#train-time-rtc) 与去噪轨迹支持），不兼容配置直接拦截。
- **暂停与合成自检：** [AAC](https://sii-liulab.github.io/manimux/guideline.html#aac) 需使用 `inline` 解码；AAC、AutoHorizon、ACT 与 PAINT 暂停时会丢弃旧计划。运行 `python -m scripts.validation.retimed_rtc_probe` 可无硬件验证 Retimed RTC、Sigmoid 衔接与速度前馈。
- 参考：[扩展协议](skills/manimux-development/references/README.md) · [静态架构图](assets/architecture/manimux-architecture.png) · [算法组合规则](https://sii-liulab.github.io/manimux/guideline.html#optional-algorithm-composition)。

</details>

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

首次使用时，按[工位指南](skills/manimux-station-setup/references/station.md)填写私有的 `station.yaml`。用 `inspect --summary` 查看生效配置，去掉 `--summary` 可查看完整输出。准备手动启动时，在对应环境中给下方相机和本地模型命令加上 `--check` 做离线检查。停机时先停终端 4 的 Runtime。

```bash
# 仅在尚无工位文件时复制模板。检查前先填好本机绑定。
cp -n manimux/configs/local/yam_example.yaml manimux/configs/local/station.yaml
uv run manimux inspect --summary --config <experiment.yaml>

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

对于已验证的单份 XPolicyLab 或云端 API 配置，`up` 可通过 `tmux` 托管服务。启动前会自动检查环境，按 `Ctrl-C` 时先停 Runtime。仅需检查托管环境时可用 `doctor`。使用云端 API 时省略 `--policy-python`。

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

相关上游工作请另引：[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)、[Ora](https://github.com/amazon-far/Ora)、[RPent](https://github.com/RLinf/RPent)、[Fast-RUA](https://github.com/roboterax/Fast-RUA)、[StarVLA](https://github.com/starVLA/starVLA)、[PRM-as-a-Judge](https://github.com/YuyangLiu2003/PRM-as-a-Judge)。

</details>
