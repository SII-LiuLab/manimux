<div align="center">

<p>
  <a href="https://sii-liulab.github.io/manimux/tutorial.html">
    <img src="assets/manimux-teaser.png" alt="ManiMux · 点击打开 RoboGUI 交互教程" width="100%">
  </a>
</p>

<p>
  <a href="https://sii-liulab.github.io/manimux/"><strong>网站</strong></a> ·
  <a href="https://sii-liulab.github.io/manimux/tutorial.html"><strong>交互式教程</strong></a> ·
  <a href="#快速开始"><strong>快速开始</strong></a> ·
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

<a id="快速开始"></a>

## 🚀 快速开始

<a id="从-prompt-开始"></a>

> [!IMPORTANT]
> 任选一段，复制到 Coding Agents。服务由你启动，真机由你操作。
>
> **[Demo Run](https://sii-liulab.github.io/manimux/tutorial.html?mode=demo)** · 试跑一次，不打分
>
> ```text
> 优先用本地的 ManiMux 仓库，没有就克隆 https://github.com/SII-LiuLab/manimux
> 帮我准备一次不打分的真机 Demo。先配置并检查环境、工位和模型。
> 主动查找机械臂控制方式和相机视角，提出映射方案，和我确认映射及推理配置。
> 离线检查后，给我 Camera、Model、RoboGUI、Runtime 四条能独立复制的命令。
> 不要代我启动。告诉我如何用 Prepare Run 试跑。
> ```
>
> **[Experiment](https://sii-liulab.github.io/manimux/tutorial.html?mode=experiment)** · 正式实验，逐次评分
>
> ```text
> 优先用本地的 ManiMux 仓库，没有就克隆 https://github.com/SII-LiuLab/manimux
> 帮我准备正式真机实验。复用已有配置，补齐并检查环境、工位和模型。
> 和我确认缺失的配置、任务、对比方法、布局、重复次数和评分规则。
> 生成实验列表并离线检查，列出各任务和总试验次数，提醒我缺哪些参考图。
> 给我 Camera、Model、RoboGUI、Runtime 四条能独立复制的命令。
> 不要代我启动。告诉我如何用 Prepare Experiment 完成第一条评分。
> ```
>
> ### 开始之前，建议先熟悉 RoboGUI Console
>
> https://github.com/user-attachments/assets/260068ef-170c-4986-9042-08769c8e5cea
>
> 想自己试试？[点击这里](https://sii-liulab.github.io/manimux/tutorial.html)

<a id="动态"></a>

## 📰 动态

- **2026-12** — 新增 [**Ora**](skills/manimux-inference/references/deployment/ora-yam.md)（**SGLang** / **TRT-LLM** 服务）、[**Fast-RUA**](skills/manimux-inference/references/deployment/fast-rua-yam.md)（本地 **vLLM** 规划智能体）、[**WALL-OSS API**](skills/manimux-inference/references/deployment/wall-yam.md)、[**RealMan RM65-6FB**](manimux/embodiments/arm/realman/README.md)、自适应 Async/TrainRTC 执行步长，以及 **Flash UMI (`ReClock`)**（[Retimed RTC](https://sii-liulab.github.io/manimux/guideline.html#retimed-rtc) + [Sigmoid 衔接](https://sii-liulab.github.io/manimux/guideline.html#sigmoid-handoff) + [关节速度前馈补偿](https://sii-liulab.github.io/manimux/guideline.html#position-lead)）。
- **2026-11** — 集成 [**MolmoAct2**](skills/manimux-inference/references/deployment/molmoact2-yam.md)（CUDA Graph）、[**InternW0-Delta**](skills/manimux-inference/references/deployment/internw0-yam.md)、`VLASH`、双臂 [**Flexiv Rizon 4s + OmniGripper**](skills/manimux-inference/references/deployment/pi05-flexiv.md)、[**SmolVLA**](skills/manimux-inference/references/deployment/smolvla-offline.md) 与 [**LeRobotDataset v3** 导出](https://sii-liulab.github.io/manimux/guideline.html#lerobot-export)。
- **2026-10** — 新增 [**ChunkTrust AHS**](https://sii-liulab.github.io/manimux/guideline.html#chunktrust)、[**Poke-Aurora**](https://sii-liulab.github.io/manimux/guideline.html#poke-api) 与 [**Dream-1**](manimux/configs/experiments/example-yam-dream1/README.md) 云端 API、[**Franka FR3 + Robotiq**](https://sii-liulab.github.io/manimux/guideline.html#franka-deployment)，以及 [**RPent**](https://sii-liulab.github.io/manimux/guideline.html#agent-integrations) 智能体（支持本地 **vLLM** / **Fast-RUA**、Codex、Claude Code）。

---

**没有真机？** 告诉 Agent「帮我准备 `example-synthetic`，给我 RoboGUI 和 Runtime 两条命令，由我自己启动。」

<details>
<summary><strong>更多 Prompt · 查看试验计划、修改次数、准备真机部署</strong></summary>

- “离线查看 `example-synthetic`，每种方法计划做几次试验？”
- “把我的实验列表中 Serial 的每个布局改成 5 次，保留已有记录，告诉我计划总数。”
- “首次配置 YAM 和 π₀.₅，帮我查找 SDK、相机和权重，提出工位绑定方案，确认后离线检查。”

</details>

<a id="离线体验-robogui"></a>
<details>
<summary><strong>不用 Agent，手动启动合成实验</strong></summary>

安装 [uv](https://docs.astral.sh/uv/) 和 Python 3.11 或 3.12。在第一个终端运行

```bash
git clone https://github.com/SII-LiuLab/manimux.git
cd manimux
uv sync --locked --no-dev
uv run --locked --no-dev manimux-robogui --robot yam --host 127.0.0.1 --port 8086
```

在同一仓库目录下打开第二个终端，运行

```bash
uv run --locked --no-dev manimux run --config-list manimux/configs/lists/example-synthetic.yaml
```

打开 [RoboGUI](http://127.0.0.1:8086/)。合成示例没有相机，画面显示 **Waiting** 属于正常现象。在 **Trial setup** 里选 **Prepare Run**，再点 **Start rollout**，约 6 秒后会自动结束。想打分就先选布局，改用 **Prepare Experiment**。退出时先停 Runtime。

</details>

<a id="feature-matrix"></a>
<a id="全栈生态"></a>

## 🧩 全栈生态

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
        <a id="dream-1-hosted-inference"></a><a href="manimux/configs/experiments/example-yam-dream1/README.md" title="免本地显卡 30 Hz 双臂关节云端 API">Dream-1</a>&nbsp;·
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
- **暂停与合成自检：** [AAC](https://sii-liulab.github.io/manimux/guideline.html#aac) 需使用 `inline` 解码；AAC、AutoHorizon、ACT 与 PAINT 暂停时会丢弃旧计划。运行 `uv run python -m scripts.validation.retimed_rtc_probe` 可无硬件验证 Retimed RTC、Sigmoid 衔接与速度前馈。
- 参考：[扩展协议](skills/manimux-development/references/README.md) · [静态架构图](assets/architecture/manimux-architecture.png) · [算法组合规则](https://sii-liulab.github.io/manimux/guideline.html#optional-algorithm-composition)。

</details>

<a id="projects"></a>
<a id="使用-manimux-开展真机实验的项目"></a>

## 🤖 使用 ManiMux 开展真机实验的项目

<sub>基于 ManiMux 完成物理真机部署与评测的研究工作 · 如果你的论文或项目使用了 ManiMux 进行真机实验，欢迎提交 <a href="https://github.com/SII-LiuLab/manimux/pulls">PR</a> 或 <a href="https://github.com/SII-LiuLab/manimux/issues">Issue</a> 收录展示！</sub>

| 项目 / 论文 | 会议 / 状态 | 第一单位 | 核心方向 | 链接 |
| --- | --- | --- | --- | --- |
| **[Demo2Eval](https://sii-liulab.github.io/Demo2Eval/)**<br><sub>*From a Single Demonstration to Faithful Real-World Robot Policy Evaluation*</sub> | arXiv 2026 | 上海创智学院 (SII) | Real2Sim 真机策略代理评测 | [论文](https://arxiv.org/abs/2612.33436)&nbsp;·&nbsp;[项目](https://sii-liulab.github.io/Demo2Eval/) |
| **[SAP](https://github.com/Ericonaldo/SpatialAlignPolicy)**<br><sub>*Action-Free Spatial Supervision Boosts Hand-Eye Generalization*</sub> | arXiv 2026 | 上海创智学院 (SII) | 手眼与跨视角空间泛化策略 | [论文](https://arxiv.org/abs/2612.19323)&nbsp;·&nbsp;[项目](https://github.com/Ericonaldo/SpatialAlignPolicy) |
| **[HACo](https://opendrivelab.github.io/Haco-Page/)**<br><sub>*Learning Haptic Active Compliance for Force-Aware Dexterous Manipulation*</sub> | arXiv 2026 | 香港大学 (HKU) | 力控主动柔顺灵巧操作 | [论文](https://arxiv.org/abs/2609.36596)&nbsp;·&nbsp;[项目](https://opendrivelab.github.io/Haco-Page/) |

<a id="contributing"></a>
<details>
<summary><strong>💬 开发者微信群二维码与 BibTeX 引用</strong></summary>

[贡献指南](.github/CONTRIBUTING.md)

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
