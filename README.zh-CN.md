<div align="center">

<p><a href="https://sii-liulab.github.io/manimux/"><img src="assets/manimux-logo.png" alt="ManiMux" width="300"></a></p>

### 真实机器人实验。一套推理与部署 Harness。

面向真实世界操作的开源推理与实验管理框架。

**[网站](https://sii-liulab.github.io/manimux/)** · **[文档](https://sii-liulab.github.io/manimux/guideline.html)** · **[快速开始](#快速开始)** · **[离线 GUI](#离线体验-robogui)** · **[English](README.md)**

[![Python: 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-5C996B?style=flat&labelColor=45534B&logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-5C996B?style=flat&labelColor=45534B)](LICENSE)
[![Contributions welcome](https://img.shields.io/badge/Contributions-welcome-5C996B?style=flat&labelColor=45534B)](README.md#contributing)
[![GitHub stars](https://img.shields.io/github/stars/SII-LiuLab/manimux?style=flat&label=Stars&color=5C996B&labelColor=45534B&logo=github&logoColor=white)](https://github.com/SII-LiuLab/manimux/stargazers)

</div>

[![Dream-1 demo](assets/dream1-task-1440p30-lossless.webp)](https://sii-liulab.github.io/manimux/assets/dream1-task-1440p30.mp4)

**YAM 上的 Dream-1，经 RoboGUI 操作。** 同一工作区查看相机画面、机器人状态与预测动作块。

## 动态

- **2026-10-30** — 新增 [ChunkTrust AHS](https://sii-liulab.github.io/manimux/guideline.html#chunktrust)，自适应选择动作块执行步数，并为 RTC+AHS 加入后端能力检查（[PR #25](https://github.com/SII-LiuLab/manimux/pull/25)）。新增 [Poke-Aurora API 支持](https://sii-liulab.github.io/manimux/guideline.html#poke-api)及需完成标定的 YAM 示例，无需本地模型服务。

- **2026-10-22** — 支持 [Franka FR3 + Robotiq 夹爪](https://sii-liulab.github.io/manimux/guideline.html#franka-deployment) 与 [RPent agent](https://sii-liulab.github.io/manimux/guideline.html#agent-integrations)。

## 为什么选择 ManiMux

- **统一部署流程。** 用共享配置连接策略与工位，在 RoboGUI 中查看并控制实验。
- **把推理当作实验变量。** 对比串行、异步与模型侧采样策略，并保留配置与执行轨迹。
- **可回看的记录。** 轨迹、相机录像与任务定义的人工评分集中存放，便于回放与对比。

## 架构

ManiMux 位于策略服务与机器人硬件之间，负责观测/动作适配、调度、执行与实验记录。模型框架负责推理；RoboGUI 提供操作界面。

![ManiMux architecture](assets/architecture/manimux-architecture.gif)

[架构与扩展协议](skills/manimux-development/references/README.md) · [推理指南](https://sii-liulab.github.io/manimux/guideline.html#algorithms)

完整功能矩阵（本体 / 策略 / 推理）见 [英文 README](README.md#feature-matrix)。
其中包括 [Poke-Aurora API](https://sii-liulab.github.io/manimux/guideline.html#poke-api)（需完成工位标定）和 [ChunkTrust AHS](https://sii-liulab.github.io/manimux/guideline.html#chunktrust)：串行 AHS 需要支持 denoising trace 的后端；RTC+AHS 已集成运行时，但 RTC+trace 真实后端仍待验证。

[AAC](https://sii-liulab.github.io/manimux/guideline.html#aac) 在串行调度下也需要使用 `inline` 解码。AAC、AutoHorizon、ACT 和 PAINT 在暂停时会丢弃待执行计划，恢复后使用新观测重新推理。比较密集 IK 轨迹的执行时间时，请计入[到达首个目标前的插值子步](https://sii-liulab.github.io/manimux/guideline.html#meaning-of-chunk_policy_steps)。

启用 [Train-time RTC 前缀修复](https://sii-liulab.github.io/manimux/guideline.html#train-time-rtc) 时，ManiMux 会在启动握手阶段检查模型服务是否支持该选项。

[Retimed RTC](https://sii-liulab.github.io/manimux/guideline.html#retimed-rtc) 为多臂轨迹分配统一的播放时间，并支持断档恢复。完整动作块还可单独启用 [Sigmoid 衔接](https://sii-liulab.github.io/manimux/guideline.html#sigmoid-handoff)或[关节速度前馈补偿](https://sii-liulab.github.io/manimux/guideline.html#position-lead)。运行 `python -m scripts.validation.retimed_rtc_probe` 即可使用合成数据验证，无需连接机器人或模型服务。

## 快速开始

需要 **Python 3.11 或 3.12**，以及 [uv](https://docs.astral.sh/uv/)。

### 离线体验 RoboGUI

用合成数据启动操作界面——**无需机器人、相机或模型服务**。核心参数是 `--robot yam --demo`。

```bash
git clone https://github.com/SII-LiuLab/manimux.git
cd manimux
uv sync --dev
uv run manimux-robogui --robot yam --demo --host 127.0.0.1 --port 8086
```

浏览器打开 **http://127.0.0.1:8086**。

| 参数 | 含义 |
| --- | --- |
| `--robot yam` | 使用 YAM 的 RoboGUI 预设（也可选 `piper`、`aloha`、`franka_fr3_robotiq`；`--list-robots` 列出全部；`tianji` 需先安装厂商 SDK） |
| `--demo` | 用合成关节/相机数据驱动界面，不访问真实硬件 |
| `--host` / `--port` | 本地 Web UI 绑定地址 |

其他预设示例：

```bash
uv run manimux-robogui --robot piper --demo --host 127.0.0.1 --port 8087
uv run manimux-robogui --robot aloha --demo --host 127.0.0.1 --port 8088
```

### 离线跑通完整试验流程

[无硬件示例 study](manimux/configs/experiments/example-synthetic/README.md) 在此基础上加上 runtime：
用合成机器人和合成 policy，不需要 station 文件，也能完整走一遍 Prepare、Start、Finish、打分、
试验计数和录制。在两个终端分别运行（先停掉上面的 demo，二者都用 8086 端口）：

```bash
uv run manimux-robogui --robot yam --host 127.0.0.1 --port 8086
uv run manimux run --config-list manimux/configs/lists/example-synthetic.yaml
```

模型环境与 checkpoint 仅在真实机器人部署时需要。

RoboGUI 页面获得焦点时，可使用按钮文字后的[快捷键](https://sii-liulab.github.io/manimux/guideline.html#robogui-shortcuts)。
`P` 暂停；`F` 结束本轮，机器人可能继续回 Home，不是急停。

### 机械臂示例

[RealMan RM65-6FB](manimux/embodiments/arm/realman/README.md) 提供六轴状态读取和单次关节点位控制。
[使用指南](https://sii-liulab.github.io/manimux/guideline.html#realman-rm65-example)包含离线检查和只读工位示例。

### 第一次上真机前

真机命令都会读取一份私有工位文件，里面绑定 CAN/IP、相机序列号、服务地址和 checkpoint 根目录。按机器人从模板复制一次再填写（[工位指南](skills/manimux-station-setup/references/station.md)）：

```bash
cp manimux/configs/local/yam_example.yaml manimux/configs/local/station.yaml   # 已被 Git 忽略
git submodule update --init third_party/XPolicyLab   # 本机跑 XPolicyLab 模型（Pi05、DP 等）时需要
uv run manimux inspect --config <experiment.yaml>     # 只读：打印解析后的配置，不连硬件
```

### 真机一键启动全部服务

一次部署包含四个服务：**相机服务**、**模型服务**（Dream-1 等托管 API 无需本机模型服务）、**RoboGUI**，以及驱动机器人的 **runtime**。`manimux up` 会在各自的 tmux session 中全部拉起并占用当前终端。**Ctrl-C 会一并停止**（先停 runtime，再停其余服务）。

```bash
uv run manimux doctor --config <experiment.yaml> \
  --runtime-python envs/yam/.venv/bin/python --policy-python <model-env>/bin/python  # 只读检查
uv run manimux up --config <experiment.yaml> \
  --runtime-python envs/yam/.venv/bin/python --policy-python <model-env>/bin/python --open
# ... 在 RoboGUI 中操作（Prepare → Start → Finish）...
# Ctrl-C  -> 停止 runtime、模型、相机与 RoboGUI
```

- Dream-1 等托管 API：省略 `--policy-python`，并先在本终端导出 API key。
- 其他终端可执行：`uv run manimux status`、`uv run manimux attach --service runtime`（分离：Ctrl-B 再按 D）。

手动分终端启动、Franka、外部模型/相机等说明见 [英文 README](README.md#start-the-services-by-hand) 与 [managed deployment](https://sii-liulab.github.io/manimux/guideline.html#managed-deployment)。

**按目标选择入口：**

| 我想… | 从这里开始 |
| --- | --- |
| 在真机上部署模型 | [工位配置](https://sii-liulab.github.io/manimux/guideline.html#configuration) → [部署配方](https://sii-liulab.github.io/manimux/guideline.html#support) |
| 通过云 API 跑 Dream-1 | [Dream-1 on YAM](manimux/configs/experiments/example-yam-dream1/README.md) |
| 通过 XPolicyLab 跑 Pi05 | [Pi05 on YAM](manimux/configs/experiments/example-yam-pi05/README.md) |
| 用 agent + VLA 规划（RPent） | [Dream-1 rpent](manimux/configs/experiments/example-yam-dream1/put_bottles/rpent.yaml) · [Pi05 rpent](manimux/configs/experiments/example-yam-pi05/put_bottles/rpent.yaml) |
| 对比方法并评估 | [实验流程](https://sii-liulab.github.io/manimux/guideline.html#experiments) · [记录与回放](https://sii-liulab.github.io/manimux/guideline.html#records) |

可以将已完成的单关节组实验导出为 [LeRobotDataset v3](https://sii-liulab.github.io/manimux/guideline.html#lerobot-export)，并用独立模型环境运行 [SmolVLA 离线示例](https://sii-liulab.github.io/manimux/guideline.html#smolvla-worker)。

## 贡献与社区

欢迎贡献机器人/策略集成、推理策略、RoboGUI 与文档。请从 [贡献指南](.github/CONTRIBUTING.md) 开始；Agent 辅助开发可使用 [development skill](skills/manimux-development/SKILL.md)。

### 开发者微信群

加入 **ManiMux 开发者微信群**，讨论集成、实验与贡献。用微信扫描下方邀请二维码：

<p align="center">
  <img src="assets/community/wechat-developers-20261029.jpg" alt="ManiMux 开发者微信群邀请二维码" width="300">
</p>

邀请有效期至 **2026 年 11 月 5 日**。若已过期，请开 [GitHub issue](https://github.com/SII-LiuLab/manimux/issues) 索取新邀请。

## 引用

若 ManiMux 对你的研究有帮助，请引用本仓库（论文链接待发布）：

```bibtex
@misc{manimux2026,
  title = {{ManiMux}: An Open-Source Harness for Real-World Manipulation Inference and Experiment Management},
  year = {2026},
  howpublished = {GitHub repository},
  url = {https://github.com/SII-LiuLab/manimux}
}
```

相关组件请另引：[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)、[StarVLA](https://github.com/starVLA/starVLA)、[PRM-as-a-Judge](https://github.com/YuyangLiu2003/PRM-as-a-Judge)。

## 安全须知

ManiMux 会向真实机器人发送指令。它是按"现状"提供的研究软件，不附带任何担保（见 [LICENSE](LICENSE)），站点安全由使用者负责。每个新配置都先用 `execute: false` 并完成对应 runbook 中的只读检查；急停按钮放在手边；Prepare、Warmup、Start 前清空工作空间；机器人执行时不要离开。ManiMux 的指令边界和运动限制只能降低风险，不能替代机器人自身的安全功能。

## 许可证

ManiMux 采用 [MIT](LICENSE)。第三方框架、SDK 与资源保留各自许可证，见 [third-party notices](licenses/THIRD_PARTY_NOTICES.md)。模型权重和数据集不随 ManiMux 分发，遵循各自条款。
