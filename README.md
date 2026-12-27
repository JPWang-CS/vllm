# Fullnet Lab

Fullnet Lab 用于复现一次模型运行、核对算子替换是否生效，以及定位精度和性能变化。每次运行分别保存输入配置、命令、检查结果与报告。原生版本与候选版本使用独立的运行目录。

在 CPU 上可以先运行[两层解码器](models/mini-copy/README.md)。同一批 64 条提示，FP16 和四位权重各答对 63 条，答错的却是不同的题。实验会记录每一步的前两名、分差、缓存长度和算子调用次数。

排查单个算子的误差时，可以从[分组乘法与逐张量对照](docs/tensor-parity.md)开始。八行输入得到 2,048 个输出值和 64 个尺度字节。改动一个尺度，就能检查程序是否找到了受影响的行和通道组。接入其他模型时，按[外部算子接入](docs/operator-replacement.md)记录实际调用与回退。

[开始使用](#开始使用) · [工作流](#工作流) · [项目 Skills](#项目-skills) · [文档与安装](#文档与安装) · [修改记录](CHANGELOG.md)

## 开始使用

### 1. 获取项目

```bash
git clone https://github.com/JPWang-CS/vllm.git fullnet-lab
cd fullnet-lab
```

[安装说明](docs/from-zero.md)介绍框架环境、模型权重和数据准备。使用编程助手时，先让它读取 [AGENTS.md](AGENTS.md)，再按任务选择 [.agents/skills](.agents/skills/) 中的说明。

### 2. 选一个可复现的任务

| 已有条件 | 第一次运行 | 查看结果 |
|---|---|---|
| 只有 Python 环境 | 用[内置服务](#文档与安装)处理两条固定请求 | 检查队列、服务和评分流程，确认程序正常退出 |
| 有 xpu-kernels 源码与 CPU 版 PyTorch | [比较两种分组乘法](docs/tensor-parity.md) | 逐项核对输出和尺度，确认候选调用次数 |
| 另有 LearningLab 的训练快照 | [运行 MiniCopy 的五组逐词生成](models/mini-copy/README.md) | 检查算子替换和权重量化各自改变了哪些预测 |
| 有模型权重与可用设备 | [准备模型](docs/from-zero.md)，执行一次短生成，再按固定数据集评测 | 核对实际加载的权重、输出和评分 |
| 已有原生模型的实验结果 | [接入候选算子](docs/operator-replacement.md)，用相同输入做独立实验 | 查看调用记录、首个超差位置和整网时间线 |

### 3. 指定一次真实模型实验的范围

记录模型名称与版本、权重目录、目标主机和容器、可用设备、模型环境、输入数据与评分规则。下例可以作为给编程助手的任务说明。

```text
在指定容器的项目目录中运行已有模型，复用本项目的 Python 与 CANN 环境。
核对权重与可用设备后，先用一条短请求检查生成结果，再按已有数据集评测。
保留原生版本和候选版本各自的配置、输入与日志，使用相同生成参数和评分规则。
若输出不一致，先定位第一次出现差异的位置。精度符合要求后，再比较吞吐、延迟和设备时间线。
```

A2、A3、A5 分别核对运行时映射、设备健康、服务启动、短请求和固定评测。换平台或设备时建立新实验。每次运行的配置、固定输入、日志、输出与报告都在 `models/<model>/experiments/<run-id>/` 下。

## 工作流

![Fullnet Lab 部署与验证工作流](docs/assets/fullnet-workflow.png)

执行计划固定每个实验需要完成的阶段。以下命令依次创建计划、运行、查看状态和检查验收条件。将尖括号内的参数换为本次配置中的值。

```bash
fullnet plan --config <config> --run <run>
fullnet run --model <model> --run <run>
fullnet status --model <model> --run <run>
fullnet verify --model <model> --run <run>
```

计划包含预检、真实短生成、固定评测、性能、profile 和清理。P/D 配置还包含评测前的 KV 交接检查。`--profile`、`--performance` 与 `--pd-probe` 保留为显式入口，必做阶段由冻结计划决定。预检及测量配置缺失时先补齐配置，再创建计划。

先验证功能时使用 `fullnet plan --config <config> --run <run> --quality-only`，将性能与 profile 明确记为延后。阶段顺序、结果含义和恢复条件见[实验阶段与验收](docs/acceptance-contract.md)。

配置中的 `devices` 指进程能看到的逻辑设备。启动前，先在目标主机上把 `npu-smi` 的物理板卡编号映射到运行时的 ACL 设备编号，再确认这些设备健康、空闲且没有其他任务占用。

## 可以完成哪些工作

| 工作 | 执行内容 | 主要产物 |
|---|---|---|
| 模型部署 | 核对环境、获取或复用权重、配置服务、发送真实请求 | 启动配置、服务日志、请求响应 |
| 精度验证 | 固定输入、模板与生成参数，评分或进行数值对照 | 分项得分、失败样本、误差记录 |
| 性能分析 | 测量请求时延与吞吐，采集设备计算和通信记录 | 性能摘要、设备 trace、瓶颈分析 |
| 算子替换 | 加载独立算子产物，在模型调用点接入并与原生对照 | 加载与命中记录、精度及性能对比 |
| 调试与优化 | 根据首错定位问题，修改后复测，记录模型收益 | 修复说明、复现步骤、对照报告 |

外部算子可以来自独立算子库、Ascend C 工程或其他扩展项目。算子仓负责构建产物，Fullnet Lab 负责模型接入与整网验证，具体接入方式见 [外部算子接入](docs/operator-replacement.md)。

模型、配置、变更、基线和实验按[模型与实验目录规范](docs/repository-layout.md)组织。新增模型先建立 `models/<model>/model.yaml` 和 `README.md`；新增部署继续使用原模型目录，实验写入该模型的 `experiments/<run-id>/`。

## 项目 Skills

AI 按任务读取对应 Skill，也可以沿部署、验证、分析和优化的顺序连续执行。

| Skill | 适用任务 |
|---|---|
| [fullnet-validate](.agents/skills/fullnet-validate/SKILL.md) | 环境检查、模型启动与精度验证 |
| [fullnet-profile](.agents/skills/fullnet-profile/SKILL.md) | 整网与设备性能采集 |
| [fullnet-debug](.agents/skills/fullnet-debug/SKILL.md) | 定位启动、执行、通信和数值问题 |
| [fullnet-replace](.agents/skills/fullnet-replace/SKILL.md) | 接入外部算子并建立原生对照 |
| [fullnet-optimize](.agents/skills/fullnet-optimize/SKILL.md) | 根据整网热点设计并验证优化 |

## 文档与安装

Python 3.10 或更新版本。在项目中创建框架环境：

```bash
python3 scripts/bootstrap.py --extras download,evaluation
source envs/fullnet/bin/activate
fullnet doctor
```

框架环境负责配置、任务管理与结果分析；模型计算使用运行配置中指定的推理环境。安装脚本支持缺少系统 pip 的 Python，离线安装与已有模型环境的使用方法见 [安装说明](docs/from-zero.md)。

以下示例在本机 18329 端口启动固定响应的 HTTP 服务，检查启动、请求、评分与清理。请在仓库根目录和已激活的框架环境中运行。

```bash
export FULLNET_PYTHON="$(command -v python)"
run="workflow-$(date +%Y%m%d-%H%M%S)-$$"
fullnet check --config examples/offline/config.yaml
fullnet plan --config examples/offline/config.yaml --run "$run" --quality-only
fullnet run --model workflow-fixture --run "$run"
fullnet report --model workflow-fixture --run "$run"
```

需要保留后台任务或恢复此前的运行时，见[长任务与 AI 执行](docs/background-jobs.md)。

`fullnet run` 的退出码 0 表示框架任务和评测协议完成。评分阈值为 `null` 时保留 `quality_status=not_specified`。外部 CI 使用 `fullnet verify` 检查完整验收，只有必做阶段齐全且满足质量等要求时才返回 0。

## 使用文档

| 想了解的内容 | 文档 |
|---|---|
| 安装框架、准备模型与数据 | [从零准备环境与模型](docs/from-zero.md) |
| 设置输入、评分与数值比较 | [运行与评测](docs/evaluation.md) |
| 比较模型中间结果、定位首个差异 | [逐张量对照](docs/tensor-parity.md) |
| 保存长任务并在断线后恢复 | [长任务与 AI 执行](docs/background-jobs.md) |
| 接入 wheel、OPP 包或动态库 | [外部算子接入](docs/operator-replacement.md) |
| 组织性能采样与设备分析 | [性能分析](docs/profiling.md) |
| 查看模型配置与适配入口 | [模型目录](models/) |
| 模型、配置和实验目录规范 | [模型与实验目录规范](docs/repository-layout.md) |
| 部署矩阵与完整验收条件 | [部署验证](docs/deployment-validation.md) |
| 固定必做阶段、质量与完整验收 | [实验阶段与验收](docs/acceptance-contract.md) |
| 按阶段定位失败 | [调试方法](docs/debugging.md) |

## 训练与推理能力目录

| 执行框架 | 入口 | 用途 |
|---|---|---|
| PanGu 训练 | [train/pangu](train/pangu/README.md) | 正式训练、逐 rank 算子明细和设备流水 |
| vLLM Ascend 推理 | [inference/vllm-ascend](inference/vllm-ascend/README.md) | NPU 部署、精度及设备性能采集 |
| vLLM 推理 | [inference/vllm](inference/vllm/README.md) | GPU 部署、精度及设备性能采集 |

每个目录均有 SKILL.md，可整体复制到其他项目并配置外部运行环境。模型大小、减层与并行配方继续放在 models/，已有推理 CLI 和实验记录继续沿用。训练采集直接使用训练回调，推理使用服务采集接口。

## 开发检查

在仓库根目录使用已安装 test 依赖的 Python 执行 `python -m pytest`。可迁移训练单元的测试另在 `train/pangu` 执行 `python -m unittest discover -s tests -v`。

## License

[Apache License 2.0](LICENSE)
