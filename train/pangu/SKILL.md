---
name: pangu-training-profile
description: 通过固定 Python 流水线复现 PanGu 正式训练、官方精度、8卡 profile 和设备流水。
---

# PanGu 训练复现入口

默认使用 [固定流水线](guides/scripted-flow.md)。读取 `configs/pipeline.example.json`，由主 Agent 审核路径和镜像后部署本单元到 `<任务>/framework/train/pangu`。`recipe` 显式选择 `reduced_3b`、`full_3b` 或 `full_7bv6`；脚本构造训练参数，不接收额外 shell 或任意 launch_args。`full_7bv6` 保留官方 7BV6 4K/B2 YAML 的模型特性，固定覆盖合同为 S4096/TP4/DP2/GBS8；官方 YAML 原生 TP8/MBS4、无 recompute 只作为差异记录，不改源码 YAML。

镜像已经由环境管理加载且本任务明确复用时，可同时设置 `reuse_assets: true`、`reuse_loaded_image: true` 和 `image_manifest`。流水线仍逐项核对旧 receipt 的非镜像资产，并在 load 阶段通过 manifest 与 `docker image inspect` 核对 tag、架构、OS 和字节大小；不会只凭 tag 或历史 PASS 跳过镜像身份检查。此模式允许 `image_archive` 不存在，但它仍必须位于声明的资产清单中。

执行顺序由 `scripts/pipeline.py` 固定：资产 → 镜像加载 → 部署 → 环境 → 无 profile 训练 → 官方精度 → 全卡采集 → 验证 → 清理 → 原始结果收集。只使用本文件相邻单元中的 helper，不搜索、不回退另一份同名脚本。

产物使用 [原始结果收集](guides/raw-results.md) 的 `scripts/collect_results.py` 固定生成：完整 rank 目录压缩包、logs、precision、config、environment.yaml、README.md、files.json。该命令只依赖本地原件，不接存储服务；默认不生成分析 HTML。旧任务独立收集必须已经结束，当前活动任务不热更新脚本。缺项返回 INCOMPLETE，不手工挑文件或补写成功。

主 Agent 先实际验收，再让 GLM 调用审核后的固定 dispatcher。GLM 只读指导、调用这条命令和读取状态/日志，不编辑脚本、配置或训练参数，不自行组合 Docker/训练/精度命令。固定入口失败时保留首错并交回主 Agent；不得降低阈值、补手写训练循环或直接调用 torchrun/旧 binary。

`plan` 展示声明和正式入口，`submit` 在声明的项目私有 tmux 启动，重复提交不重复训练，`status` 返回阶段状态。失败重试由主 Agent 审核后显式 `--resume`；成功训练阶段必须重新核对原始日志/精度报告/profile 文件才可复用。进程退出 0 不代替阶段验收。

[端到端说明](guides/end-to-end.md)、[调用规则](guides/invocation.md)、[版本知识](guides/knowledge.md)用于理解内部正式命令及诊断，不授权 GLM 绕过固定入口。训练只通过原 `launch.py`，精度只通过 `tools.precision_align.precision_align`，profile 使用原训练回调；本单元只编排与读取结果。

精度命令由 `precision_training_argv` 固定构造：正式移除项中必须含 `train-samples`，保留 `train-iters=20`，防止官方精度工具追加样本数造成互斥或缩短测试。两份原始日志均须实际完成20步。

续跑 dispatcher 必须按控制批次记录一次性提交标记，后续调用只查状态。Profile 原始报告保留 VERIFIED_PROFILE，流水阶段统一为 PASS；不能手改历史状态通过归档门禁。
