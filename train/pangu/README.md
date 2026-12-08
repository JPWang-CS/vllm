# PanGu 正式训练与性能采集

自动复现默认采用 [固定 Python 流水线](guides/scripted-flow.md)。GLM 只执行审核后的固定 dispatcher；以下 helper 命令用于解释内部流程和主 Agent 诊断。

原始结果通过 [固定收集命令](guides/raw-results.md) 生成。流水线在清理后自动收集；独立收集已结束的任务只需：

```bash
python train/pangu/scripts/collect_results.py --run-root /project/runs/train-example --output-dir /project/runs/train-example/raw-delivery
```

这条命令从框架仓根目录执行。输出包含完整原始 rank 压缩包、日志、官方精度结果、实际配置、环境和索引；收集本身不依赖远端存储，分析 HTML 按需要另行生成。

将本目录整体复制到目标项目，即可由 AI 读取 SKILL.md 开展工作。需要已有 PanGu 训练源码、其匹配 Python/PyTorch/torch_npu/CANN 环境、训练数据及 tokenizer。本目录脚本仅依赖 Python 3.10+ 标准库；它准备命令、检查结果，不实现训练引擎。

## 开始使用

1. 将 configs/profile.example.json 复制为项目私有配置，填写外部源码、环境、数据、输出位置和经过源码核对的 launch_args。
2. 按顺序使用 mode=environment、smoke、profile。先检查环境和正式 launch.py --help，再完成无 profile 短训练，最后采集。三种模式分别建立配置和输出目录。
3. 执行命令准备，检查 JSON 中 cwd、argv 和 schedule，再在目标环境运行真实 launch.py。prepare 返回 PREVIEW，不启动训练。生成 Bash 脚本会 source environment_entry，再使用指定 Python 调用外部训练仓 launch.py。

```bash
python scripts/training_profile.py prepare --config profile.local.json --script-output /project/runs/train-profile/launch.sh
bash /project/runs/train-profile/launch.sh
```

4. 保存完整训练日志、退出码、每个目标 rank 的原始 profile、官方导出的算子 CSV 与 trace。依据原始元数据填写 guides/profiling.md 中的清单，随后执行：

```bash
python scripts/training_profile.py verify --config profile.local.json --manifest /project/run/manifest.json --run /project/run
```

脚本返回 `VERIFIED_PROFILE` 表示已读取 exit 文件、训练日志 iteration、profiler metadata、真实 ProfilerStep、operator CSV 和设备事件，并完成 rank/device/step 绑定；smoke 模式返回 `VERIFIED_TRAINING_MANIFEST`，只验证无 profile 训练证据。

## 独立测试

在本目录执行：

```bash
python -m unittest discover -s tests -v
```

[采集流程与指标](guides/profiling.md)包含静态窗口、产物、失败处理和融合对照方法。

## 核对实际生效参数

从官方启动日志的 start cmd 或官方解析返回值提取 effective-args.json，记录原始来源，再执行：

```bash
python scripts/training_profile.py check-effective --config profile.local.json --effective-args /project/runs/train-profile/effective-args.json
```

此 JSON 来自实际官方解析，不能用声明配置替代。检查结果为核心步数和采样字段匹配；模型、路径及并行仍核对有效 YAML 与实际日志。

[调用规则](guides/invocation.md)说明配置分层和合并；[环境与安装](guides/environment.md)说明镜像、依赖和 tmux。

## 当前已验证状态

本目录已按同一套 PanGu 训练链路记录过 8×910B3 / CANN 9.2 / NNAL 9.2 / PyTorch 2.12 / `torch_npu` 2.12.0.post3 的 4 层 H512、FFN1536、S4096、TP4、DP2、GBS8、MB1、BF16、FSDP2、Engram layer 2、`use_mhc=False` 配方。无 profile 的 20 步运行是耗时基线；全 8 rank 的独立 profile 采集实际得到 `ProfilerStep` 6、7。它们是两个批次，不能合并成同一吞吐结果。

本次 profile 的 rank 选择不走 `--profile-ranks` 多值 CLI。将正式训练 YAML 配置为 `train_config.profile.ranks: all`，再由官方 `launch.py` 启动；`prepare` 会用 PyYAML 检查正式嵌套字段，也不会静默修改外部源码。脚本生成的环境入口先使用 `set -eo pipefail`，source CANN/NNAL 后才启用 `set -u`。

## 官方精度入口

精度自对齐使用外部训练仓实际提供的入口：

```bash
python -m tools.precision_align.precision_align \
  --baseline-cmd '<正式 launch.py argv>' \
  --feature-cmd '<同配置正式 launch.py argv>' \
  --parallel-types dp --skip-requirements 1,3 \
  --available-npus 8 --gbs-multi-dp 4 --steps 20
```

命令退出码不能单独代表通过；读取 report JSON 的 `requirement_2_self_align.status`，并检查 20 步的 loss/gradnorm hex 覆盖。该流程是训练确定性自对齐，不是下游任务质量验收。旧文档中的 `PanGu.utils.acc_compare` 不作为当前入口。

本配方的实际 20 步复跑保留正式 `--train-iters 20`，并通过 `--remove-arguments train-samples` 去除框架自动样本计数覆盖；不能把 steps 改成 40 冒充 20 步。

完整的镜像、OBS 资产登记、docker load、只读 driver 挂载、CANN/NNAL/Omni 手动 source、无 profile 基线、精度、全 rank profile、官方导出、清理和归档顺序见 [端到端流程](guides/end-to-end.md)。

固定流水线入口见 `scripts/pipeline.py` 和 `configs/pipeline.example.json`：

```bash
python scripts/pipeline.py plan --config flow.json --output "$TASK_ROOT/plan.json"
python scripts/pipeline.py submit --config flow.json
python scripts/pipeline.py status --config flow.json
```

`submit` 只调用项目私有 tmux dispatcher；重复调用不重复启动。实际 run 要求已经在 tmux 中执行，阶段命令和日志/exit/result 路径固化在 plan；launch 和 precision 在容器内 `/task` 执行，verify 与 collect 在宿主读取本任务实际导出。框架 snapshot 布局固定为 task 下的 `framework/train/pangu`，GLM 不得搜索或回退其他同名脚本。新任务默认不生成分析 HTML，旧任务的冻结副本不热更新。
