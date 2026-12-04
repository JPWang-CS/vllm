# PanGu 正式训练与性能采集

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

脚本返回 VERIFIED_MANIFEST 表示文件、清单和设备事件检查通过。最终训练验收还要对照日志核实训练步数及 rank/device/step 绑定。当前未接入设备执行结果，示例没有实测成绩。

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
