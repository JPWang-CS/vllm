# PanGu 正式训练与性能采集

将本目录整体复制到目标项目，即可由 AI 读取 SKILL.md 开展工作。需要已有 PanGu 训练源码、其匹配 Python/PyTorch/torch_npu/CANN 环境、训练数据及 tokenizer。本目录脚本仅依赖 Python 3.10+ 标准库；它准备命令、检查结果，不实现训练引擎。

## 开始使用

1. 将 configs/profile.example.json 复制为项目私有配置，填写外部源码、环境、数据、输出位置和经过源码核对的 launch_args。
2. 在实际训练 YAML 中设置采样 rank、静态采样窗口和输出位置，与配置声明逐项对照。先确认无 profile 的短训练能完成，再建立独立采集任务。
3. 执行命令准备，检查 JSON 中 cwd、argv 和 schedule，再在目标环境运行真实 launch.py。prepare 不启动训练。

```bash
python scripts/training_profile.py prepare --config profile.local.json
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
