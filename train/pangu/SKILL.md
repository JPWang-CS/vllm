---
name: pangu-training-profile
description: 使用外部 PanGu 训练仓启动正式训练，逐 rank 采集算子明细和设备流水并核对采样步数。
---

# PanGu 训练采集

先读 [使用说明](README.md) 和 [采集与验收](guides/profiling.md)。填写 configs/profile.example.json 的本地副本，核对外部 launch.py 和实际训练 YAML。先执行 prepare，再检查有效配置、授权设备、输出位置与实际环境。使用已审核 argv 在授权环境启动，保存日志和退出码；长任务使用项目私有 tmux。

模型配方属于模型目录，执行能力属于本目录。训练成功后，逐 rank 对照 profiler metadata、训练日志、step 和设备，填写结果清单并运行 verify。verify 只验证清单及设备事件，最终验收还要核对原始 rank/device/step 绑定。按 guides/profiling.md 完成报告。复制本目录后可独立使用，无需 Fullnet Python 包。

先读 [调用规则](guides/invocation.md) 和 [环境安装](guides/environment.md)。按 environment → smoke → profile 分别准备；生成脚本 source 所选环境后执行官方入口。正式启动日志中的最终参数通过 check-effective 核对，声明值不代替生效证据。
