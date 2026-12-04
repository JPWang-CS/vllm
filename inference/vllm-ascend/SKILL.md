---
name: vllm-ascend-inference-workflow
description: 在外部 vllm-ascend 环境启动模型并验证精度、性能和设备 profile。
---

# vllm-ascend 推理验证

读取 [README](README.md)。配置外部引擎、权重、输入和输出路径，使用目标版本实际 CLI。顺序为环境检查、短生成、固定评测、独立性能、设备采集和清理。记录参数、日志、响应、退出码及每 rank/device 原件。复制本目录可独立指导 AI，脚本使用外部引擎，不导入 Fullnet 私有模块。
