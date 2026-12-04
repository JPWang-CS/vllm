# vllm-ascend 推理工作流

本目录可整体复制，由 AI 读取 SKILL.md 使用外部引擎。运行依赖为 Ascend NPU，匹配 torch_npu/CANN 与 vLLM Ascend；评测数据和工具由任务显式提供。权重、Python 环境、引擎源码、授权设备、输入与输出目录都由使用者配置。

1. 在授权项目中核对实际引擎版本和 `vllm serve --help`，设置 tokenizer、并行和显存参数。启动前检查健康空闲设备。
2. 用实际环境的 `vllm serve <weights>` 启动服务，保存实际 argv 和环境来源；先发送一个真实生成请求。
3. 固定数据、模板、采样参数和评分标准，执行实际任务评测，保留逐条输入输出和评分。成功响应与精度达标分别记录。
4. 使用该版本 `vllm bench serve --help` 核对参数，记录并发、长度、请求数、TTFT、TPOT、吞吐和失败数。性能与 profile 独立运行。
5. 根据服务进程 profiler 配置及实际 `/start_profile`、`/stop_profile` 路由采集，逐 rank 核对正时长设备 kernel、设备映射和窗口。保留原件及官方导出，不把客户端 CPU 事件作为设备证据。
6. 根据首错修复授权项目内的问题；采集已有原件时优先离线恢复。结束后仅清理本任务的进程、设备和端口。

结果按模型/配方/实验保存，包含配置、环境来源、日志、请求响应、精度、性能与 profile 索引。多个设备各保留时间轴，跨机对齐须有时钟依据。

在 Fullnet Lab 中可继续使用原有 `fullnet plan/run/status/verify` 和 `.agents/skills/fullnet-*` 入口。它们是框架集成方式；独立使用本目录时，由外部引擎 CLI 和任务评测程序完成以上阶段。
