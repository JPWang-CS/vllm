# 正式训练采集与验收

## 从启动到产物

环境与数据核对 → 无 profile 短训练 → 固定模型配方和采样窗口 → launch.py 正式训练 → 各 rank 回调采集 → 官方导出 → 逐 rank 验证 → 热点与融合对照。

外部训练仓使用 launch.py。参数包括 --model、--device、--sequence-lens、--data-url、--tokenizer-model、--obs-save-path；实际版本以目标源码为准，训练 YAML 也会影响 profile 开关。数据目录和缓存、checkpoint、profile 及监控输出均核对实际落点。环境入口手动 source，仅在授权项目目录操作。启动前核对设备健康和占用，结束后只清理本任务资源。

训练回调位于 PanGu/training/callback/common_plugin/perf_profiling_callback.py。静态采样只在 profile_ranks 指定的 global rank 执行，默认 [0]。全卡采集显式填写全部目标 global rank，记录 host、global rank、local rank、设备编号及其映射。文件按 step/worker/rank 输出。

schedule 的实际采样窗口由 profiler metadata 和 trace 中的 `ProfilerStep#N` 决定。对当前静态配置，`skip_first=5、wait=0、warmup=1、active=2` 对应真实 StepId 6、7；不能用固定 `start+2..end+1` 代替证据。verify 同时读取训练日志的 1..20 iteration、exit 文件、metadata、真实 ProfilerStep 和 operator CSV。on_step_end 在 optimizer 阶段之后调用 prof.step。

首版使用静态无 stack。stack 路径额外延迟 active+5，且只在 DP 组 rank0 开启，与 global rank0 不同。CPU、record_shapes、memory、level、export_type 都核对有效配置；先完成 NPU kernel 采集，再按需要加 CPU 和 shapes。异步导出要等待完成后再验收。

## 结果清单

所有产物路径相对本次 run，保留原始 profile。一个目标 rank 一个条目；设备映射和 step 列表须来自训练日志及 profiler metadata，不根据文件名猜测。

```json
{
  "training_exit_code": 0,
  "completed_steps": 20,
  "training_log": "training.log",
  "training_exit": "train.exit",
  "metadata": {"schedule": {"skip_first": 5, "wait": 0, "warmup": 1, "active": 2, "repeat": 1}},
  "ranks": [{
    "host": "worker-a", "global_rank": 0, "local_rank": 0, "device": "0",
    "profile_steps": [6, 7],
    "trace": "rank0/trace_view.json", "operator_csv": "rank0/kernel_details.csv",
    "metadata": "rank0/profiler_info_0.json"
  }]
}
```

示例窗口以真实 metadata 为准，实际目标 rank 按配置补全。verify 拒绝缺 rank、重复 rank、训练日志缺步、exit 非 0、metadata 缺 rank_id、设备与 CSV Device_id 不一致、越界路径、空算子 CSV 和 CPU-only trace。设备分类使用真实 core/Task Type；`HcclLaunchAicpuKernel` 是启动编排，不归逻辑通信，不把任意 X 事件当计算。大 trace 会占内存，当前脚本一次加载单 rank JSON；GB 级原件使用官方导出的计算 CSV及独立流式审核，不强行重复加载。

## 分析和对照

每个 rank 保留独立时间轴和 host/device 信息。当前没有多机时钟校准，不能据此绘制全局重叠图。算子 kernel 的累计 duration 用于热点排序；区间并集用于计算或通信覆盖，两者都不直接等于 step 墙钟，多卡 duration 也不相加作为 step 时间。CPU、通信和 AICPU 分列。

设备 kernel timeline 展示计算、通信及空闲；算子内部 PipeTimeline 是另一种采集产物。训练看板保存每 rank 的流水入口、算子摘要、采样窗口及源文件。采集任务和无 profile 的正式性能任务分开，融合前后固定模型、shape、dtype、并行与输入。先检查 loss/梯度或任务数值，再比较性能。

## 失败恢复

先区分无原始采集、导出失败和清单遗漏。已有 PROF 原件优先在新副本中用匹配 SDK 的官方 Python CLI 恢复，检查父进程退出码之外的子进程错误和实际设备事件。缺 rank 或只有 CPU 事件时保留失败，修复采样或导出后重新核对，不因目录存在判成功。共享 SDK、驱动、权限和其他任务保持只读；禁止 NPU 带外复位。

历史减层配方使用 GQA+Engram、4 层 H512/FFN1536、TP4DP2、BF16/FSDP2，20 步是外部记录，不能代替本项目复现或 200B MoE/mHC 路径验收。
