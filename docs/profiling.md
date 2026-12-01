# 性能与设备流水分析

模型只启动一次。环境、权重、设备检查和服务就绪沿用部署流程；固定评测完成后，在同一个服务进程上开启采集、发送采样请求、停止采集，再导出设备数据。最后统一停止模型并验证资源释放。

## 同一次运行中选择阶段

`fullnet plan` 冻结阶段和负载，`fullnet run` 按计划执行。服务性能测试与设备 profile 独立选择。只采 profile、跳过性能测试时，在计划配置中填写：

```yaml
measurements:
  deferred_stages: [performance]
  profile_workload:
    input: 4096
    output: 128
    concurrency: 1
```

输入和输出预算须满足模型上下文限制，设备、rank 和采集目录按实际部署填写。不要使用 `quality-only` 代替这一选择：它会同时延后性能和 profile。

```bash
fullnet plan --config models/<model>/configs/<config>.yaml --run <run>
fullnet run --model <model> --run <run>
fullnet status --model <model> --run <run>
```

采集工具在模型启动前准备。框架用服务实际使用的 Python 和环境检查 SQLite、官方解析入口、输出目录和预期设备合同。固定评测的质量门槛沿用原合同；阶段未放行时报告具体原因。

## 设备采集与原始数据

服务端 profiler 覆盖实际模型 Worker。开始采集后发送固定采样负载，结束后停止采集。保存各 rank 的原始 `PROF_*`、实际命令、退出码和日志。

| 产物 | 内容 |
|---|---|
| `performance/profile-commands.json` | 采样命令、退出码和失败阶段 |
| `performance/profiler-tools.json` | 实际解析工具、Python 和环境准备结果 |
| `performance/profile-artifacts.json` | 设备事件与导出文件索引 |
| 原始 `PROF_*` | 设备采集原件 |
| 官方 kernel CSV、timeline JSON | 计算、通信和时间线的原始导出 |

逐 rank 核对 raw、CSV、timeline 的设备编号与正时长计算任务。通信、AICPU 和 Host 事件分别统计。仅有 CPU trace 的采集保留原件并记录缺少设备证据。

## 从已有数据继续

以下入口不启动模型，也不发起设备计算。安装后的 `fullnet` 包包含恢复实现；项目 Skill 使用同一个入口。

```bash
fullnet profile inspect /path/to/saved-capture --output /path/to/task/inspection.json
fullnet profile export --source /path/to/saved-capture \
  --output /path/to/task/recovered \
  --cann-root /path/to/selected-cann --python /path/to/model-python
fullnet profile verify /path/to/task/recovered \
  --expected-profs 2 --expected-devices 0 1 \
  --output /path/to/task/profile-verification.json
```

先检查已有数据：raw 存在但导出失败时，在新目录恢复；导出已经完成时，直接验收。官方 Python CLI 逐份执行 import、summary、timeline，保留父子进程错误和每个步骤的日志。`EXPORTED` 表示导出完成，`verify` 的 `PASS` 才表示预期 rank、设备和计算计数满足合同。

原始采集保持只读。更换解析环境后使用新的恢复目录，保留前次错误和中间产物。恢复完成后将新产物接入对应实验的 profile 索引。

## 查看真实时间线

```bash
fullnet profile view /path/to/msprof_trace.json \
  --output /path/to/task/timeline.html
```

HTML 离线打开，支持缩放、右键拖动和左键选区，显示选区时长与事件明细。大文件可用 `--start-us`、`--end-us` 指定原始时间范围，`--max-events` 控制页面承载量；页面记录实际覆盖范围及保留数量，原始文件继续保存。

设备 kernel timeline 展示算子与通信的实际区间；算子内部搬入、Vector、Cube 等流水需要对应的 PipeTimeline 采集。跨主机时间线分别保留原始时钟，只有共同时间依据成立时才分析跨机重叠。

## 原生与替换对照

固定模型、权重、输入、输出、并行布局、设备和采样条件，先确认替换命中和数值结果，再比较设备算子时间及端到端指标。报告同时保存样本数、失败数和显存使用。profile 用于解释时间分配，正式性能测试用于比较吞吐与延迟。
