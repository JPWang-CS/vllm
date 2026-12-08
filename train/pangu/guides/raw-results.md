# 原始训练结果收集

训练、精度和采集结束后，使用本单元的离线脚本生成交付目录。脚本只读取本次任务的原件，不需要云存储配置、认证、网络、Docker 或额外 Python 包。整个 `train/pangu` 单元可随框架迁移。

## 一条命令

在框架仓根目录执行，替换为本次任务的真实路径：

```bash
python train/pangu/scripts/collect_results.py \
  --run-root /project/runs/train-example \
  --output-dir /project/runs/train-example/raw-delivery
```

部署副本中使用 `<任务>/framework/train/pangu/scripts/collect_results.py`。脚本与它的指导文件必须来自同一份单元，不搜索另一份同名脚本。输出必须是任务根下的新目录；已有目录拒绝覆盖，源文件保持不动。独立命令要求 `runtime/state.json` 已终态、`runtime/driver.exit` 已生成、`runtime/run.lock` 已释放。

固定流水线在 `cleanup` 后的 `archive` 阶段自动调用相同收集实现。内部收尾只允许持有本任务锁的同一进程，并要求训练、精度、采集、验证、清理全部通过，容器已退出。归档期间的流水线状态仍是 RUNNING，`files.json` 用 `collection_mode: pipeline_finalizer` 区别于已经退出的任务；它收集的是已经关闭的阶段文件，不包含正在写入的 archive 日志。

## 固定输出

```text
raw-delivery/
├─ profiling-original.tar.gz
├─ logs/
│  ├─ smoke20/                       无 profile 训练原日志及退出记录
│  ├─ profile/                       采集训练原日志及退出记录
│  ├─ precision/                     精度工具执行记录
│  ├─ environment/
│  ├─ deploy/
│  └─ cleanup/
├─ precision/
│  ├─ command.json
│  ├─ acceptance.json
│  └─ results/run_…/
│     ├─ precision_report.json
│     ├─ precision_report.md          官方已生成时保留
│     └─ logs/req2_…_run1.log、req2_…_run2.log
├─ config/
│  ├─ source/                        正式模型/训练/并行 YAML 的相对路径快照
│  ├─ source-manifest.json
│  ├─ train.before.yaml、train.after.yaml
│  ├─ smoke.json、profile.json
│  ├─ smoke/、profile/                有效参数、检查结果、正式 launch.sh 等
│  ├─ profile-manifest.json
│  ├─ profile-verification.json
│  ├─ collection-context.json         模型、并行、镜像等允许字段
│  ├─ environment-observed.json
│  └─ cleanup.json、results-verified.json
├─ environment.yaml
├─ README.md
└─ files.json
```

环境文件使用 YAML 1.2 兼容的 JSON 表示，不依赖第三方 YAML 库。实际观测值与运行声明分开保存；未知版本标为 unavailable，保留环境日志和版本文件原文作为依据，不把预期版本填成实测版本，不导出整份环境变量。

脚本只接收本地任务路径。原始 YAML、有效参数和日志按原内容保存；收集声明不包含存储地址或认证字段。数据、Tokenizer、镜像、checkpoint、编译缓存不复制到这批性能原件中。需要交付 checkpoint 时单独处理。

## 原始流水包

`profiling-original.tar.gz` 的顶层是本次官方原始 rank 目录，保留原名字与内部关系：

```text
rank_0_<原时间标签>/…_ascend_pt/
  profiler_info_0.json
  profiler_metadata.json
  FRAMEWORK/
  PROF_…/host/、device_…/
  ASCEND_PROFILER_OUTPUT/
    trace_view.json
    kernel_details.csv
    <其余全部官方导出文件>
  logs/
rank_1_<原时间标签>/…
```

`trace_view.json` 是可导入查看器的流水数据。包内包含每个目标 rank 的原始采集、官方导出、数据库和解析日志；不会只抽取 CSV，也不会删除零字节完成标记。目标 rank 和采样步来自当次配置、manifest、metadata、CSV 及既有 verifier 结果，不固定为八卡或 Step 6/7。完整性检查保留全部原文件；不强迫所有工具版本都产生同一套十五个导出文件。

## 状态与失败

- 退出码 0、`files.json.status=COMPLETE`：本次原件满足收集合同。数值结论仍读取官方精度报告，性能读取独立无 profile 训练日志。
- 退出码 2、`INCOMPLETE`：缺 rank、trace、配置、精度日志、环境记录，或源实验存在失败。已有原件和缺项清单保留，不能当完整成功交付。
- 非终态、锁未释放、路径越界、链接输入或覆盖已有目录：拒绝收集，不补写成功状态。校验期间发生异常时，已创建的输出保留 `collection-error.json`。

`files.json` 列出源相对路径、交付相对路径和字节数。压缩包内文件以 `profiling-original.tar.gz!/…` 标识；清单不列自身，不计算文件哈希。旧实验缺少的配置快照不能事后编造，按 INCOMPLETE 保留并明确记录。

新任务默认仅收集原始结果。需要分析时再显式调用 `analyze_profile.py` 或制作网页；独立收集命令不会执行训练、精度或 profiling，也不会启动查看服务。
