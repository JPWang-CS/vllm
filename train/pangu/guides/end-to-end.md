# PanGu 端到端复跑流程

本流程只管理资产、环境、官方命令、证据和清理；训练、精度工具和 profile 回调仍由外部 PanGu 仓提供。每次运行使用独立任务目录，命令、日志、退出码和产物不写入公共 CANN 或其他项目。

## 1. 镜像与任务目录

先登记实际镜像、manifest 和 OBS 文件，不把凭据写进仓库、脚本或日志。示例镜像为 `registry.example.invalid/pangu-train:a2-cann9.2.0-pta2.12-master-20261205`，实际项目应在私有配置中替换镜像地址；OBS 目录中的 `image.tar.gz`、`manifest.json`、`README.md` 只作为资产来源，下载通过本单元 obs_assets.py 调用华为 OBS SDK，认证由受控入口注入任务私有 FIFO。

```bash
mkdir -p "$TASK_DIR"/{logs,artifacts,tmp}
python scripts/obs_assets.py download-bundle \
  --spec "$TASK_DIR/assets.json" \
  --credentials-fifo "$TASK_DIR/.credentials.fifo" \
  --receipt "$TASK_DIR/artifacts/assets.receipt.json"
docker load --input "$TASK_DIR/artifacts/image.tar.gz"
```

`assets.json` 只包含对象列表，例如 `image.tar.gz`、`manifest.json`、`README.md` 的 `uri`、`output`、`expected_size`，不含认证。`obs_assets.py` 只调用已安装的华为 OBS SDK，不自己实现签名或 HTTP。凭据 JSON 通过项目私有 FIFO/file 读入内存后立即 unlink，禁止输出；endpoint 原样传给 SDK（已有 `http` 配置不擅自改为 `https`）。bundle 内逐项核对字节数、先写 `.part` 再原子 rename；任一目标或 `.part` 已存在时显式拒绝。认证由受控连接或主 Agent 注入，脚本不提供 shell 执行入口。

容器只读挂载项目源码、只读 driver/CANN 入口和登记的数据/tokenizer；可写的日志、cache、checkpoint、profile 输出映射到本任务目录。不要用 `docker` 中的 root 权限改公共软件环境。

标准部署由 [deploy_container.sh](../scripts/deploy_container.sh) 生成正式 Docker 命令，参数按登记主机和任务目录替换：

```bash
bash scripts/deploy_container.sh \
  --project-root "$PROJECT_ROOT" \
  --task-root "$TASK_DIR" \
  --image "$IMAGE" \
  --container-name "$CONTAINER_NAME"
```

该脚本包含 8 个 davinci、`davinci_manager`、`devmm_svm`、`hisi_hdc`、只读 driver/DCMI/`ascend_install.info`、`--shm-size=16g` 和 ulimit；源码以 `/work` 只读挂载，任务目录以独立 `/task` 读写挂载，避免在只读 `/work` 下创建虚拟子挂载，镜像中的正式源码位于 `/opt/pangu/master`。先在任务目录执行 `prepare --script-output "$TASK_ROOT/launch.sh"`，让生成脚本固化配置中的 `environment_entry` source 顺序；容器启动后执行 `docker exec "$CONTAINER_NAME" bash /task/launch.sh`，不使用省略的 source 占位，也不调用不存在的 runner.sh。

## 2. 环境与官方入口

进入容器后，先手动 source 与本机配套的 CANN、NNAL、Omni-ops 和项目 Python 环境，再保存路径与版本：

```bash
set -eo pipefail
source "$CANN_ENTRY"
source "$NNAL_ENTRY"
source "$PROJECT_ENV_ENTRY"
set -u
python -c 'import torch, torch_npu; print(torch.__version__); print(torch_npu.__version__)'
python launch.py --help
```

`environment_entry` 必须采用同样顺序。source 前不要启用 `set -u`，因为 NNAL/CANN 脚本可能读取尚未定义的环境变量。`launch.py --help` 只证明参数解析和导入正常，不代表设备或训练成功。

## 3. 无 profile 基线

使用正式模型 YAML、数据和 tokenizer，先运行 `training_profile.py prepare --config ...` 的 smoke 预览，再执行生成脚本。不要用自写训练循环或直接 torchrun 替代 launch.py。保存 `train.log`、`train.exit`、`effective-args.json` 和最终配置。当前参考配方为 4 层 H512、FFN1536、S4096、TP4、DP2、GBS8、MB1、BF16、FSDP2、Engram layer 2、`use_mhc=False`；实际运行仍以官方 effective args 为准。

## 4. 官方精度自对齐

按外部训练仓当前源码使用：

```bash
python -m tools.precision_align.precision_align \
  --baseline-cmd '<正式 launch.py argv>' \
  --feature-cmd '<同配置正式 launch.py argv>' \
  --parallel-types dp --skip-requirements 1,3 \
  --available-npus 8 --gbs-multi-dp 4 --steps 20
```

本命令用于确定性自对齐。读取 report JSON 的 `requirement_2_self_align.status`、每步 loss/gradnorm hex 覆盖和失败明细；进程退出 0 或 loss 下降都不能写成精度通过。下游任务质量另行验收，不能自造阈值替代官方合同。

本配方的正式 20 步命令必须显式保留 `--train-iters 20`，并把框架自动带入的样本计数通过 `--remove-arguments train-samples` 移除；不能把 `--steps` 改成 40 来“补偿” Req1 DP1 的样本数。Req2 DP2/TP4 仍按 GBS8 的 20 步执行，最终以官方 report JSON 和 20 步 hex 记录验收。

## 5. 全 rank profile

使用 `source_root` 中与 `launch_args` 完全对应的正式 train YAML；当前配方为：

```yaml
train_config:
  profile:
    ranks: all
```

例如 `--model 3B --sequence-lens 4K` 必须使用 `<source_root>/config/llm/3B/model_3B_seq_4K_train.yaml`；`prepare` 会验证路径相等并用 PyYAML 检查 `train_config.profile.ranks: all`，不接受 task 目录中未被正式 launch 解析的副本，也不传容易被 PanGu 启动器误处理的 `--profile-ranks "0 1 ..."`。profile 仍通过正式 `launch.py`，采样 schedule、数据、tokenizer、并行和输出都与基线合同一致；采集开销不作为吞吐基准。

完成后保留每个 rank 的 `profiler_info_<rank>.json`、`kernel_details.csv`、`step_trace_time.csv`、`trace_view.json`、`op_statistic.csv` 和原始压缩包。`verify` 只接受 metadata、真实 `ProfilerStep`、operator CSV 和 trace 都能绑定的结果；trace 顶层可以是 list，事件的绝对时间用 Decimal 处理。`HcclLaunchAicpuKernel` 归启动编排，不能直接算逻辑通信；`COMMUNICATION` 和真实 AI core/device 事件分开统计。rank 时钟未校准时只画 rank-local timeline。

需要分析时，导出后的独立解析入口为（不在默认收集阶段执行）：

```bash
python scripts/analyze_profile.py \
  --raw-root "$TASK_DIR/raw" \
  --summary-output "$TASK_DIR/profile-summary.json" \
  --timeline-html "$TASK_DIR/profile-timeline.html"
```

该入口只画真实 interval、rank-local 时钟和实际 StepId，不补前向/反向/层级阶段；输出路径完全由参数决定。

## 6. 导出、验收与归档

核对任务进程、设备计算进程、端口和私有 tmux，再按 [原始结果收集](raw-results.md) 保存日志、精度原件、实际 YAML、effective args、启动命令、环境与完整 rank 压缩包。收集脚本不连接存储服务，不默认生成 summary 或 HTML。只清理本任务的 worker、proxy、临时目录和锁；不做 NPU 带外 reset，不清理他人任务。

