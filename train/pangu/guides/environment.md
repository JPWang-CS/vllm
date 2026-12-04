# PanGu 训练环境、镜像与运行诊断

本指南只负责准备和确认 PanGu 训练所需的环境，不改写 PanGu 官方入口，不另写训练循环或 DataLoader。复制 `train/pangu` 到其他仓库后，只需替换机器、镜像、源码、数据和输出目录等外部配置即可使用。

## 1. 先区分三类环境

- **驱动与公共 CANN**：由机器或平台维护，业务只读使用。不要在业务任务中升级、覆盖、改权限或清理公共驱动、Toolkit、ops、NNAL 和公共算子目录。
- **私有镜像与 Python 环境**：用于固定本任务的用户态依赖。安装前先确认镜像、Python、架构、CANN 路径和安装器参数，确认目标目录属于当前项目或任务；不要因为已经 `source` 了某个环境，就假定安装器会写入该目录。
- **PanGu 源码与配方**：训练源码、官方配置、数据和输出按业务项目管理。环境文档只记录调用方法和验证顺序，不把某次机器、账户、IP、卡号或私人绝对路径写入通用配置。

版本不要凭经验硬定为 B3、某个 CANN 小版本或某个镜像标签。以当前硬件、驱动、CANN、Python、PyTorch、`torch_npu`、triton-ascend、MindIO、omni-ops 和 PanGu requirements 的实际兼容结果为准，并在任务记录中保存实际版本。

## 2. 官方依赖顺序

按下面顺序准备，并在每一步记录版本、来源、目标目录和命令结果：

1. **驱动和固件**：确认机器硬件与操作系统受支持。驱动属于公共基础设施时只检查，不在训练任务内安装或修改。
2. **CANN Toolkit、ops、NNAL**：先确认三者来自兼容的软件栈，再配置进程级环境。进入 NPU 业务进程前必须执行对应的 CANN/NNAL 环境脚本；不要把未 `source` 当成安装失败。
3. **omni-ops**：按当前配方和硬件选择训练或推理侧所需组件，构建前核对其 `build.sh` 的参数和 CANN 前缀；安装后确认自定义算子目录与 Python wheel 的实际落点。
4. **MindIO**：只有配方或训练流程需要时安装，并按该配方要求选择兼容版本；不因为“环境完整”而默认加入。
5. **PyTorch、`torch_npu`（及需要的 torchvision）**：按 PyTorch 与 `torch_npu` 的配套关系安装，先确认 Python、架构和 ABI，再安装 wheel。不能用“能够 `import torch`”代替配套关系检查。
6. **triton-ascend**：按当前 CANN、`torch_npu` 和 PanGu 配方选择兼容版本；安装后确认导入的模块来自当前私有环境。
7. **PanGu requirements**：最后按官方安装指南进入源码的 `PanGu/` 目录，用选定 Python 安装该目录的 `requirements.txt`。若依赖与前面已安装的软件冲突，先记录冲突和解析结果，不直接覆盖公共环境或猜测可用版本。

官方安装指南中的版本示例仅用于说明安装形态，用于展示安装方式。具体版本以当前硬件、驱动、CANN、配方和源码的兼容验证为准。

## 3. 镜像与安装记录

可重建镜像至少保存以下材料，材料放在当前任务目录，不写入公共环境：

```text
基础镜像名称与实际版本/摘要
Dockerfile
正式构建命令
requirements 文件路径及其来源提交/版本
构建日志和退出码
安装目标目录与环境激活方式
构建后实际导入路径和版本输出
```

Dockerfile 中应显式写出基础镜像、系统包、Python 环境、CANN/算子依赖的输入位置和 PanGu requirements 路径。构建命令成功只能说明镜像构建流程退出成功；必须再按本指南的导入和官方入口检查确认安装内容，不能凭镜像标签、文件存在或 `pip` 的单条成功输出宣称环境可用。

私有安装时先查看安装器支持的参数和默认目标，再显式指定项目私有路径。驱动和公共 CANN 只读复用；可修改的自定义算子、wheel、缓存和构建产物写入私有环境。不要把运行时搜索变量误当作安装位置参数。

## 4. 环境激活后的验证顺序

每次新 shell、容器或 tmux 会话都按相同顺序执行，并把实际输出保存到任务日志：

1. `source` 选定的 CANN、NNAL 和项目私有环境脚本。
2. 检查 `python`、`pip`、`torch`、`torch_npu`、triton-ascend、MindIO（若配方需要）的实际路径和版本；检查 CANN 相关环境变量的来源和加载顺序，确认没有混入其他项目的算子目录。
3. 在 PanGu 源码目录执行官方 `launch.py --help`。这一步只验证入口、依赖导入和参数解析，不代表设备可用或训练成功。
4. 先做**无 profile 短训练**：使用正式 `launch.py`、正式配置和最小但有效的步数/数据配置，确认训练入口、并行配置、数据路径和输出路径能够完成。不要用自写训练循环替代它。
5. 无 profile 短训练成功后，再做**静态 profile**：固定采样 rank、step 窗口和输出目录，保证总步数覆盖 `wait/warmup/active/repeat/skip_first` 的完整窗口；先确认无 profile 基线，再打开 profile，避免把采集失败误判成训练失败。

三类结果分开记录：

- `launch.py --help`：入口可调用；
- 无 profile 短训练：正式训练链路可运行；
- profile 训练：指定 rank、step 和产物完整，且原始导出、索引和报告均可核对。

任何一步失败都保留首个真实错误、命令、工作目录、退出码和环境身份，修复后回到原入口重跑，不用旁路脚本或旧产物冒充通过。

## 5. tmux 运行与断线恢复

长时间构建、安装、训练和 profile 必须放在当前项目的独立 tmux socket 和任务会话中。任务目录集中保存启动脚本、日志、退出码和状态文件；不要连接默认 socket，也不要清理不属于本任务的会话。

启动前先检查同名会话、任务 PID、退出码和输出目录：

1. 已在运行：只读取状态和日志，不重复启动。
2. 已退出：先读退出码和首错，再决定是否修复并从原入口重跑。
3. 状态不明：先恢复会话、检查父子进程和最后日志，确认没有残留任务后再启动。

SSH 或终端断开不等于任务结束。恢复时按“会话 → 日志 → 退出码 → 进程 → 产物”的顺序核对。任务完成或失败后，只清理本任务的 worker、proxy、socket、PID 和临时文件；保留源码、环境、模型和结果日志。

## 6. 首错诊断

诊断从最靠前的失败层开始，不把后续连锁错误当根因：

1. **命令/入口层**：工作目录、脚本路径、参数冲突、配置文件是否真的传给 `launch.py`。
2. **环境层**：`source` 是否在实际子进程生效，Python/so/wheel 的加载路径是否混用，CANN/NNAL/omni-ops 是否为同一兼容栈。
3. **资源层**：设备健康、空闲状态、权限、端口、磁盘和输出目录是否满足任务条件。
4. **训练层**：官方入口是否真正创建进程、初始化并行组、读取数据并进入目标 step。
5. **采集层**：profile 是否覆盖目标 rank/step，原始文件、导出文件和索引是否完整；空目录、旧文件或单个成功子进程都不能代表采集成功。

修复后必须回到发生问题的官方命令验证。若只完成了环境导入、`--help` 或 CPU 侧检查，报告中明确写成对应阶段通过，不能写成训练或 profile 已通过。

## 7. 复制到其他仓库的最小输入

复制本目录后，为每个任务提供以下外部配置即可：

- 机器和容器/镜像标识；
- CANN、Python 和私有环境的激活入口；
- PanGu 源码目录与官方配置入口；
- 数据、checkpoint、输出和日志目录；
- 模型配方、并行和训练覆盖参数；
- profile 的 rank、step 窗口和导出位置；
- 项目内 tmux socket、任务名和恢复策略。

这些值应写在任务自己的配置或运行记录中，不回填本指南，不包含账户、IP、认证信息或其他项目的私人绝对路径。

## 8. 可复用的任务执行模板

先在任务目录生成 launch.sh，再将下面内容保存为同目录 runner.sh。TASK_DIR 在提交前设置为本次任务的绝对路径并 export；不在脚本中保存认证信息。

```bash
#!/usr/bin/env bash
set -u
: "${TASK_DIR:?set task directory}"
set +e
bash "$TASK_DIR/launch.sh" > "$TASK_DIR/run.log" 2>&1
code=$?
printf '%s\n' "$code" > "$TASK_DIR/exit.txt"
exit "$code"
```

使用项目私有 socket 启动；相同任务已经存在时，先读状态，不重复提交。

```bash
export TASK_DIR=/project/runs/task
PROJECT_ROOT=/project
TASK=pangu-training
mkdir -p "$PROJECT_ROOT/.runtime"
tmux -S "$PROJECT_ROOT/.runtime/tmux.sock" has-session -t "$TASK"
# 上一条确认不存在，并已核对没有遗留训练进程后再执行：
tmux -S "$PROJECT_ROOT/.runtime/tmux.sock" new-session -d -s "$TASK" "bash '$TASK_DIR/runner.sh'"
tmux -S "$PROJECT_ROOT/.runtime/tmux.sock" capture-pane -pt "$TASK" -S -80
```

完成以 run.log 和 exit.txt 为准；tmux 会话消失而没有退出码时，检查本任务进程和日志，记录中断原因。模型/数据路径由调用配置提供，安装命令与构建命令始终回到外部仓对应版本正式文档。
