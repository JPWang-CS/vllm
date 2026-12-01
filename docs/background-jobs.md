# 长任务与 AI 执行

模型下载、加载、评测和 profile 使用项目独立 tmux。AI 的一次 Bash 调用只负责提交；业务任务保存自己的退出码、原始日志和实验结果，因此工具超时或连接断开不会被误判为业务结束。

## 提交任务

先完成 `fullnet check` 和 `fullnet plan`，再在已加载目标运行时的个人容器中准备项目内任务配置。`argv` 使用参数列表，不把认证信息写入配置：

```json
{
  "argv": [
    "/absolute/project/envs/fullnet/bin/fullnet",
    "run", "--model", "pangu-7b", "--run", "a5-native-001"
  ]
}
```

使用仓库已有的提交入口：

```bash
python -B scripts/ops/submit_job.py \
  --project "$PWD" --task a5-native-001 \
  --config "$PWD/models/pangu-7b/configs/job.local.json" \
  --tmux "$(command -v tmux)"
```

提交器使用项目内 `.runtime/jobs.sock`，拒绝重复 task，并在任务目录保存：

| 文件 | 内容 |
|---|---|
| `job-config.json` | 本次冻结的命令参数 |
| `job-state.json` | 业务状态、进程和起止时间 |
| `job.log` | 业务标准输出与错误 |
| `job-exit.txt` | 业务命令的真实退出码 |
| `runner.log` | 监督器自身的错误 |

`submitted=true` 只表示任务已经提交。完成后读取 `job-exit.txt`、`job-state.json`、模型实验的 `results.json`、`validation.json` 和清理记录；AI 会话退出、控制器退出、业务退出和模型验收分别判断。

## 控制器、broker 与业务状态

控制 GLM 或提交工具负责发起受控请求，业务任务仍由独立 tmux 运行。控制器的终态必须同时看到真实退出码、子进程已退出、临时通道已清理和控制凭据未被持久化；中间状态文件、工具返回或一次心跳都不能作为完成信号。

broker heartbeat 只说明 broker 仍可报告状态，不说明模型服务、评测或 profile 正在运行。需要以 `job-state.json`、`job-exit.txt`、业务日志、实验状态、端口和设备查询共同判断。

新实验的 `acceptance.json` 汇总必做阶段及其证据。`execution_completed`、`quality_status` 和 `business_acceptance` 分别表示协议完成、评分结论和完整验收，具体含义见[实验阶段与验收](acceptance-contract.md)。旧实验继续展示原记录。

## 恢复与停止

恢复前先检查原任务状态、对应 tmux 会话、业务进程、端口和设备。不要重复提交仍在运行或状态未确认的 task；新尝试使用新的实验编号，保留已经冻结的配置和输入。

停止实验时，根据本次实验的 `process.json` 核对服务身份，先向本任务监督进程发送正常终止信号，再确认服务、worker、profile、端口和设备占用已经释放。宿主 `docker exec` 退出不等于容器内业务进程退出，也不等于设备清理完成。

只清理本任务的 tmux、锁、代理和临时运行资源，保留源码、配置、模型、日志和结果。遇到公共服务、他人进程、权限边界或 NPU reset 需求时停止并交回环境管理。
## 连续 P/D 队列

`scripts/ops/autonomous_pd.py` 在一个普通进程中完成等待、二次即时确认、
提交角色及观察模型启动。空卡窗口出现后继续执行，不以窗口出现作为成功退出条件。
该进程在控制端项目的私有 tmux 中运行；AI 只负责准备配置、处理首错和验收。

```bash
python -B scripts/ops/autonomous_pd.py \
  --project /path/to/vllm --task /path/to/vllm/runs/current-task \
  --driver /path/to/vllm/runs/current-task/repair/pd_driver.py \
  --identity current-pd-case --poll-seconds 30 --deadline-seconds 28800
```

任务内的 `Driver(project, task)` 适配现有 `CrossHostCase` 与 fleet：
`scan(missing_roles)` 查询新鲜容器状态和真实映射，`confirm(first, missing_roles)`
再次查询并返回仍可用的交集；`intent` 生成稳定请求身份，`adopt` 接回已有请求，
`submit` 使用 `CrossHostCase.submit_role` 并在实际提交前核设备门。
`observe` 返回绑定当前作业的 PID、模型日志和启动状态；排队回执不能算模型启动。
已经提交的角色不再要求其卡空闲，也不重复提交。

`continue_after_start` 必须接入正常的评测、profile、清理流程，返回具有真实进程身份的
后台续接回执，或阻塞等待正常流程完成后返回退出码与结果路径。缺少这项回执即失败，
不会退回到“等 AI 再提交下一步”。

状态保存在 `AUTONOMOUS_PD_STATE.json`，进程持有 OS 文件锁。
重启先接回已保存的 intent/request/job；设备竞争返回等待，未知业务错误保留首错并非零退出。
超时同样非零退出，不能写成成功。broker 由项目普通后台进程独立维护；
AI API 连接失败不应停止 broker 或已提交的服务器作业。

`scripts/ops/fleet_pd_driver.py` 提供现成的 fleet 适配器。任务目录中的
`repair/pd_driver.py` 只需导入它，不必为每次部署重写选卡、状态读取或提交逻辑：

```python
from scripts.ops.fleet_pd_driver import Driver
```

`PD_DRIVER_CONFIG.json` 保存本次模型入口与准备作业：

```json
{
  "role_script": "repair/model_role.py",
  "prepares": {"producer": "prepare-producer", "consumer": "prepare-consumer"},
  "input_prepare_job": "prepare-evaluation-inputs",
  "expected_samples": 48,
  "role_payload": {"_fullnet_device_wait_seconds": 43200},
  "evaluation_deadline_seconds": 28800
}
```

主机与模型身份取自当前 `CROSS_HOST_CASE.json`。适配器读取准备作业的完整终态，
在两次新鲜设备查询的交集中选择设备；首选卡被占用时，可以选择两次都空闲的另一张卡。
尚未得到远端创建回执的请求继续等待，已经提交的请求按原身份接回。

模型入口在 `validation.json` 发布作业、请求、主机、角色、真实模型 PID 与实际权重加载日志。
监督进程 PID 和提交回执不计作模型启动。评测入口以 `front` 模式执行，接收原始评测输入路径、
两端作业身份和模型证据，完成后发布 `result.json`。控制队列随后取消这两端的本任务作业并记录清理结果。
启动失败和超时同样调用适配器的 `on_failure`，保留业务首错及清理错误。

模型角色在持有本任务设备锁后、启动模型前完成资产、设备和模型导入检查。
检查通过后，将原始记录绑定到随后启动的模型 PID、进程创建时间、命令和所选设备。
独立评测进程通过 `run_experiment(..., pre_model_handoff=...)` 继续同一个冻结实验，
核对模型仍是原进程并复用启动前的记录。这样，设备空闲检查发生在模型占卡之前，
评测阶段也能确认正在使用的模型确实经过检查。已有 execution 的实验保持只读，按新实验恢复。

设备锁从角色启动持续到本次角色退出，正常结束和错误清理均释放锁。
它协调本框架内的任务；整卡的跨用户独占需要服务器调度平台提供。
`_fullnet_device_wait_seconds` 为文件准备完成后的设备等待上限，单位为秒，范围为 0–43200。
设为 0 沿用即时检查；正值允许作业在设备健康但忙时等待，`device-wait.json` 记录每次检查。
取消请求、等待超时、查询失败和设备健康异常均结束作业并释放本任务锁。

队列、broker 和服务器任务都是普通进程；AI 可以退出。运行这些进程的计算机和网络仍需保持可用，
服务器上的长任务由项目私有 tmux 保留。

### 失败后的清理与恢复

恢复时先检查当前 case 的全部原始 run 请求。清理范围包括仍在排队的请求，
也包括旧状态文件没有列出的已提交作业。取消操作持久保存原请求、主机和作业的绑定，
broker 在准备文件后和真正启动前再次核对；被取消的请求保持取消状态。
已有作业则等待运行管理进程、模型进程及其进程组退出，再允许下一批部署。
恢复命令会等待旧队列释放本任务锁，最长 900 秒；等待状态保存在
`AUTONOMOUS_PD_LOCK_WAIT.json`。旧队列完成清理后，新队列继续执行，
不需要 AI 重复提交。失败的评测入口和状态会保留归档，新一轮绑定新的模型作业。

```bash
python -B scripts/ops/autonomous_pd.py \
  --project /path/to/vllm --task /path/to/vllm/runs/current-task \
  --driver /path/to/vllm/runs/current-task/repair/pd_driver.py \
  --identity current-pd-case --recover-failed
```

在 `PD_DRIVER_CONFIG.json` 的 `ports` 中登记服务实际使用的端口。
适配器按 producer、consumer、前端三种角色传入各自的端口，runner 在模型启动前检查。
端口占用会留下 `port-preflight.json`，原有服务继续运行，由任务所有者判断如何处理。

普通程序负责等卡、检查模型启动、执行评测和清理。查看当前状态无需调用模型：
每条状态查询保留自己的请求编号，下一轮读取同一请求的结果，收到结果后再发新查询。

```bash
python -B scripts/ops/autonomous_pd.py \
  --project /path/to/vllm --task /path/to/vllm/runs/current-task --status
```

AI 只接收一次性提交或具体错误修复任务。项目本地 Claude Code 入口默认限制为
12 轮和 1 美元的 CLI 预算；可在明确任务范围内调整。AI 提交普通后台作业后结束，
不通过循环读取状态或 sleep 等待设备和评测。

Windows 上的 broker 为登记连接工具中的 SSH 子进程设置 `CREATE_NO_WINDOW`，
定时查询在后台完成。`capture_output=True` 只接收输出，仍需上述创建标志才能避免弹出终端。
该设置只作用于本项目 broker 进程，不修改共用 SSH 工具或用户的终端配置。

### 外部清理后的验收

跨机角色由控制队列停止时，评测结束后依次执行：角色清理、进程与端口核对、实验验收刷新。
`fleet_pd_driver.py` 支持在 `PD_DRIVER_CONFIG.json` 中设置 `finalize_mode: "finalize"`，
并用 `finalize_project_root` 指定实际生产端项目根目录。任务适配器实现同名模式，
通过已有 `fullnet.acceptance.verify_run` 刷新这次实验，不再启动模型或重做评测。

finalizer 使用独立、可续接的请求，`devices` 为空。输入包含原实验路径、评测请求身份、
两端角色身份和清理记录。适配器核对进程退出、所属任务和监听端口，保存清理前的验收记录，
写入对应实验的清理凭据，再调用验收接口。返回结果包含 `acceptance_refreshed: true`、
`model_started: false`、原实验路径和本次请求编号，控制队列逐项核对并保存
`AUTONOMOUS_FINALIZE_STATE.json`。

执行完成、质量评分和资源释放分别记录。原评测未设置 `minimum_score` 时保留实际分数及
`quality_status: "not_specified"`；补齐清理不会改变质量门槛，也不会把它改成质量通过。
