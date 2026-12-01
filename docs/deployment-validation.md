# 部署矩阵与验收

`scripts/ops/deployment_matrix.py` 负责生成、提交、刷新和审计部署矩阵；实际设备查询、容器任务和业务 tmux 由 `recover_framework.py` 的受控入口执行。矩阵计划只说明候选项，不能作为设备或模型通过证据。

## 单机提交

```bash
python -B scripts/ops/deployment_matrix.py --project . --task <task> --action plan
python -B scripts/ops/deployment_matrix.py --project . --task <task> --action status
python -B scripts/ops/deployment_matrix.py --project . --task <task> --action submit --case <case>
python -B scripts/ops/deployment_matrix.py --project . --task <task> --action refresh
```

A5 单机 case 使用受控 native runner。提交前只读核对权重、48 条冻结数据、参考配置、CANN、模型运行时、算子目录和实际加载路径；随后重新检查设备健康、空闲状态及物理到逻辑映射，再提交独立 tmux 任务。资源不足、配置不完整或上一任务未清理时停止提交。

设备选择是动态的：配置里的 `devices` 表示模型进程使用的 runtime/logical selector，不表示 `npu-smi` 的物理 board。可用卡必须先取得当前 host 的物理到 ACL user/runtime 映射，再同时满足健康、无本任务外的运行进程且不在保护列表；Slot ID、Chip Phy-ID、表格行号和 runtime ID 不能互相替代。这个 fresh gate 必须在启动前完成，不能用历史 mapping、旧 `device-post.txt` 或旧任务状态代替。换卡、换 host 或换平台不沿用旧卡结果；原生基线、固定评测、6 组性能和设备 profile 需要整组重测。

A2、A3、A5 的基础功能都使用独立 case：真实服务启动、短请求、冻结评测和 cleanup 必须分别成立。A2 不因 CLI 支持 `platform=a2` 就继承 A3/A5 的设备、映射、分数或性能结果；每个平台都要在自己的 runtime、权重、CANN 和 fresh gate 上重新验证。

盘古原生运行脚本统一使用 `--acceptance-config` 读取当前任务内的 YAML 或 JSON 配置。配置中的 `acceptance` 提供阶段和预检设置，实际路径按目标环境填写；运行脚本保留模型自己的固定样本、模板和负载。以 7B 功能验证为例：

```bash
python -B scripts/ops/run_pangu7b_matrix.py \
  --project "$PWD" --task <task> \
  --runtime-root <runtime> --model-python <model-python> \
  --weights <weights> --platform a5 \
  --device-index <runtime-id> --npu-id <board-id> \
  --dataset <fixed-48-samples> \
  --acceptance-config "$PWD/runs/<task>/config.yaml" \
  --quality-only
```

`validate_pangu7b.py` 和 `run_pangu92b.py` 使用同一个合同读取器。缺少设置时在准备与模型执行前报出具体缺项；CPU-only 的准备入口保留原职责。

## 公开 CLI 的测量与 P/D 入口

新实验先固定验收合同，再执行必做阶段。split 和 mixed 的真实 KV 检查均在固定评测前完成；性能和 profile 在评测满足前置条件后执行：

```bash
fullnet plan --config <config> --run <run>
fullnet run --model <model> --run <run>
fullnet status --model <model> --run <run>
```

`--profile`、`--performance` 和 `--pd-probe` 保留显式入口；完整计划会自动选择必做阶段。功能优先时在 plan 增加 `--quality-only`，将性能和 profile 明确延后。阶段结果见[实验阶段与验收](acceptance-contract.md)。完整计划的冻结配置必须包含合法的 `measurements` mapping。盘古代表合同的服务性能负载包括：

```yaml
measurements:
  requests: 32
  warmups: 2
  timeout_per_group: 21600
  deferred_stages: []
  workloads:
    - {input: 128, output: 128, concurrency: 1}
    - {input: 4096, output: 128, concurrency: 1}
    - {input: 15999, output: 128, concurrency: 1}
    - {input: 128, output: 1024, concurrency: 1}
    - {input: 4096, output: 1024, concurrency: 4}
    - {input: 128, output: 4096, concurrency: 4}
```

这 6 组 workload 中最大的 `input + output` 是 `15999 + 128 = 16127`，因此 service argv 的 `--max-model-len` 必须至少为 16127；当前 A2/A3/A5 Pangu 7B 示例使用 16384。任何新 workload 或上下文上限都必须逐组满足 `input + output <= max_model_len`。

`--profile` 推荐通过配置的 `env.VLLM_TORCH_PROFILER_DIR` 启用服务端 profiler。当前 CLI 也会把 service argv 中带非空值的 `--profiler-config <value>` / `--profiler-config=<value>` 作为前置存在性信号，但不会解析文件、JSON 字符串或目标 vLLM service 的参数语义；这两种 argv 拼写不能被当作真实 profiler 已启用的证据。使用该方式前必须用目标 service 的实际 `--help` 或源码确认支持的格式，并按目标接口传值。配置缺失、shape 非正整数或对应阶段仍在 `deferred_stages` 中时，CLI 会在启动模型前拒绝；修改后必须重新 `plan`，不能在已经冻结的 run 上静默补字段。`run_experiment` 会在服务启动前准备 profiler tools，callback 只负责评测通过后的 collector 调用。

`--pd-probe mixed` 只适用于同一个服务实例具备混合 P/D 证据的部署。`--pd-probe split` 只适用于已经启动 producer/consumer、KV-transfer connector、split front，并提供 `/metrics_snapshot` 和两侧 connector 日志的部署；普通单服务 argv 不是 split case。P/D 角色、拓扑、设备分组或服务入口变化时，另建 case 和 run。

### HIXL 通信配置与传输完成记录

使用 HIXL 的角色先检查设备健康与空闲状态，持有本任务设备锁，并通过 ACL 核对逻辑编号和物理设备。随后在选定的 CANN 环境中生成通信配置：

```bash
python -m fullnet.hixl_resources \
  --project <project> \
  --cann <cann-prefix> \
  --output <project>/runs/job/generated/hixlep \
  --physical-device <physical-device>
```

该命令从 CANN 运行时读取通信端点，结果保存在当前项目的 `runs` 目录。角色启动环境使用生成目录：

```text
HIXL_LOCAL_COMM_RES_ENABLE=1
HIXLP_ENDPOINT_PATH=<job>/generated/hixlep
```

模型启动前调用 `prepare_observer_environment(env, project, job)`，将返回环境传给模型进程，并由它的子进程继承；角色配置和评测前端保存同一套环境。记录机制在当前进程内接入通信方法，保留已安装源码和计算核。实际通信方法的源码结构与支持版本一致时才启用，否则启动失败并保存错误。

若启用多进程 Prometheus observer，应在 Python 导入 metrics 或 connector 之前把 `PROMETHEUS_MULTIPROC_DIR` 指向当前 job 的私有目录，例如 `<job>/private/prometheus-multiproc`；每个 job 使用独立目录，不复用其他 job 的计数文件。hook 回执只有出现 `stage=patched`、目标 `module` 和当前进程 `pid` 时，才说明实际 connector 已完成内存插桩；仅有 `installed` 不能作为命中证据。

P/D 验收按 `prefill_req_id`、`parts`、`ack_addr` 对应两端的传输完成计数，并检查同一请求期间的完整日志。接收端可能在传输失败后重新计算并返回 HTTP 200，因此验收同时要求真实传输完成、发送端确认，以及请求期间没有链路错误或重新计算。

### 模型前的 512B DataDist 通信门

HIXL endpoint 生成、设备健康/空闲、lease 和 ACL 映射均通过后，在加载模型前先运行 `fullnet.datadist_probe`。producer 和 consumer 分别使用自己的 job 输出目录；示例中的主机、端口、物理设备和 job 名都是占位符。

producer：

```bash
python -m fullnet.datadist_probe \
  --project <project> --role producer \
  --host <producer-host> --peer-host <consumer-host> \
  --http-port <producer-http-port> --kv-port <producer-kv-port> \
  --endpoint <project>/runs/<producer-job>/generated/hixlep/ub_endpoint_npu_<producer-physical>.json \
  --output <project>/runs/<producer-job>/communication-preflight.json \
  --case-id <case-id> --timeout 300
```

consumer：

```bash
python -m fullnet.datadist_probe \
  --project <project> --role consumer \
  --host <consumer-host> --peer-host <producer-host> \
  --http-port <producer-http-port> --kv-port <consumer-kv-port> \
  --endpoint <project>/runs/<consumer-job>/generated/hixlep/ub_endpoint_npu_<consumer-physical>.json \
  --output <project>/runs/<consumer-job>/communication-preflight.json \
  --case-id <case-id> --timeout 300
```

该门使用一层、128 个 `DT_FLOAT` 元素的真实 cache，严格校验 128 个值（512B），再断开 link、注销 cache 并确认 HTTP/KV 端口释放。只有两端都留下真实 `passed`、`ports_released=true` 及清理证据，才允许加载模型和进入完整请求/评测；它是通信前置门，不代表模型精度、性能或整网验收已通过。

## 多卡、多机和 P/D

跨机 case 使用 `scripts/ops/cross_host_case.py`。私有 manifest 固定模型、角色、主机、预期 rank/world、候选设备及 CPU 准备作业身份。候选进入设备阶段前，需要读取对应的 CPU prepare 回执、源码清单、运行环境与网络探测结果。

manifest 的 `scenario` 区分跨机 TP 和跨机 P/D。跨机 TP2 的两个 Worker 属于同一个 `world_size=2`，分别为 rank 0、rank 1。P/D 两端各用 TP1 时，每端都是自己的 `world_size=1、rank=0`。P/D 按角色管理资源，通过真实 KV 交接检查两端协作。

```bash
python -B scripts/ops/cross_host_case.py \
  --project "$PWD" --task <task> \
  --manifest "$PWD/runs/<task>/repair/CROSS_HOST_CASE.json" \
  --action validate
```

同一入口按阶段使用以下 action：

| Action | 用途 |
|---|---|
| `inventory` | 经现有 broker 查询 manifest 中的候选主机 |
| `select` | 读取任务内两次完整 inventory 和 CPU 准备证据，固定候选交集 |
| `submit` | 按角色提交；已有相同 request/job 时接回原任务 |
| `status` | 查询当前角色作业并保存完整回执 |
| `rank-evidence` | 汇聚各角色的真实 Ray actor 日志证据 |
| `requeue` | 核对资源失败、模型未开始和精确清理证据后回队列 |

`select` 默认读取任务 `repair/` 中的 `CROSS_HOST_FIRST_SCAN.json`、`CROSS_HOST_SECOND_SCAN.json`；`requeue` 默认读取 `CROSS_HOST_REQUEUE_EVIDENCE.json`。提交前生成当前角色的 `role-spec.json`，包含 case、model、role、host、request、job、`expected_ranks` 和 `expected_world`，随角色输入一起保存。控制端持续复用同一组请求与作业身份。

每个角色在实际所在主机的个人容器内调用单端收集入口：

```bash
python -B scripts/ops/cross_host_role.py \
  --project <project> --job-root <current-job-root> \
  --role <role> --host <registered-host> \
  --task-id <ray-task-id> --case-id <case> --model <model> \
  --request-id <request> --job <job> --stage <stage>
```

它从当前角色的 Ray session 读取 global rank/world 与模型加载完成记录，合并写入当前 job 的 `validation.json`，保留已有阶段。控制端通过完整 fleet 回执汇聚两端结果。日志中的开始加载、加载完成和实际 rank 分别解析，原始文件路径一并保留。

A5 单机 TP2、TP4、TP2DP2、TP1DP4 展开 Eager/Graph 与 MTP0/3；每个 case 使用独立实验。A3、multi-host TP/DP、same-host split PD、跨机 PD 和 mixed deployment 分开建 case。`fleet-inventory` 只收集登记主机的只读事实，不能解锁没有真实 adapter、权重/runtime、host role、设备映射和可执行配置的 case。

```bash
python -B scripts/ops/deployment_matrix.py --project . --task <task> --action fleet-inventory --case <case> --hosts <registered-host-1> <registered-host-2>
python -B scripts/ops/deployment_matrix.py --project . --task <task> --action fleet-status --case <case>
```

跨机网络、Ray 或 HTTP fixture 通过，只能证明相应基础设施或编排路径；没有权重、运行时、源码和真实设备执行，不写成 multi-host TP 或 P/D 通过。同机 PD 与专项 mixed 需要各自的角色启动、设备分组、服务交互和完整验收。

## 通过条件

单个 case 只有全部满足才记为 `passed`：

- 业务 job 真实退出码为 0，experiment execution 和 evaluation 状态通过；
- 冻结配置与 case 的 platform、TP/DP/PP、graph、MTP 一致，48 条样本均尝试、成功 48、失败/跳过/超时为 0，评分协议保持原样；
- 六组固定服务基准每组 `requests=32`、`warmups=2`，且每组请求完成；
- profile 索引存在正时长的 NPU/device kernel 事件或有效 kernel CSV，CPU trace 不通过；
- 任务结束后选中设备、服务端口和本任务 worker 均释放。

得分阈值未声明时记录得分和 `quality_status=not_specified`，不把 HTTP 请求全部返回写成质量达标。基础功能/协议结果、质量结果、性能结果和 cleanup 是四个独立边界：48 条请求成功只能说明当前评测协议完成；只有存在明确阈值且得分满足阈值时，质量才是 `passed`。指标缺失、设备占用、启动/评测失败、profile daemon 失败或清理未确认分别保留为 `incomplete`、`blocked_resource`、`failed` 等状态。

通信错误需要区分通信组初始化成功和第一个 TP AllReduce/AllGather 失败。首个 collective 失败时保留 rank、设备映射和原始日志，根因未确认前不归咎确定的 vendor bug。所有调试和恢复都禁止 NPU 带外 reset、驱动变更和公共环境修改。

`fullnet run` 返回退出码 0 只表示框架任务和评测协议完成，不能单独解释为质量通过或完整部署通过。`quality_status=not_specified` 必须原样保留；外部 CI、交付脚本和人工验收还要检查 `quality_status`、profile、performance、cleanup、设备释放和本任务退出状态。精度、服务性能、设备 profile 和资源清理分别验收；HTTP fixture 的编排结果不能替代真实模型或设备结果。结果查看使用 `fullnet status`、`fullnet report` 及实验目录中的原始状态和报告。
# P/D 选机与资产准备

跨机 P/D 的公共入口 `scripts/ops/cross_host_case.py` 在读取计划时检查
`preparation`，检查通过后才查询和提交设备作业。

先从最新服务器登记读取地址，核候选环境实际连接、运行栈及权重目录。
每个目录在其所在主机执行 `check_local_assets`，保存真实路径、主机、检查时间、
模型名称、发布版本、dtype、索引要求的分片数与实际分片数。共享权重按真实路径只读使用。
同一模型的已有资产验证通过后选择 `reuse_readonly`，不再下载或复制。

目的端确实缺少资产时才准备搬运：优先 `server_direct`，保存源端、目的端、
实测字节数、耗时、时间和成功状态。需要本机中转时选择 `workstation_relay`，
同时提供直连失败原因和明确的中转授权。不能把 SSH 查询失败写成无空卡，
也不能把文件存在或大小相同写成资产结构检查通过。数据复制按文件完成状态续接，
长传输使用普通进程和项目私有 tmux，等待过程不反复调用 AI。

每个 P/D 角色记录硬件 `family`、`device_model`、`connector`、
`connector_version` 和 `kv_layout`。本框架基础验证要求两端这些字段一致，
未知信息或 A2/A3 混用在启动前拦截。硬件合同通过后仍执行真实 KV 交接检查。
在兼容且运行栈和资产就绪的组合中，优先选择健康空闲卡多的环境；
提交前两次重新查询设备状态。

计划中的准备合同示例（两端分别提供资产记录与角色配置）：

```yaml
preparation:
  identity: {model: pangu-7b, revision: release-name, dtype: bf16}
  asset_inventory:
    - {host: 192.0.2.1, path: /project/assets/weights/pangu-7b, status: verified,
       model: pangu-7b, revision: release-name, dtype: bf16,
       checked_at: 1796000000, shards: 4, expected_shards: 4}
    - {host: 192.0.2.2, path: /project/assets/weights/pangu-7b, status: verified,
       model: pangu-7b, revision: release-name, dtype: bf16,
       checked_at: 1796000000, shards: 4, expected_shards: 4}
  roles:
    producer:
      asset_mode: reuse_readonly
      hardware: {family: a5, device_model: 950DT, connector: actual-connector,
                 connector_version: installed-version, kv_layout: actual-layout}
    consumer:
      asset_mode: reuse_readonly
      hardware: {family: a5, device_model: 950DT, connector: actual-connector,
                 connector_version: installed-version, kv_layout: actual-layout}
```

这些字段由现场检查填入，示例版本和路径需要替换为实际值。
新计划使用该合同，旧实验原件和结果保留。

## P/D 预检与服务端口

通信预检使用独立的 HTTP 和 KV 监听端口。正式 Prefill、Decode、代理和日志服务使用另一组端口。队列在提交设备任务前检查两组端口互不重叠，并将完整服务端口配置传给两端及评测前端；每端只检查本机需要监听的端口。

```yaml
ports:
  producer: 24001
  consumer: 24002
  proxy: 24003
  front: 24004
  log_mirror: 24005
  producer_kv: 24100
  consumer_kv: 24200
role_payload:
  preflight_ports:
    http: 24301
    producer_kv: 24400
    consumer_kv: 24500
```

模型加载前的设备检查可配置 `wait_seconds`。设备被占用时，普通程序保留查询记录并等待；最新的所选设备进程查询用于判断空闲状态。设备健康、映射或命令错误会直接报错。未配置等待时间时，检查立即返回结果。
