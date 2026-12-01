# Pangu 7B

本项目承载 Pangu 小模型的整网启动、固定样本精度及算子替换实验。A3、A5 的示例配置在 `configs/`；真实权重、运行环境、卡号和启动参数通过本机 `.local.yaml` 明确指定。

运行前按实际模型配置确认层数、dtype、量化方式和平台实现。示例采用 eager 模式用于建立初始基线；图模式作为独立变更对照。

实验按 `experiments/<id>/` 保存。`baselines/index.yaml` 只引用已接受的实验。目前尚未登记本框架在 A3/A5 的整网基线。

评测流程见根目录 `docs/evaluation.md`；AI 执行入口为 `fullnet-validate` skill。


## 权重来源

公开下载入口为 [openPangu Embedded 7B V1.1](https://huggingface.co/openpangu/openPangu-Embedded-7B-V1.1)。该配置为 `PanguEmbeddedForCausalLM`，34 层、hidden size 4096、32 个 Q 头与 8 个 KV 头，BF16 权重。模型与推理实现的版本一起保存到实验配置。

```bash
fullnet assets plan --model pangu-7b
fullnet assets verify-source --model pangu-7b
fullnet assets fetch --model pangu-7b
fullnet assets check --model pangu-7b
```

已有权重按架构、层数、维度、tokenizer 和发布版本核对后只读复用。随机小模型和其它 7B 架构分别建立模型项目。

## 思考模式与固定评测

Embedded 7B V1.1 默认使用慢思考。发布方提供的快思考控制方式是在用户输入末尾加入 `/no_think`；当前 tokenizer 模板没有读取 `thinking` 参数。准备本模型的固定评测数据时，在 Bash 中使用 `--user-suffix $'\n/no_think'`，把控制标记包含在输入 token 数内。服务器验证脚本已经填写这一参数。

原始 RULER 题目、答案、种子和输出预算保留，模型控制后缀单独记录到样本和生成说明。每次实验固定实际发送的输入；模板或控制方式改变后使用新实验，原数据继续保留。


## P/D 角色与前端适配

正式入口为 `models/pangu-7b/adapters/pd_entry.py`，实现位于安装包 `fullnet.pd_adapter`。它沿用角色启动、HTTP 就绪、前端转发、固定评测和外部清理的同一条流程。运行时路径、网卡、两端地址和端口通过 payload 明确填写；参考 `adapters/pd.payload.example.json`。这份 JSON 是角色任务输入，模型级实验配置仍由原来的计划入口生成。

队列的 `role_adapter` 指向正式入口，框架自动暂存同一薄入口供任务执行；`role_payload.runtime` 填写模型 Python、CANN 和代码目录，`expected_samples` 与冻结题集一致。broker 提供当前项目、任务目录和已选设备；适配器在加载模型前核对映射及任务身份。模型 Python 通过项目 `PYTHONPATH` 或安装包加载 `fullnet`。

`producer`、`consumer`、`front` 和 `finalize` 使用同一个适配器。子进程沿用完整 payload，模型加载、设备预检、P/D 请求匹配和进程清理保留在同一实现中。`finalize` 只核对清理凭据并刷新既有实验，不加载模型。

精度与性能使用同一次服务启动。已有设备采集通过 `fullnet profile inspect/export/verify/view` 恢复和查看；按新计划选择采集阶段，旧实验和原始记录保留。
