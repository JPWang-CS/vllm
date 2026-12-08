# 固定训练流水线

该入口支持三个受约束配方：`reduced_3b` 是 4 层、H512、FFN1536、S4096、TP4/DP2、GBS8/MB1、BF16、FSDP2、Engram layer 2；`full_3b` 保留正式 3B 的 28 层、H2048、FFN9216、16 个 Q 头、4 个 KV 组和 128 通道，使用 TP4/DP2、GBS8/MB1、BF16，关闭 FSDP2，不启用 Engram/mHC，并保留正式 full recompute、distributed optimizer 和 overlap 配置；`full_7bv6` 使用官方 7BV6 4K/B2 YAML 的 28 层、H4096、FFN16384、32 头/8 组 GQA、conv+attn+ffn、SWA、sink、groupnorm、gate 和 MTP2。`full_7bv6` 的可控覆盖合同为 S4096/TP4/DP2/GBS8/MB1；官方 YAML 原生 TP8/MBS4 且无 recompute，差异必须记录在 recipe 和 collection context，不能把它写成官方 TP8 基线。三个配方都固定训练 20 步。

任务声明用 `"recipe": "reduced_3b"`、`"recipe": "full_3b"` 或 `"recipe": "full_7bv6"` 选择配方。完整 3B 的参数记录见 `configs/pangu-full3b-8card-20261207.recipe.json`，7BV6 记录见 `configs/pangu-7bv6-8card-20261207.recipe.json`。流水线会检查 PanGu 打印出的 effective args：完整 3B 不能出现 Engram 或 FSDP2，必须保留 `--fix-release-input-after-recompute`；7BV6 不添加 recompute、Engram 或 mHC 覆盖，并保留官方 YAML 的 distributed optimizer/overlap；减层配方继续使用已验证的 Engram/FSDP2 合同。

三个配方使用与现有预处理数据配套的 SophonTokenizerFast（149600 项，EOS=148900），通过官方 `--remove-arguments tokenizer-not-use-fast` 选择；7BV6 模型的 padded vocabulary 仍为 153376。环境阶段实际加载 tokenizer 并记录类型、词表和特殊 ID；不得把旧153376 SentencePiece分词资产混进该数据目录。

## 部署与声明

主 Agent 将整个 `train/pangu` 单元部署为 `<任务>/framework/train/pangu`。任务位于已登记项目的 `runs` 下，声明中的数据和 tokenizer 均位于同一个项目。源码随镜像位于 `/opt/pangu/master`；项目只读映射到 `/work`，任务读写映射到 `/task`。

使用 `configs/pipeline.example.json` 填写项目、任务、镜像 tag、OBS 资产清单与 receipt、数据前缀、tokenizer、独立端口、已登记 tmux binary/socket/session。没有任意 shell、自由训练参数和源仓搜索字段；未声明字段直接拒绝。Python 要求 3.9 或以上，下载还需要现有华为 OBS SDK。

资产清单包含镜像、manifest、README 三个 OBS 对象，每项有 uri/output/expected_size。认证仅通过任务内私有 FIFO 注入；脚本不读取认证配置，不打印凭据。首次运行设置 `reuse_assets=false`；明确复用时设为 true，脚本仍检查实际文件、字节数和原下载 receipt，不能只凭状态跳过。复用已加载镜像时额外设置 `reuse_loaded_image=true` 和 `image_manifest`；镜像文件可缺失，但 load 阶段必须实际 inspect 并与 manifest 的 tag、架构、OS、字节大小及来源字段对齐。

## 正式命令

```bash
python3 <任务>/framework/train/pangu/scripts/pipeline.py plan \
  --config <任务>/flow.json --output <任务>/plan.json
python3 <任务>/framework/train/pangu/scripts/pipeline.py submit --config <任务>/flow.json
python3 <任务>/framework/train/pangu/scripts/pipeline.py status --config <任务>/flow.json
```

`submit` 启动项目私有 tmux；相同任务已运行时返回状态，已完成时不会再训练。`run` 只允许从声明的 tmux 内部执行。主 Agent 给 GLM 的 dispatcher 固定调用 `submit --config`；GLM 不拼接参数、不改 flow、不另写 shell。

## 阶段及验收

| 阶段 | 执行与检查 |
|---|---|
| asset / load | OBS SDK 下载与三文件 receipt；Docker 正式加载镜像 |
| deploy | 核对 8 卡健康空闲，使用本单元部署脚本；已存在的非本任务容器拒绝操作 |
| environment | 固定顺序加载 CANN、NNAL、Omni，记录实际版本、设备查询和 Python 包路径；保存正式模型/训练/并行 YAML 快照，在私有镜像层设置 profile.ranks=all 并保存修改前后文件 |
| smoke20 | prepare 生成原 launch.py 命令；必须有第 1–20 步，核对真实 start cmd 参数，排除首步取 2–20 步耗时中位数计算 tokens/s |
| precision | 原 precision_align 只调用一次，由其跑 Req2 两次 20 步；官方 report PASS 且两份 raw log 的 loss/gradnorm hex 逐步相同 |
| profile | 同配方重新启动，Level1、CPU+NPU、shape/memory；无 stack/dynamic；采集开销独立于训练基线 |
| verify | 训练日志、真实退出文件、profiler metadata、trace、CSV 对齐，必须 rank 0–7 和真实 StepId 6、7 |
| cleanup | 停止并核对本任务容器与设备状态 |
| archive | 调用本单元 collect_results.py，在新的 raw-delivery 目录保存完整原始 rank 压缩包、日志、精度原件、配置、环境与索引；不默认分析或制作 HTML |

训练与精度在容器内执行；资产、Docker、tmux、原始导出验证及结果收集由宿主编排。所有训练计算仍由原仓实现，框架不实现训练循环。收集命令本身只读取本地原件，不依赖资产下载或上传服务；详见 [原始结果收集](raw-results.md)。

## 记录与失败恢复

每阶段记录 `logs/<阶段>/<尝试编号>.log/.exit/.result.json`，result 包含实际 argv、cwd 和命令返回值。状态在 `runtime/state.json`，最终退出码在 `runtime/driver.exit`；原始交付目录位置由 archive 阶段 result 的 delivery 字段记录。原训练进程返回值和阶段验证结果分别保存，不能混淆。

失败立即停止后续阶段，并在 finally 清理本任务容器。保留首错和全部尝试，不自动更换模型、版本、阈值或目标。主 Agent 修正并审核后，才显式 `submit --resume --config ...`。训练阶段复用前重读实际原始材料；失败阶段重跑前将旧输出移至 attempts，防止混用旧报告。部署、环境等运行条件重新执行。

性能数字只取无 profile 基线；精度结论是官方训练自对齐，不代表下游任务质量。交付目录内的 `config/results-verified.json` 汇总训练、精度、profile 和清理结果；`files.json` 单独记录原件是否收集完整。

## 按需分析流水

下面的网页分析在用户需要时单独运行，不属于默认训练与收集阶段。原始流水位于各 rank 的 ASCEND_PROFILER_OUTPUT/trace_view.json。

`artifacts/profile-timeline.html` 是可离线打开的交互网页。按卡号与训练步切换；滚轮或放大/缩小按钮改变时间范围，右键拖动平移，双击事件聚焦。左键拖选只测量并保留选框，不自动缩放；清除选区单独操作。时间条足够宽时显示原始算子名称，悬停查看完整名称与真实耗时。CPU 调用可单独展开，搜索框高亮匹配的算子。底部概览显示整步范围和当前窗口。

页面的四项指标始终统计完整采样步，不随缩放区间改变。原始采样编号 6、7 对应这套回调中的训练第 7、8 步；下拉框同时显示两种编号。

历史任务生成过 `pangu-training-results-windows.zip`，保留旧产物。新任务默认使用 raw-delivery 中的 profiling-original.tar.gz，保持原始 rank 名称及内部结构。


## 精度测试的训练长度

官方 precision_align 会自动追加 train-samples，并在部分并行配置下保留由 DP=1 算出的样本预算。固定流程通过 PanGu 正式 `--remove-arguments` 为精度命令追加 `train-samples`，保留 `--train-iters 20`；模型和基线配方不变。命令构建检查步数及移除项，验收继续要求官方 Req2 PASS、两份原始日志各有完整1–20步、loss/gradnorm hex逐步一致。不得只删 train-iters 后接受10步结果。失败记录保留，修复后通过固定 dispatcher 显式 resume。


换机使用新的独立任务。`hardware_model` 显式选择 `910B3`（默认）或 `910B2`，启动和清理均核对8卡健康空闲。资产bundle至少包含镜像三件套，可同时声明数据和tokenizer对象，全部保存到本任务并逐项核对下载receipt与字节数。其它机器的状态、PID和性能不作为本机通过记录。


审核后的 resume dispatcher 必须使用本控制批次的持久提交标记：首次调用才执行 `submit --resume`，后续调用只执行 `status`。不能把带 --resume 的 submit 用作轮询，否则新失败后会重复提交。标记写在本控制目录，新的重试须由主Agent建立新的审核批次和标记。
