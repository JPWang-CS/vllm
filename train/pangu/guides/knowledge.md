# 已验证版本与脚本陷阱

以下记录来自本项目已保存的 8 卡 PanGu 训练与 profile 材料；它们是复跑提示，不替代当前镜像和源码的现场核对。

## 软件版本

| 组件 | 已验证值 |
|---|---|
| 硬件 | Ascend 910B3 × 8 |
| CANN / NNAL | 9.2.0 / 9.2.0 |
| PyTorch | 2.12 |
| torch_npu | 2.12.0.post3 |
| Transformers | 4.57.6 |
| pyarrow | 21.0.0 |
| numpy | 1.26.4 |
| opencv-python-headless | 4.11.0.86 |

现场仍需用 `python` 实际导入路径和版本复核，不能把镜像标签当作加载证据。

## 已确认的入口陷阱

- PanGu 多 rank profile 不要依赖 `--profile-ranks` 多值 CLI；使用外部正式训练 YAML 的 `train_config.profile.ranks: all`，再走正式 `launch.py`。顶层 `profile.ranks` 不是有效配置；解析依赖 PyYAML。
- environment entry 在 source CANN/NNAL 前先用 `set -eo pipefail`，source 完成后再启用 `set -u`。
- `remove_arguments` 是声明列表，脚本只做去重合并；不要在托管脚本中覆盖用户配方未声明的删除项。
- effective args 可能来自下划线键名；`false` 的 dynamic/stack 字段表示未启用，不能因为键存在就拒绝。
- profiler trace 可能是顶层 list，CPU trace 不等于设备 kernel；device event 的 `Task Type` / core 需要按实际导出字段分类。
- `HcclLaunchAicpuKernel` 是启动编排，不应直接算逻辑通信；大时间戳先 Decimal 减本 rank 起点。
- profiler metadata 的 rank/device、真实 `ProfilerStep`、operator CSV 的 Step Id 和训练日志必须相互绑定；manifest 的声明值只能作为索引。
- Req2 DP2/TP4 的 20 步精度自对齐必须显式保留 `--train-iters 20`，并将 `--remove-arguments` 合并 `train-samples`；Req1 的样本计数不能把 Req2 偷换成 40 步。进程退出 0 也不能代替读取官方 report 的 `requirement_2_self_align.status` 和逐步 hex 覆盖。

## 当前参考配方

见 [pangu-3b-8card-20261205.recipe.json](../configs/pangu-3b-8card-20261205.recipe.json)。它记录的是已验证的缩小训练环境和独立 profile 采集合同，不把无 profile 基线和 profile 采集混成一条性能结果。


## 固定脚本复现中的部署检查

`launch.py --help` 通过只证明导入和参数入口可用。正式训练还会访问设备与 Omni 扩展；部署按已成功训练的容器合同使用 host PID、只读 /sys、主机真实 npu-smi、driver/DCMI 和 8 个设备节点。缺少这些配置时，help 可以通过，训练导入期间仍可能在 get_device_name 处失败。该错误由实际训练阶段拦截，不记为训练通过。

GLM 第一轮曾误用 /work/framework 的旧 helper；固定流水线仅用自身 `__file__` 相邻 helper，并要求快照位于 task/framework/train/pangu。无需搜索同名脚本，也不允许自动回退。

固定流水线说明见 scripted-flow.md。新运行的验收状态由实际任务 runtime/state.json 与原始产物决定；知识库中的已验证版本不能替代新运行。


## 本次实际模型与采样编号

4 层 H512 配方的运行日志为 `engram_concat_fusion=False`、`use_mhc=False`，选用 PerHeadFusion。实际表权重为 `[263552,8]`；2/3-gram 各 8 个头，共 16 个头。本配方先完成训练/精度/采集链路；Concat＋mHC 融合对照使用单独显式配方。

本配方从头训练 20 步，回调在每步结束执行 profiler.step()；ProfilerStep 从 0 开始。实际采样编号 6、7 对应训练日志 iteration 7、8。采样结束时的导出开销会进入训练日志耗时，正式性能采用独立无 profile 基线。


## 2026-12-05 固定脚本独立复跑

主 Agent 先跑通后，GLM-5.3-flash 使用唯一审核命令 `bash <task>/dispatch.sh` 独立完成全流程，所有阶段第一次执行成功。实际下载镜像 6261242561 字节，8 卡 20 步基线、官方 Req2 两次 20 步、8 rank 的 ProfilerStep 6/7、原始 ZIP 和资源清理全部通过。基线第 2–20 步耗时中位数 569.9 ms，每步 32768 token。

复跑结果和独立验收位于框架 `runs/pangu-scripted-flow-20261205/glm-results`；正常 profile 分析位于同任务 `main-results/ANALYSIS.md`。Bash 审计只有固定 dispatcher；模型只更新 CONTINUATION 进度文件，没有修改脚本和配置。模块 31 项测试及 skill 校验通过。

固化的执行细节：宿主预建阶段输出目录，容器采集完成后只调整本任务导出与历史尝试目录的属主，保留原权限；precision 的 data-cache/output/results 预先建立；官方原始 report 与 raw log 的布局为 report 位于 run 目录、两份 log 位于 logs 子目录。首次导入触发 Omni/PyTorch 扩展编译时等待正式入口完成，不手工调底层编译器或替换旧 .so。


## 精度测试的训练长度

官方 precision_align 会自动追加 train-samples，并在部分并行配置下保留由 DP=1 算出的样本预算。固定流程通过 PanGu 正式 `--remove-arguments` 为精度命令追加 `train-samples`，保留 `--train-iters 20`；模型和基线配方不变。命令构建检查步数及移除项，验收继续要求官方 Req2 PASS、两份原始日志各有完整1–20步、loss/gradnorm hex逐步一致。不得只删 train-iters 后接受10步结果。失败记录保留，修复后通过固定 dispatcher 显式 resume。


Profile helper 的原始验证结果为 `VERIFIED_PROFILE`；固定流水线将该阶段状态统一为 `PASS`，同时保留 verification_status 与完整原始报告，供归档门禁核对。历史已结束运行的原始包可按 raw-results.md 的独立收集命令生成，不更改历史失败日志或重跑训练。


## 2026-12-07 完整3B八卡验证

完整3B在8×910B2完成正式20步、官方Req2两次20步、全8rank profile和原始结果收集。28层H2048、S4096、TP4/DP2、GBS8、BF16，不启用Engram/mHC/FSDP2；精度20步loss/gradnorm hex全部匹配。基线第2–20步中位数1065.8ms，总吞吐30744.98token/s。Profile原始采样编号6/7。结果在框架runs/pangu-full3b-20261207-b2，delivery-acceptance.json记录主Agent复核。

本轮修复已纳入固定入口：精度移除注入的train-samples；B2/B3共享硬件检查；验证器原始VERIFIED_PROFILE转换为流水阶段PASS；resume dispatcher只提交一次。正式执行和失败历史均保留，不修改历史状态代替复跑。
