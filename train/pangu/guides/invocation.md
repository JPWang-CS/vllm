# 官方调用与配置生效

## 配置分工

机器路径、Python、environment_entry、数据和输出位置保存在私有配置。launch_args 选择官方模型、设备与序列配方；层数、宽度、batch、精度、重算和并行可使用正式支持的透传参数。world_size 只用于采样 rank 检查，实际拓扑还要核对环境、accelerate YAML 与各 rank 日志。

train_steps、数据、tokenizer 和输出路径由框架生成正式参数。profile 模式生成采样 rank、start/end。launch_args 允许扩展官方选项，不设模型或优化项白名单；重复参数、正反开关冲突、与生成字段重复均报错。未知项最终由官方下层入口验证。

## 三种用途

environment 调用官方 launch.py --help；smoke 使用正式训练入口并关闭 profile；profile 用同一配方的新任务采静态无 stack 窗口。prepare 输出 PREVIEW 和 Bash 脚本，脚本 source environment_entry 后执行指定 Python。运行 Bash 才实际调用入口。

环境入口负责手动激活匹配的 CANN、NNAL、自定义算子及 Python。先检查环境和官方 help，再无 profile 短训，最后 profile。版本、节点与卡数由实际环境决定。

## 官方合并语义

当前 launch.py 的 get_args 选择模型、训练和 accelerate YAML。_launch_inputs 依次合并 process_launch_args、process_args、process_unknown_args，最后应用 remove-arguments。透传参数覆盖同名 YAML 项；remove-arguments 在最终字典移除对应项。升级源码后重新核对这些函数。

smoke 传 --no-profile 并移除 profile、dynamic-profile、profile-with-stack。profile 只传 profile、start/end；全 rank 由正式 train YAML 的 `train_config.profile.ranks: all` 负责，不能把多 rank 拼成 CLI 字符串。effective args 中实际 rank 可能是整数 list，例如 `[0, 1, 2, 3, 4, 5, 6, 7]`。该检查依赖 PyYAML 读取正式配置结构。

从官方 start cmd 日志或最终 start_ars 提取 JSON 映射，保留原文与提取方法，再用 check-effective 检查。例子：

```json
{"train_iters": 20, "profile": true, "profile_ranks": [0, 1, 2, 3, 4, 5, 6, 7], "profile_step_start": 5, "profile_step_end": 7}
```

核心字段匹配后，仍核对数据、tokenizer、输出、模型、并行和官方入口实际识别结果。没有无副作用的配置导出时，从授权的短训练启动日志取得最终命令；不另写 YAML 合并器，也不把本框架 JSON 当作官方结果。

## 状态与恢复

三种用途保存各自配置、脚本、环境来源、日志、退出码和结果。项目私有 tmux 托管长任务；断线后先读原任务状态，避免重复启动。修复首错后重跑原官方入口。环境可导入、help 成功、短训练完成和设备采集齐全分别记录，候选版本不写成训练通过。
