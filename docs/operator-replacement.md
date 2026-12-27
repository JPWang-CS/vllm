# 在模型中替换一个算子

以 RMSNorm 为例。替换前，记录哪一层发起调用、输入的形状与类型、归一化轴、权重和 epsilon。替换后，在同一批输入上核对三件事。

1. 加载了哪一份实现。记录导入模块或动态库的实际路径，避免误用环境里另一份同名安装。
2. 哪些输入走了新路径。在适配器里分别统计候选调用、实际命中和回退，保留每个回退原因对应的输入规格。
3. 从哪里开始出现差异。在同一位置保存归一化输入、归一化输出、下一次投影和词表分数。用[逐张量对照](tensor-parity.md)找到第一个超差元素。

## 运行前验证

每项变更保存在 `models/<model>/changes/<name>/`。`change.yaml` 的 `platforms` 限定平台，`requires` 和 `conflicts` 声明依赖和冲突。`verify_argv` 逐项传给子进程。原有配置可以只检查退出码。新示例还要求程序在本次实验目录中写入证据。

```yaml
verification:
  evidence: "${RUN}/logs/offline-op-verification.json"
  require_hit: true
  require_parity: true
  max_fallbacks: 0
  max_abs: 0.0
  max_rel: 0.0
```

[完整配置](../models/workflow-fixture/changes/offline-op/change.yaml)调用[离线算例](../models/workflow-fixture/changes/offline-op/verify.py)。标量版本与分块版本处理同一份 `[2,3]` 双精度矩阵。两行点积分别得到 4.5 和 9.0，候选调用两次，两次命中。这个算例能按位核对数值。实数算子若需容差，应在运行前按算子的精度标准明确两个上限。

验证程序生成的 JSON 按以下字段核对。可以在 `logs/` 中直接查看实物。

| 字段 | 检查内容 |
|---|---|
| `schema_version`、`change`、`run` | 版本为 1，变更名与本次配置一致，运行目录使用解析后的绝对路径 |
| `environment`、`status` | 环境为 `ready`，验证程序已完成。缺少依赖时返回 `environment_missing` |
| `inputs.baseline`、`inputs.candidate` | `format`、`dtype`、`shape` 一致，且 `layout_verified` 均为真。分组乘法还检查权重和尺度的形状以及各组累计结束行 |
| `calls` | `candidate = hits + fallbacks`。默认至少一次命中，回退上限为零 |
| `parity` | `passed` 为真，`first_mismatch` 为空或省略。`max_abs` 与 `max_rel` 都是有限非负数，并分别满足配置上限 |

例如，100 次调用中只有 1 次命中，另有 99 次回退。即使全部输出相同，默认策略仍会返回 `excess_fallbacks`。允许部分回退时，要把上限改成明确的次数。若只收集数据，可单独关闭 `require_hit` 或 `require_parity`。关闭命中要求且未设回退上限时，不限制回退次数。关闭精度要求时删去两个误差上限，原始误差仍需记录，报告会列出实际采用的条件。

`run` 在启动服务前执行验证，记录追加到 `change-evidence.jsonl`。已有的同名文件、越出运行目录的路径、重复键、链接文件、超过 1 MiB 的文件、调用计数矛盾、命令失败或超时都会中止该次启动。`status` 和 `report` 保留预检结果和失败原因。修正输入后用新的运行编号再次实验。

## 从预检到整网

| 外部产物 | 模型侧接入方式 | 设备运行要保留的证据 |
|---|---|---|
| wheel 或 Torch 扩展 | 安装在项目环境，由模型适配器导入 | 已加载的模块或动态库、调用位置、逐层输出 |
| 自定义 OPP 包 | 用项目目录安装，显式配置搜索路径 | 实际 vendor 目录、命中的算子分支、设备任务 |
| ACLNN 动态库 | 在适配器中指定数据布局、缓冲区和 stream | 绑定的库、实际执行流、输出和时间线 |
| 独立验证程序 | 在服务启动前检查输入和输出 | 命令、退出码、精度，以及单算子计时条件 |

`external-op.example` 保留接入模板。真实模型的前向替换写在本模型的适配器中。把原生版本与候选版本分成两次实验，固定权重、请求、设备与并发，先比较输出，再查看整网调用覆盖率和时间线。预检命中只能说明验证程序确实调用过候选实现。整网是否命中，要读实际前向路径上的计数。
