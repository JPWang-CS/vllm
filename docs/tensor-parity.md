# 逐张量对照与首个偏差

模型换了算子以后，最终词表的第一名可能完全相同，早在第一个归一化层就已经有了差异。要找出差异从哪里开始，先固定输入和位置，按执行顺序保存关键张量。`fullnet parity` 先核对两份记录能否配对，然后逐元素比较。

## 在 CPU 上核对一份分组乘法

[离线配置](../examples/offline/xpu.yaml) 使用 [xpu-kernels 的分组乘法算例](../models/workflow-fixture/changes/xpu-grouped-reference/verify.py)。输入是 8 行、每行 256 个特征。专家 0 处理行 0 到 2，专家 1 处理行 3 到 7。一路把分块权重展开，另一路按 K 方向每 32 项做一次分组点积。两路都输出 2,048 个 E4M3FN 数值和 64 个 E8M0 尺度字节。

在 Fullnet 仓库根目录运行。当前 Python 环境需要 PyYAML 和支持 `float8_e4m3fn` 的 PyTorch。假设 xpu-kernels 与本仓同级。请用包含这些算例的本地版本，保持端口 18337 空闲。

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:FULLNET_PYTHON = (Get-Command python).Source
$env:XPU_KERNELS_ROOT = (Resolve-Path ../xpu-kernels).Path
$run = "mx-" + (Get-Date -Format "yyyyMMdd-HHmmss-fff")
```

使用 Bash 时，先设定对应的路径和运行名。

```bash
export PYTHONPATH="$PWD/src"
export FULLNET_PYTHON="$(command -v python)"
export XPU_KERNELS_ROOT="$(cd ../xpu-kernels && pwd)"
run="mx-$(date +%Y%m%d-%H%M%S)-$$"
```

以下命令两种终端都可用。`plan` 会为本次运行单独建立目录。

```sh
python -m fullnet check --config examples/offline/xpu.yaml
python -m fullnet plan --config examples/offline/xpu.yaml --run "$run" --quality-only
python -m fullnet run --model workflow-fixture --run "$run"
python -m fullnet status --model workflow-fixture --run "$run"
python -m fullnet report --model workflow-fixture --run "$run"
python -m fullnet parity --reference "models/workflow-fixture/experiments/$run/logs/xpu-baseline.json" --candidate "models/workflow-fixture/experiments/$run/logs/xpu-candidate.json" --atol 0 --rtol 0
```

检查三份结果。

| 位置 | 算例结果 | 含义 |
|---|---|---|
| `status` 的 `change_preflight` | 调用 1 次，命中 1 次，回退 0 次 | 预检程序调用了按组计算的 CPU 函数 |
| `parity` | `total_elements=2112`，`total_mismatches=0` | 两份输出的数值和尺度字节逐项相等 |
| 运行目录的 `report.md` | `execution_completed=true`，`business_acceptance=INCOMPLETE` | 两条固定请求通过了 HTTP 服务流程。该服务没有加载模型，也没有运行设备算子 |

在预检脚本中启用 `--fault scale` 会翻转 `y_scale[3,3,1]` 的最低位。行号 3 是专家 1 收到的第一行。组号从 0 开始，后两维对应编号 $3\times2+1=7$，即该行的第八组，覆盖通道 224 至 255。输出值 `y` 仍相同，读回的尺度已改变。用以下测试复现该负例，检查[运行前验证](operator-replacement.md)和逐张量对照是否都能发现它。

```sh
python -m pytest -q tests/test_xpu_grouped_reference.py tests/test_numeric_parity.py
```

## 从同一位置向后追查

按阶段输出的文件可以用一个字典保存张量。若矩阵有 2 行、3 列，第 4 个元素的线性下标是 3。按行展开时它对应 `[1,0]`，按列展开时则对应 `[1,1]`。

```json
{"gate":{"shape":[2,3],"values":[2,1,0,4,3,2],"value_order":"C","dtype":"float32"}}
```

零维标量写成 `{"shape":[],"values":[2.0]}`，恰好包含一个值，坐标也记作 `[]`。只有一个元素的向量形状是 `[1]`，两者的维数不同，不能直接配对。

要比较多层模型，用 `token_ids` 保存完整输入，`probes` 按参考实现的执行顺序排列。每个位置、层号和操作名的组合应当唯一。

```json
{
  "token_ids": [3,6,2],
  "probes": [
    {"position":0,"layer":0,"op":"norm1","shape":[2],"values":[1.5,-0.5]},
    {"position":0,"layer":0,"op":"q","shape":[2],"values":[2.0,1.0]}
  ]
}
```

把该记录保存为 `ref.json`，另存一份 `candidate.json`，将第一行 `1.5` 改为 `1.75`，把第二行 `2.0` 改成 `3.0`。执行

```sh
python -m fullnet parity --reference ref.json --candidate candidate.json --atol 0.01 --rtol 0
```

第一处超差出现在位置 0、第 0 层、`norm1` 的第 0 个分量，绝对差为 0.25。后面的 `q` 相差 1.0。先检查进入 `norm1` 的状态、权重和 epsilon，再看 Q 投影是否放大了已有偏差。

程序按参考文件的顺序报告 `first_mismatch`，并在每一项中返回 `max_abs_index`。默认容差为逐元素判断，满足 $|y-x|\leq\mathrm{atol}+\mathrm{rtol}|x|$ 即通过，其中 $x$ 是参考值。参考值为零时只看绝对误差。`max_rel_nonzero` 只统计参考值非零的位置。非有限值单列，`comparison="exact"` 要求数值完全相等，适合比较整数码和尺度字节。

两份文件的输入、观察点、形状、类型、布局和展开顺序必须对应。`value_order` 可取 `C` 或 `F`，缺省按行展开。文件相同、记录重复、形状和数据长度不符时，程序会直接报错。正常比较的退出码为 0，有超差时为 1。
