# 两层解码器的逐词推理

模型读入三个字母，把它们重复两次。例如收到 `ABC` 时，正确回答是 `ABCABC`。测试集有 64 条提示。FP16 和 W4G8 各答对 63 条，但两者答错的提示不同。打开逐题结果，就能找到第一次选词变化发生在哪一步。

[模型适配器](adapters/mini_copy.py)加载 LearningLab 第 34 讲的两层解码器。词表有八项，输入嵌入与输出投影共享权重，模型共有 1,064 个可训练参数。原始快照 `courses/quantization/copy80.hex` 来自第 80 次参数更新。整数权重读回后展开成 FP32，所有前向都在 CPU 上计算。

## 运行五组对照

从 Fullnet Lab 根目录运行。需要 Python 3.10 或更新版本、PyYAML、PyTorch 和两个配套仓库的源码。[LearningLab](https://github.com/JPWang-CS/LearningLab) 提供模型与权重，[xpu-kernels](https://github.com/JPWang-CS/xpu-kernels) 提供 RMSNorm 参考函数。下面按三个目录平放举例。若目录不同，改动两个路径参数即可。脚本只读外部源码和权重。

```bash
export PYTHONPATH="$PWD/src"
python models/mini-copy/adapters/run_study.py --learning-root ../LearningLab --xpu-root ../xpu-kernels
```

PowerShell 可以这样运行。

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python models/mini-copy/adapters/run_study.py --learning-root ../LearningLab --xpu-root ../xpu-kernels
```

[实验入口](adapters/run_study.py)依次创建五个互相独立的运行目录，通过框架的 `plan`、`run_experiment` 和 `report` 完成评测。每次只在回环地址 127.0.0.1 上启动一个服务，默认端口 18339。可用 `--port` 更改端口，用 `--prefix` 指定新的运行名前缀。已有目录会保留。最后打印汇总文件 `copy-comparison.md` 的路径。

## 实测记录

本次使用 CPU 版 PyTorch 2.13.0。原生组用 `torch.nn.functional.rms_norm`，另外四组调用 xpu-kernels 的 `rms_norm_golden`。所有组都用相同的 [64 条留出提示](configs/test-prompts.jsonl)。服务只接收提示，参考答案留在评分端。

| 运行后缀 | 权重文件 | 大小 | 整条正确 | 与标签不同的回答 |
|---|---|---:|---:|---|
| `torch` | FP16 | 2,136 B | 63/64 | HFD → HFCHFC |
| `xpu` | FP16 | 2,136 B | 63/64 | HFD → HFCHFC |
| `g8` | W4G8 | 952 B | 63/64 | EDG → EAGEAG |
| `g4` | W4G4 | 1,176 B | 64/64 | 无 |
| `mixed` | W4G8，保留第 1 层 V 投影为 FP16 | 992 B | 64/64 | 无 |

前两组只换归一化实现，64 条回答完全一致。后面三组固定归一化实现，只改投影权重的存储格式。`mixed` 沿用课程在独立开发集上选出的矩阵。V 投影有 4 行，每行 8 个权重，W4G8 存储每行占 6 B，FP16 占 16 B，因此增加 $4\times(16-6)=40$ B。文件大小只统计编码后的模型。

为什么要看首个差异？在提示 `EDG` 的第二步，两边的前缀都是 `EDGE`。FP16 下 D 领先 A 约 4.8942，W4G8 下 A 领先 D 约 0.0668。第三步两边读到的前缀已经不同，后面的分差同时受权重和历史影响。另一条提示 `HFD` 在第三步出现相反的变化，W4G8 把 C 改成了正确的 D。两次变化使总分保持 98.4375%。

## 核对调用次数与缓存

每条提示共运行六次前向。预填充处理三个字母，输出第一个预测。其余五次各写入一个新位置，六步之后缓存行数依次为 `[3,4,5,6,7,8]`。最后预测出的字母已经返回给调用者，尚未写入缓存。

每次前向经过两层，每层两次归一化，最后打分前再做一次。一条回答调用 30 次，64 条合计 1,920 次。本次五组均命中 1,920 次，回退为零。计数只统计固定评测请求，排除启动前的预检和启动后的短请求。

| 运行目录里的文件 | 核对内容 |
|---|---|
| `config.json`、`dataset.jsonl` | 本次实验的权重方案、接口、生成配置和输入 |
| `logs/rmsnorm-check.json` | 预检用 DGC 运行一次前向，在候选实现实际收到的输入上重算五处归一化，共核对 120 个数。同时比较两次独立前向选出的词 |
| `logs/mini-copy-runtime.json` | 实际加载的算子和解码器路径，以及 PyTorch 版本 |
| `raw/predictions.jsonl` | 每次模型响应、两名领先候选的字母与分数、各步缓存长度、实际命中数 |
| `copy-study.json` | 整条正确数、误答原文、第一次分歧与两组分差 |
| `report.md` | 启动、评测、验收状态和预检结果 |

配置选择 `quality-only`，没有预设业务评分阈值。框架保留 `quality_status=not_specified` 和 `business_acceptance=INCOMPLETE`。这个 CPU 教学模型用于检查生成过程和替换覆盖率。要评价 GPU 或 NPU 的端到端性能，需另行运行设备模型。

## 独立重放服务的回答

在 Fullnet Lab 根目录指定一个新前缀。第二条命令只读已有预测，用讲义中的双精度解码器从相同输入重新生成，不启动服务。

```sh
python models/mini-copy/adapters/run_study.py --learning-root ../LearningLab --xpu-root ../xpu-kernels --prefix copy-check
python ../LearningLab/tests/replay_fullnet.py --fullnet-root . --prefix copy-check
```

若已经运行过五组对照，可以直接执行第二条命令，把前缀换成五个运行名共有的部分。例如目录名为 `copy-check-g8`，前缀就是 `copy-check`。

本次五组的 `same_answers` 均为 64，合计 320 条回答的 1,920 个生成字母全部一致。W4G8 的 `correct_answers` 是 63/64，因为双精度程序也把 EDG 续成了 EAGEAG。前一项比较两个实现，后一项比较答案与标签。
