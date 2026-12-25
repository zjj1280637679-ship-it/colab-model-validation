# MFSA · 多轴有限状态代数与神经网络的符号学习

**如果一个变量没有名字，模型会自己给它取名吗？** 在这里，我们可以穷举世界的状态，遮住一部分名称，再看网络用什么办法答题。同一套代数允许多种表达。我们关注哪些表达缺陷容易被补偿、哪些会长期保留，以及这种差异能否通过干预复现。

2026-12-25 · CPU 探索性实验 · Python 3.12.16 与 NumPy 2.3.5。以下分母是各条件的初始化种子数。实验没有使用仓库里的大型预训练模型。

[初版企划原文](docs/proposal-v0.1.txt) · [研究记录与证据边界](docs/findings.md) · [下一阶段实验设计](docs/next.md) · [命名报告 PDF](reports/transformer.pdf) · [纠错与换词报告 PDF](reports/repair.pdf)

## 实验记录

| 问题与入口 | 主要观察 | 对照与限制 |
| --- | --- | --- |
| [空白符号能获得含义吗](symbol/README.md) | 两个小型网络只能通过一个二选一 ID 通信时，22/64 完整编码了隐藏位 B | 接收端能看原始线索时，64/64 全对，0/64 的 ID 完整编码 B。此处必须发消息 |
| [Transformer 会自主选新词吗](transformer/README.md) | 限制回看、只对两个合法答案评分时，15/64 有稳定新专名，2/64 用两个新词分别命名并通过交换检验 | 能回看且全词表评分的自由组 64/64 全对，0/64 选用新词 |
| [能一词抵消一条错误吗](antibody/README.md) | 受限回看、两项评分下，4/32 稳定写出沉默、单词、重复词 | 四例都可以换成旧符号 1 和 11。通过新词特异性检验的为 0/32 |
| [能只拦截一个对象的更新吗](antibody/three_summary.csv) | 修正后的三状态受限回看、两项评分组，10/32 至少有一个新词通过单轴特异性检验 | 只用旧词和沉默也有 19/32 满分。允许回看时两种评分均为 0/32 通过特异性检验 |
| [旧名受到负评后会改名吗](stigma/README.md) | 仅负评 0/64 稳定换名。仅加使用代价 23/64，二者同时施加 18/64 | 负评加成本的 18 例中，撤掉成本再训练 200 步，17 例仍用新名且全对。保留成本也有 17 例；[闭合对照 1A–1D](stigma/CLOSURE.md) 证实该保留源于零梯度平坦盆地惯性，并在受限回看下分离出短期休眠同义性与长程被动漂移 |

**目前能支持的判断**是符号使用方式随任务条件变化。观察到模型选用新词、形成稳定指代、依赖符号作答，是三种不同的证据。现有实验没有证明自然语言与模型语言演化同源，也没有验证虚构语料能帮助发现物理规律。

## 复核与复现

[在 Colab 打开 CPU 笔记本](https://colab.research.google.com/github/zjj1280637679-ship-it/colab-model-validation/blob/main/notebooks/mfsa_cpu.ipynb) · [查看笔记本源码](../notebooks/mfsa_cpu.ipynb)。笔记本锁定本批数据及代码的提交，核验原始文件，绘制两组对照并重训一个种子。

在仓库根目录运行。前两条不需要 NumPy、GPU 或模型权重。

```bash
python3 mfsa/audit.py
python3 mfsa/verify_results.py
python3 mfsa/stigma/verify_closure.py
```

第一条穷举 G4、G12 上的指定分区与观测通道。第二条读取逐种子 CSV，重新核对关键计数、符号映射、配对差和续训起点。它不重放网络，也不重新计算置信区间。

### 本地重训

建议使用独立的 Python 3.12 环境。下列命令只安装本研究的 NumPy 依赖。默认训练 Transformer 的 open 组种子 0，含梯度检查和 1,000 步更新。

```bash
python3 -m venv mfsa/.venv
source mfsa/.venv/bin/activate
python3 -m pip install -r mfsa/requirements.txt
python3 mfsa/reproduce.py
```

完整重训时可将 `symbol` 换成 `transformer`、`antibody`、`stigma` 或 `all`。后四个选项涉及多批训练，耗时明显更长。

```bash
python3 mfsa/reproduce.py symbol --out mfsa/outputs/symbol-01
```

未指定 `--out` 时创建临时目录并打印路径。指定的目录须尚不存在。入口只复制实验脚本到新目录，在其中生成数据和运行配套核验。历史 CSV 保留在原处。独立运行各子目录的训练脚本可能改写同名文件，宜在副本中操作。

## 如何查证一项结果

例如，要追踪一次疑似“一对一抵消”，可在 [逐种子结果](antibody/final.csv) 筛选 `kind=limited` 与 `stable_exact_new=1`，得到种子 1、6、24、28。再在 [替换实验](antibody/counterfactuals.csv) 选择同一组、同一种子和 `step=400`，比较原词、等长旧词和沉默时的 `matches`。只看原模型输出会漏掉这个反例。

- [数据清单](docs/data.md) 解释条件名、记录粒度与文件来源。仓库保留原始 CSV 和设计记录，不分发 NPZ 权重。两个 PDF 是当时的实验快照，其中提到的权重重放指原始运行。
- 企划原文是研究问题和验收目标的历史版本。这里只完成部分数学审计和四组小型研究。G60 全套基准、隐层因果定位、跨语种实验和神话语料迁移仍待检验。
