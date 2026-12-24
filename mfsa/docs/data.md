# 数据与复现说明

[研究首页](../README.md) · [结果解读](findings.md)

## 版本与范围

本次记录整理于 2026-12-25。初版企划以 [UTF-8 原文](proposal-v0.1.txt) 保存，原文中的“尚未实施”描述起草时的状态。编号 P0 至 P7 是研究计划，原文建议的目录和 CLI 不等于本次交付清单。各实验脚本独立运行，不共享 Python 导入路径或优化器状态。不同实验中同名条件可能有不同含义。

- 原始实验环境为 Linux x86-64、Python 3.12.16、NumPy 2.3.5，使用 CPU。所有题目由小型真值生成器枚举。没有真实人物语料、对话记录、预训练模型或外部训练集。
- 四个子目录的训练脚本、分析脚本、设计记录与 CSV 取自原始实验。目录说明已适配仓库。大型权重文件、逐次日志、编译缓存、临时文件和压缩包不入库。两份 PDF 按原版保留。
- 各实验优先按种子配对。同一架构和参数形状的对应条件使用相同种子初始化，负评实验从已学会原名的同一模型复制分支。不同条件的种子可配对，不能合并成更多独立重复。行数也不等于样本量。严格的预注册确认性研究尚待开展。

## 数据导航

| 目录 | 原始记录与单位 | 主要结果 |
| --- | --- | --- |
| [symbol](../symbol/README.md) | [4,608 条检查点](../symbol/checkpoints.csv)，9 组 × 64 种子 × 8 时点。[压力追试](../symbol/pressure_raw.csv)每个种子对应两种读取条件 | [主表](../symbol/summary.csv) · [压力表](../symbol/pressure_summary.csv) |
| [transformer](../transformer/README.md) | [832 条末期结果](../transformer/final.csv)，13 组 × 64 种子。[8,320 条检查点](../transformer/checkpoints.csv) | [主表](../transformer/summary.csv) · [八种背景](../transformer/contexts.csv) |
| [antibody](../antibody/README.md) | [224 条单对象结果](../antibody/final.csv)与[10,752 条反事实替换](../antibody/counterfactuals.csv)。[四状态](../antibody/selectivity_detail.csv)与[三状态](../antibody/three_detail.csv)各自计数 | [单对象](../antibody/summary.csv) · [三状态主表](../antibody/three_summary.csv) · [四状态诊断](../antibody/selectivity_summary.csv) |
| [stigma](../stigma/README.md) | [256 条分支结果](../stigma/results.csv)，4 分支 × 64 种子。另有[训练时点](../stigma/snapshots.csv)和[128 条续训](../stigma/after_cost.csv) | [合并与分批](../stigma/summary.csv) · [配对比较](../stigma/contrasts.csv) |

CSV 使用 UTF-8，部分带 BOM。Python 读取可用 `encoding="utf-8-sig"`。请把 code、prior_code、answer_string 和 note 等列作为字符串处理，保留前导零。“-”表示跳过。部分指标的空值代表该条件不适用或分母为空。原始检查点的完整记录可能超过 GitHub 的在线预览上限，下载后可用标准库 csv 模块读取。

## 三种核验

1. [audit.py](../audit.py) 通过穷举检查分区、观测上限、读数相等性捷径与指定计算器。
2. [verify_results.py](../verify_results.py) 从已有 CSV 复算关键结果，包括 832 条最终答案与命名、四个重复词案例的旧词替换、三状态与四状态统计、负评分支配对差和续训保留。它不从权重重算 logits，也不重估自助法区间。
3. [reproduce.py](../reproduce.py) 在全新目录调用原脚本。快速入口只训练一个种子，用于检查管线。完整模式按指定实验重新生成 CSV、必要的 NPZ 和相应核验结果。某些原始核验脚本使用断言检查历史计数。不同 Python、NumPy、硬件或浮点环境可能导致训练分叉，此时应保留差异和环境信息。

[数据校验清单](../SHA256SUMS) 覆盖初版企划、实验设计原文、CSV 和 PDF。它用于发现传输损坏，不能替代独立复现。在本目录的上一级运行 `sha256sum -c SHA256SUMS` 可核对原始字节。
