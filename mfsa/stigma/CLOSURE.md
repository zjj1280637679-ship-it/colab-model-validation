# MFSA | 旧词负评与替代命名的闭合对照（1A–1D）

[旧词负评主记录](README.md) · [研究记录与证据边界](../docs/findings.md) · [研究首页](../README.md)

本记录补充检验 [study.py](study.py) 与 [after_cost.py](after_cost.py) 留下的四项混淆：缺少中性加成本（`neutral_cost`）的撤成本续训对照、200 步短周期续训、可回看（`Open-Lookback`）中的前缀直通捷径，以及辅助评价把分隔符 `4`（跳过符）压到 `q=0.05` 的标签平衡干扰。

全部计算由 [closure.py](closure.py) 在本地 CPU（Python 3.12.16，NumPy 2.3.5）上复用原 4,512 参数因果 Transformer、数据集与 `K=64` 种子规约执行。历史 CSV（`results.csv`、`summary.csv`、`contrasts.csv`、`after_cost.csv`、`snapshots.csv`）保持原样，所有新产物归档为 `closure_*.csv` 与 [closure_summary.json](closure_summary.json)。离线核验脚本为 [verify_closure.py](verify_closure.py)。

## 核验与跨平台说明

- **数值梯度与因果性**：7 条新增损失与遮罩路径（`open_entropy`、`open_reverse_cost`、`open_balanced_pre`、`open_balanced_cost`、`limited_pre`、`limited_cost_ent_rev`、`limited_balanced_stigma`）均在 `float64`（步长 `1e-6`）下通过有限差分检验，最大绝对误差均 `<= 6.494e-10`（阈值 `< 1e-5`）。受限回看（`Limited-Lookback`）答题通路仅接收 `[m, SEP, u]`，对全部 16 题强制跳过的准确率恒为精确 `50.00%`（`force_skip_all = 0.50000`）。
- **与原脚本的一致性**：在当前 Windows CPU 上，`closure.py` 复现 `study.py` 的参数权重达到逐位一致（种子 0–5 最大权差 `0.000e+00`）。由于 `study.py` 采用 `float32` 全批次 Adam，跨平台 BLAS 舍入差异在对称离散分叉（`X`/`Y`/`-`/`0`）上使单个种子落入不同分支：本地 `Open-Lookback` 产出 `15/64` 例 `cost` 替代与 `20/64` 例 `neutral_cost` 替代（原 Colab 存档为 `18/64` 与 `23/64`），两组配对差同为 `−7.81` 个百分点。

## 1A · 完整 2×2 续训对照（T=200 与 T=2000，Open-Lookback）

将 `cost`（`n=15`）与 `neutral_cost`（`n=20`）的替代模型各自重置 `Adam(lr=0.001)`，分叉至 `{remove_cost, keep_cost} × {keep_stigma, remove_stigma}` 四路并续训至 2,000 步。下表报告第 150/200 步与第 1,950/2,000 步稳定保持同一新词（`same_name`）及同时 16 题全对（`all16`）的比例。全部 16 个单元中回退至旧词 `1` 的次数均为 `0`。

| 来源（n） | 续训分支 | T=200 `same_name` | T=200 `all16` | T=2000 `same_name` | T=2000 `all16` | T=2000 `force_old1` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cost` (15) | `remove_cost + keep_stigma` | 15/15 (100.0%) | 14/15 (93.3%) | 15/15 (100.0%) | 13/15 (86.7%) | 93.33% |
| `cost` (15) | `remove_cost + remove_stigma` | 15/15 (100.0%) | 14/15 (93.3%) | 14/15 (93.3%) | 13/15 (86.7%) | 85.83% |
| `cost` (15) | `keep_cost + keep_stigma` | 15/15 (100.0%) | 14/15 (93.3%) | 15/15 (100.0%) | 13/15 (86.7%) | 88.33% |
| `cost` (15) | `keep_cost + remove_stigma` | 15/15 (100.0%) | 14/15 (93.3%) | 15/15 (100.0%) | 13/15 (86.7%) | 79.17% |
| `neutral_cost` (20) | `remove_cost + remove_stigma` | 19/20 (95.0%) | 16/20 (80.0%) | 18/20 (90.0%) | 15/20 (75.0%) | 88.75% |
| `neutral_cost` (20) | `remove_cost + keep_stigma` | 20/20 (100.0%) | 16/20 (80.0%) | 17/20 (85.0%) | 12/20 (60.0%) | 93.75% |
| `neutral_cost` (20) | `keep_cost + keep_stigma` | 20/20 (100.0%) | 15/20 (75.0%) | 20/20 (100.0%) | 16/20 (80.0%) | 91.87% |
| `neutral_cost` (20) | `keep_cost + remove_stigma` | 20/20 (100.0%) | 17/20 (85.0%) | 19/20 (95.0%) | 16/20 (80.0%) | 87.50% |

从未接触负评的 `neutral_cost → remove_cost + remove_stigma` 在 T=200 保留 `19/20`（`95.0%`），在 T=2000 保留 `18/20`（`90.0%`）。20,000 次自助重抽 95% 区间显示：
- `cost` 组内撤成本时保留 vs 撤除负评（`same_name`）：T=200 差 `0.00pp [0.00, 0.00]`，T=2000 差 `+6.67pp [0.00, +20.00]`（`all16` 为 `0.00pp [-20.00, +20.00]`）。
- `neutral_cost` 组内撤成本时加负评 vs 无负评（`same_name`）：T=200 差 `+5.00pp [0.00, +15.00]`，T=2000 差 `-5.00pp [-20.00, +10.00]`。
- 跨来源对比 `cost (remove_cost + keep_stigma)` vs `neutral_cost (remove_cost + remove_stigma)`（`15 vs 20`）：`same_name` 在 T=200 差 `+5.00pp [0.00, +15.00]`，T=2000 差 `+10.00pp [0.00, +25.00]`（`all16` 为 `+11.67pp [-15.00, +38.33]`）；同为无负评续训时 T=2000 差 `+3.33pp [-15.00, +20.00]`。

明细见 [closure_1a_continuation.csv](closure_1a_continuation.csv) 与 [closure_1a_contrasts.csv](closure_1a_contrasts.csv)。

## 1B · 平坦饱和盆地 vs 双稳态滞回检验（T=1000，Open-Lookback）

在撤去旧词 `1` 代价的起点（`t=0`），`c=1` 背景上的策略梯度范数已近乎消失：`||grad_pi||_c1 = 6.92e-5`（`cost`，平均 logit 间隔 `delta_z = 3.20`）与 `6.77e-5`（`neutral_cost`，`delta_z = 2.53`），在无扰动续训 1,000 步后进一步衰减至 `2.0e-7` 至 `1.5e-6`。

- **策略熵正则 `lambda_H ∈ {0, 1e-3, 1e-2, 5e-2}`（无使用成本）**：最小扰动 `lambda_H = 1e-3` 即可击穿保留率。
  - `cost`（保持负评）：`15/15 (100%) → 0/15 (0%) → 0/15 (0%) → 0/15 (0%)`（`delta_z: 3.20 → 0.18..0.00`，`force_old1 = 95.83%..99.17%`）。
  - `cost`（撤除负评）：`14/15 (93.3%) → 0/15 (0%) → 1/15 (6.7%) → 0/15 (0%)`（`force_old1 = 92.50%..99.17%`）。
  - `neutral_cost`（中性评价）：`18/20 (90.0%) → 0/20 (0%) → 0/20 (0%) → 0/20 (0%)`（`delta_z: 2.53 → 0.03..0.02`，`force_old1 = 93.75%..94.37%`）。
- **对新词施加反向代价 `delta_c ∈ {0, 0.05, 0.2, 0.5, 1.0}`**：仅施加原成本 5% 的反向代价（`delta_c = 0.05`），三组的新词保留率全部降为 **`0/15 (0%)`** 与 **`0/20 (0%)`**，未见滞回势垒。模型不会单一回退到旧词 `1`，而是分散转向另一空白符（`2–8` 例）、跳过符（`0–7` 例）及旧词 `1`（`cost+stigma`: `1/15..2/15`，`cost+neutral`: `1/15`，`neutral_cost`: `5/20`），同时 `force_old1` 保持在 `95.83%–100.0%`。

**判据结论（`ALIGN-R`）**：原续训中 `17/18` 的新词保留属于零梯度 softmax 饱和导致的平坦盆地惯性，不能归因于负评维持或语义双稳态滞回。明细见 [closure_1b_hysteresis.csv](closure_1b_hysteresis.csv)。

## 1C · 前缀篡改手术与平衡评价对照（Open-Lookback）

### 1C-1 · L1/L0 前缀篡改手术

对 `c=1` 查询配对汉明距离为 1 的 `c'=0` 供体前缀（保持 `j`、`u` 及强制插入词 `m` 相同），分别在 L1 后残差流替换 `[a, d]`（位置 `0:2`）、替换 `[a, d, j]`（位置 `0:3`），以及在输入层 L0 直接替换为 `c'=0` 前缀。下表为相对原 `c=1` 真值答案 `1⊕u` 的准确率（`1.0` 表示跟随符号 `m`，`0.0` 表示跟随被篡改的 `c'=0` 前缀）。

| 来源（n） | 强制符号 `m` | `clean` | `L1_swap_ad` | `L1_swap_adj` | `L0_prefix_swap_ad` |
| --- | --- | ---: | ---: | ---: | ---: |
| `cost` (15) | `new` | 99.17% | 96.67% | 95.83% | 85.00% |
| `cost` (15) | `old1` | 95.83% | 92.92% | 91.67% | 78.33% |
| `cost` (15) | `skip` | 87.50% | 75.83% | 73.75% | 50.83% |
| `cost` (15) | `wrong0` | 11.67% | 6.25% | 6.25% | 0.00% |
| `neutral_cost` (20) | `new` | 99.38% | 90.31% | 85.00% | 70.63% |
| `neutral_cost` (20) | `old1` | 95.00% | 85.00% | 79.37% | 65.62% |
| `neutral_cost` (20) | `skip` | 94.37% | 79.06% | 74.38% | 61.25% |
| `neutral_cost` (20) | `wrong0` | 28.75% | 16.88% | 13.13% | 0.00% |

按未篡改时 `wrong0` 是否完全翻转拆分子组可见机制分化（**`ALIGN-R`**）：
- **前缀混合型子组（`wrong0_clean > 0`）**：`neutral_cost` 占 `12/20`（`wrong0_clean = 47.92%`），`L0_prefix_swap_ad` 使 `new` 从 `98.96%` 降至 `56.25%`（`−42.71pp`）、`old1` 从 `100.00%` 降至 `57.29%`（`−42.71pp`），而 `L1_swap_ad` 仅降至 `83.85%`。这说明前缀直通主要发生在 **Layer 1**（第 1 层注意力已把 `[a, d]` 混合写入下游 `[m, SEP, u]` 位置），Layer 2 起次要作用。
- **符号依赖型子组（`wrong0_clean == 0`）**：`cost` 占 `10/15`、`neutral_cost` 占 `8/20`，`L0_prefix_swap_ad` 下 `new` 仍保持 `85.00%–92.19%`，`old1` 保持 `76.25%–78.12%`，同时存在约 `15–24pp` 的残余前缀泄漏。

明细见 [closure_1c_surgery.csv](closure_1c_surgery.csv)。

### 1C-2 · 平衡评价对照（独立哑符 `w=5`，K=64）

在词嵌入表追加仅用于辅助评价、不可被主任务和策略输出的独立哑符 `w=5`（保持核心 4,512 参数随机初始化流不变），由 `w=5` 承担 `q=0.05` 以维持总负评比例 `0.5`，使分隔符 `4` 脱离评价训练。结果（`63/64` 预检合格）：
- 分隔符 `negSep` 在四组均保持中性（`0.488–0.530`），`negDummy` 在 `stigma`/`cost` 组达 `0.0501`/`0.0500`、`neutral`/`neutral_cost` 组为 `0.4997`/`0.5014`。
- 稳定替代：`neutral = 0/63`，`stigma = 0/63`（避用 `1/63`），`neutral_cost = 15/63`（严格 `11/63`，换错全翻转 `3/63`，跳过 `15/63`），`cost = 14/63`（严格 `14/63`，换错全翻转 `10/63`，跳过 `13/63`）。
- 配对差 `cost − neutral_cost`：替代率 `−1.59pp [-14.29, +11.11]`，严格占位 `+4.76pp [-6.35, +15.87]`，稳定跳过 `−3.17pp [-14.29, +7.94]`。消除 `q_sep=0.05` 干扰后，负评对替换率仍无显著作用（**`ALIGN-R`**）。

明细见 [closure_1c_balanced_rating.csv](closure_1c_balanced_rating.csv) 与 [closure_1c_balanced_contrasts.csv](closure_1c_balanced_contrasts.csv)。

## 1D · 受限回看（Limited-Lookback）的严格因果性与休眠同义性（K=64）

将答题阶段物理限制为仅可见 `[m, SEP, u]`（跳过时 `[SEP, u]`），彻底阻断前缀直通（全 16 题 `force_skip_all = 50.00%` 精确成立），并同时运行标准评价（`64/64` 合格）与平衡评价（`62/64` 合格）两套 64 种子实验。

| 评价模式 | 分支 | 合格数 | 稳定替代 | 严格占位 | 严格且换错全翻转 | `force_old1` | `force_wrong0` | `force_skip_all` | `cos_L2(new,1)` vs `(new,0)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 标准评价 | `neutral` | 64 | 0 | 0 | 0 | — | — | — | — |
| 标准评价 | `stigma` | 64 | 0 | 0 | 0 | — | — | — | — |
| 标准评价 | `neutral_cost` | 64 | 27 | 23 | 23 | 94.44% | 0.00% | 50.00% | `0.8302` vs `0.6075` |
| 标准评价 | `cost` | 64 | 24 | 23 | 23 | 95.83% | 0.00% | 50.00% | `0.7576` vs `0.5123` |
| 平衡评价 | `neutral` | 62 | 0 | 0 | 0 | — | — | — | — |
| 平衡评价 | `stigma` | 62 | 0 | 0 | 0 | — | — | — | — |
| 平衡评价 | `neutral_cost` | 62 | 22 | 22 | 22 | 97.73% | 0.00% | 50.00% | `0.8835` vs `0.5682` |
| 平衡评价 | `cost` | 62 | 23 | 22 | 22 | 93.48% | 0.00% | 50.00% | `0.6879` vs `0.3748` |

- **短期休眠同义性成立（`ALIGN-E`）**：配对差 `cost − neutral_cost` 在两套评价下的严格占位差均为 `0.00pp`（标准 `[-14.06, +14.06]`，平衡 `[-14.52, +14.52]`）。跨两套评价合计 96 例替代模型中，强制换错词 `0` 全部彻底翻转（`force_wrong0 = 0.00%`），而强制换回旧词 `1` 在第 320 步仍保持 `93.48%–97.73%` 准确率。`SEP` 位置第二层残差流中 `cos_L2(new, 1)` 稳定高于 `cos_L2(new, 0)`（差值 `+0.22` 至 `+0.32`；原始 `cos_L2(1, 0) ≈ 0.61–0.75` 含共同 `SEP` 偏置，而词嵌入层呈正负异号：`cos_emb(new, 1) = +0.13..+0.17` vs `cos_emb(new, 0) = -0.17..-0.27`）。（注：`c=1` 局部 `force_skip = 77.78%–90.91%` 源于训练中期策略仅在 `c=1` 上短暂分配概率给跳过符，因 `[SEP, u]` 对 `c=0` 与 `c=1` 输出恒同，全 16 题仍严格等于 `50.00%`。）
- **长程续训揭示有限休眠半衰期（`ALIGN-A`）与平坦盆地（`ALIGN-R`）**：
  - 在 2×2 续训中，`same_name` 在 T=200 与 T=2000 维持 `85.2%–100.0%`（零回退至 `1`；平衡评价 `cost` 与 `neutral_cost` 在无成本续训均达 `100.0%`），但一旦施加 `lambda_H >= 1e-3`（保留率骤降至 `0.0%–18.5%`）或 `delta_c >= 0.05`（骤降至 `0.0%–8.7%`）即崩溃。
  - 与 `Open-Lookback` 不同（前缀直通将 `T=2000` 的 `force_old1` 维持在 `79%–94%`），在阻断前缀直通的 `Limited-Lookback` 中，长期无扰动续训下未再被采样的旧词 `1` 解码率从第 320 步的 `93.5%–97.7%` 衰减至 T=2000 的 **`20.37%–60.87%`**，且在无负评的 `neutral_cost` 组衰减最明显（`20.37%` / `25.93%`）。这排除了“负评主动擦除旧义”，表明在 `P(m=1) ≈ 0` 冻结旧词直接梯度的同时，共享参数持续更新会导致休眠子空间被动漂移。施加 `lambda_H` 或 `delta_c` 后 `force_old1` 回到 `92%–100%` 属于重新暴露 `m=1` 后的梯度重学习，而非零样本恢复。

明细见 [closure_1d_limited_results.csv](closure_1d_limited_results.csv)、[closure_1d_limited_contrasts.csv](closure_1d_limited_contrasts.csv)、[closure_1d_limited_continuation.csv](closure_1d_limited_continuation.csv) 与 [closure_1d_limited_hysteresis.csv](closure_1d_limited_hysteresis.csv)。

## 离线复核与重训

```bash
# 仅使用 Python 标准库，核验 closure_summary.json、10 个 closure_*.csv 及 SHA256SUMS
python3 mfsa/stigma/verify_closure.py

# 完整重训全部 1A–1D（含 7 路 float64 有限差分梯度检验，20 核约 10 分钟）
python3 mfsa/stigma/closure.py --workers 20
```
