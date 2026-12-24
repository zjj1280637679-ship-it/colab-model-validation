# MFSA · 空白符号的自发使用与稳定指代

[研究首页](../README.md) · [数据与核验](../docs/data.md) · 在仓库根目录运行 `python3 mfsa/reproduce.py transformer` 可在全新目录复现本节。

这是 G4 可控代数语料上的探索性复现实验，实验对象是一台随机初始化的微型因果 Transformer。参见[中文实验报告](../reports/transformer.pdf)。此实验只检验符号功能的获得，未检验自然语言的历史起源，也未使用商业语言模型或预训练权重。

## 快速核验

原环境为 Linux x86-64、CPU、Python 3.12.16、NumPy 2.3.5。核心实验仅依赖 NumPy。在本目录运行下列命令可核验梯度和汇总数据，无需已有权重。

```bash
python3 check.py
python3 ../verify_results.py
```

前者检验因果遮罩、跳过路径一致性及每个参数张量的随机方向有限差分。后者检查发布的 CSV。逐次从最终权重重算时请在完整重训的输出目录使用 verify.py。不同计算环境的浮点过程可能有差别。逐次训练记录使用 NumPy 无需 pickle 的 NPZ。模型很小，单个模型可独立重放。

## 重新训练与汇总

若要保留原始结果，使用新的输出目录。默认主实验 9 组，每组 64 个相同编号的初始化。第二条训练命令是看到自由组结果后增加的 4 组探索性对照。两条命令共 832 次从零训练。不要把同一初始化的配对实验当作 832 个独立样本。

```bash
python3 train.py --workers 4 --out repeat/runs
python3 train.py --workers 4 --groups binary binlim binary_split binlim_split --out repeat/runs
python3 analyze.py --out repeat/runs
```

也可以只重跑一个条件。以下命令比较两个种子。

```bash
python3 train.py --workers 2 --seeds 2 --groups open --out small/runs
python3 analyze.py --seeds 2 --groups open --out small/runs
```

analyze.py 把 CSV 写在给定 runs 的父目录。verify.py 需要完整重训输出，包括脚本同目录的 runs/ 和 final.csv。inspect_results.py 打印每组的编码类型，以及若干逐种子案例。smoke.py 在 101 至 104 号种子上选择学习率，和主实验不重叠。design.txt 和 second_design.txt 保留探索过程中的设计记录，不构成独立第三方预注册。

## 任务与方法

原始状态 (a,b) 属于 Z2 × Z2。可见 t=a⊕b⊕r，r 为独立均匀的公开平移参数。等价地，枚举 8 个均匀的 (a,t,r)，评估器得到 b=a⊕t⊕r。u 在选择中间符号后才提供。最终运算相当于 SET_A(u) 后再做 SHEAR 并读取 A，目标 y=u⊕b。没有单独监督某个符号对应哪个 B 值，但 y 与 u 合起来确定 B，尤其 u=0 时答案等于 B。所有事件均匀，符号和位置的角色固定。旧符号 0、1 复用在多个位置，X、Y 是词表 ID 2、3，ID 4 是分隔符，记作“-”。题目和目标中从未出现 X、Y。

标准序列是 [a,t,r,分隔符,u,y]。Teacher 在给定真实前缀时预测从 t 开始的所有后续 token。Direct 只对 y 计交叉熵。二者没有自由生成中间符号的训练协议。报告中 Teacher 自由预测分隔符位置的数据取自 teacher_prequery，标准答案准确率使用真实分隔符。Direct 不对分隔符之前的动作作行为推断。

可选组根据同一 Transformer 在 r 位置的输出选择 m。选分隔符直接结束前缀，随后见 u。选其他符号则写 m，再由协议加分隔符，随后见 u。最多可写一个符号。跳过时在有效序列末尾之后做填充，不存在可读取的占位符。没有额外的策略网络或连续隐状态作为消息。Open 保留全部上下文。Limited 由同一个网络从仅含 [m,分隔符,u] 或 [分隔符,u] 的新上下文重新起算，这会同时影响可见证据和位置。原始证据被限制，但完全可以用旧词或发与不发来作答。任何条件都没有要求必须选择 X、Y。

可选组的损失为每道题各分支最终交叉熵乘以该分支概率后求和，再对训练题平均。训练时精确枚举所有允许的离散分支。未给中间 token 预设标签、奖励、频率要求或长度惩罚。因此未被贪心选中的分支也会参与梯度计算。初始、末期以及各中间检查点均以概率最高的符号衡量实际选择。期望输出和最高概率输出分开统计。

主实验最终答案在全词表 5 个 ID 上计算。探索性 binary 和 binlim 仅在最终位置对 0、1 归一化，选择 m 时仍可用全部 5 个动作。主实验 old 只允许中间动作 0、1 或跳过，最终仍在 5 个 ID 上计分。后缀 _split 表示删除全部 a=1 且 u=1 的四道训练题。测试仅包含该组四道，发送端的 8 种背景都在训练中出现过。没有跨母代数或长操作链测试。组间相同优化步数，枚举分支数和实际计算量不同。

模型含两个 pre-LN 解码块、因果多头自注意力、残差、ReLU 前馈网络、可学习的位置和词向量、末尾 LayerNorm 及非共享输出矩阵。维度 16，2 头，前馈宽度 32，4512 参数。未用 dropout、预训练或权重衰减。Adam 全批次 1000 步，学习率 0.004，固定种子 0 至 63。每组使用同一生成器初始化。试跑比较过 0.004 和 0.01。

## 结果字段

- summary.csv 按组汇总。final.csv 是逐次指标，checkpoints.csv 包含各次 10 个时刻，共 8320 行。contexts.csv 给出 8 个背景的排列顺序。重训后 runs/组名/种子编号.npz 保存每次训练的 10 个时刻的策略和答案原始 logits、损失及最终权重。只有最终权重可完整前向回放。
- code 的 8 个字符按 contexts.csv 顺序排列。0、1 是旧符号，X、Y 是空白符号，“-”表示跳过。对 teacher 和 direct，code 固定代表用于预测答案的真实路径。teacher_prequery 是逐词预测组在原应出现分隔符位置的实际最高概率预测。answer_string 在每一背景下先记录 u=0 再记录 u=1 的答案 ID。
- any_new 表示最终检查点是否至少有一个背景选择 X 或 Y。n_names 统计有多少空白 ID 满足“当且仅当 B 为某一固定值时使用该 ID”。stable_name 要求同一对应在第 800 和 1000 步均成立。stable_two_new 要求两个值都拥有这样的新符号。stable_causal_new 另要求这两个检查点均答对全部题，且所有同长度同 B 换符保留结果、异 B 换符翻转结果。旧符号复用、使用多个符号和依靠发与不发的差异另记。该定义可能漏掉概率化、分布式或组合式表达。
- all_B 表示由动作本身能完全区分 B 两值，允许旧符号和跳过。I_B 按 8 个背景均匀分布计算最高概率动作与 B 的互信息（比特），不是跨种子合并计算。I_a、I_t、I_r 同理。signal 的 old/new/mixed 是一值一符的三种组合。presence 表示一个取值总写同一符号、另一个总跳过。multi 表示能区分 B 但使用两个以上动作，partial 表示动作不能唯一确定 B，constant 表示所有背景动作相同。
- full_acc 是全部 16 题的贪心准确率，train_acc、test_acc 按划分计算。sampled_acc 对中间 ID 取样、最终答案贪心时的期望准确率。shuffle_acc 对 8 个供体背景均匀重抽 m，原题不变。remove_acc 固定直接跳过。same_length_flip_B 仅使用两边都发了符号的异 B 背景，衡量替换后答案是否变为 1−y；same_length_same_B 衡量同 B 供体时是否保留真值，含自身。分母缺失时留空。替换可产生未曾正常出现的组合，删除也会改变位置，因此二者分别解读。
- 统计单位是初始化种子。512 个决策位置来自 64 次运行 × 8 个背景。主实验均值比较保留全体种子。补充对照不用于宣称发现普遍规律。

## 研究定位参考

- Kirby, Cornish & Smith, PNAS (2008). Cumulative cultural evolution in the laboratory. https://doi.org/10.1073/pnas.0707835105
- Ramji, Naseem & Astudillo (2026). Thinking Without Words: Efficient Latent Reasoning with Abstract Chain-of-Thought. 预印本 https://arxiv.org/abs/2604.22709 。该研究使用预留词表与受限解码，和这里的旧词、新词、跳过共同竞争不同。
