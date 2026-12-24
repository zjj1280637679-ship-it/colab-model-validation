#!/usr/bin/env python3
"""核验 MFSA V0.1 中几个小规模实验设计问题。运行 python3 MFSA_audit.py 即可。

仅使用 Python 标准库。这里的百分比来自有限空间的精确计数。
不训练神经网络，不访问文件，不使用外部数据。不能将结果当成学习曲线。
G4 用 (a,b,0) 表示，G12 用 (a,b,c) 表示。^ 表示异或。
"""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def pairings(remaining):
    """枚举不区分块顺序、也不区分块内顺序的两两分区。"""
    if not remaining:
        yield ()
        return
    for i in range(1, len(remaining)):
        for tail in pairings(remaining[1:i] + remaining[i+1:]):
            yield ((remaining[0], remaining[i]),) + tail


def algebra(nc):
    states = list(product(range(2), range(2), range(nc)))
    idx = {s: i for i, s in enumerate(states)}
    shear = [idx[a ^ b, b, c] for a, b, c in states]
    add = [[idx[a ^ d, b ^ e, (c+f) % nc] for d, e, f in states]
           for a, b, c in states]
    require(all(shear[j] == i for i, j in enumerate(shear)), "S² 应为恒等")
    return states, shear, add


def oracle_add(add, q, observations):
    """给定两个独立均匀状态的观测，预测 q(x+y)。相同输入选众数。"""
    buckets = defaultdict(Counter)
    for i, row in enumerate(add):
        for j, k in enumerate(row):
            buckets[observations[i], observations[j]][q[k]] += 1
    return Fraction(sum(max(v.values()) for v in buckets.values()), len(q)**2)


def audit(nc):
    states, shear, add = algebra(nc)
    n = len(states)
    raw = Counter()
    paired = Counter()
    shortcuts = 0
    for blocks in pairings(tuple(range(n))):
        q = [None] * n
        for label, (i, j) in enumerate(blocks):
            q[i] = q[j] = label
        score = oracle_add(add, q, q)
        raw[score] += 1
        # 独立验证合同性。每块差值都必须等于零元所在块的非零元素。
        h = blocks[0][1]
        is_coset = all(add[i][h] == j and add[j][h] == i for i, j in blocks)
        require(is_coset == (score == 1), "合同性与确定性检查不符")
        pairs = [(q[i], q[shear[i]]) for i in range(n)]
        if len(set(pairs)) == n:
            paired[score] += 1
            # 若 q(x)=q(Sx)，则 x 与 Sx 产生相同的有序观测对。
            # 在此处的单射条件下必有 x=Sx，等价于 b=0。
            shortcuts += int(all(int(u != v) == states[i][1]
                                 for i, (u, v) in enumerate(pairs)))
    count, invertible = sum(raw.values()), sum(paired.values())
    best = max((p for p in raw if p < 1), default=None)
    print(f"G{n} | 等大两两分区 {count} 种，ADD 合同 {raw[1]} 种，非合同 {count-raw[1]} 种")
    if best is not None:
        print(f"  非合同分区中裸 ADD 最高理论准确率 {best}，共 {raw[best]} 种达到")
    print(f"  SHEAR 前后观测能唯一确定全状态的分区 {invertible} 种，其中 {paired[1]} 种合同")
    print(f"  在上述 {invertible} 种中，仅比较两次符号是否不同即可判定 B 的有 {shortcuts} 种")
    require(shortcuts == invertible, "SHEAR 相等性核验失败")
    return count, raw[1], invertible, best


def check_channels():
    """两个分区单次观测都损失 1 bit。比较有无成对 SHEAR 观测时的 ADD。"""
    states, shear, add = algebra(3)
    distributions = []
    for mode in (0, 1):
        q = [(a ^ (mode * b * int(c == 1)), c) for a, b, c in states]
        require(sorted(Counter(q).values()) == [2]*6, "非等大小分区")
        pairs = [(q[i], q[shear[i]]) for i in range(len(q))]
        distributions.append(Counter((pairs[i], s[1]) for i, s in enumerate(states)))
        raw, full = oracle_add(add, q, q), oracle_add(add, q, pairs)
        print(f"q{mode} | 只看 q(x),q(y) 预测 q(x+y) 的上限 {raw}，两端再看 SHEAR 后观测则为 {full}")
        require(raw == (1, Fraction(2, 3))[mode] and full == 1, "示例通道核验失败")
    require(distributions[0] == distributions[1], "两组的观测对与 B 联合分布应相同")
    print("  两组的 (q(x), q(Sx), B) 联合分布完全相同。只以这两次观测推断 B 无法区分两组。")


def check_witness():
    """两个等长条件。r 是公开的 A 轴平移参数，u 在第二次读数之后才给出。
    第二次读数 t=a XOR b XOR r。之后 SET_A(u), SHEAR, READ_A，目标为 u XOR b。
    """
    for shifts in ((0,), (0, 1)):
        rows = list(product(range(2), range(2), shifts, range(2)))
        naive = correct = 0
        for a, b, r, u in rows:
            t, y = a ^ b ^ r, u ^ b
            naive += ((u ^ int(a != t)) == y)
            correct += ((u ^ int(a != t) ^ r) == y)
        naive, correct = Fraction(naive, len(rows)), Fraction(correct, len(rows))
        print(f"r 取值 {shifts} | 只用读数异同和 u 的规则 {naive}，加上公开的 r 后 {correct}")
        require(naive == Fraction(1, len(shifts)) and correct == 1, "掩码核验失败")


def check_swap():
    """在 r=0 的例子里，比较两个明确指定的两槽计算器。不是对真实网络的归因。"""
    table = defaultdict(Counter)
    for a, b, source_a, source_b, u in product(range(2), repeat=5):
        t, source_t = a ^ b, source_a ^ source_b
        require((u ^ a ^ t) == (u ^ b), "两个计算器的无干预行为必须相同")
        target = u ^ source_b
        cell = table[a == source_a, b == source_b]
        cell["n"] += 1
        # 第一槽始终保留接收者的 a。将第二槽替换为供体保存的 b 或 t。
        cell["B"] += ((u ^ source_b) == target)
        cell["t"] += ((u ^ a ^ source_t) == target)
    print("按供体和接收者 A/B 是否相同分组，检查交换第二槽后能否输出反事实答案")
    for (same_a, same_b), cell in sorted(table.items(), reverse=True):
        early, late = (Fraction(cell[key], cell["n"]) for key in ("B", "t"))
        print(f"  A{'同' if same_a else '异'} B{'同' if same_b else '异'} | 缓存 B 得 {early}，缓存 t 得 {late}")
        require(early == 1 and late == int(same_a), "交换对照不符")


if __name__ == "__main__":
    require(audit(1) == (3, 3, 2, None), "G4 结果不符")
    require(audit(3) == (10395, 3, 720, Fraction(3, 4)), "G12 结果不符")
    check_channels()
    check_witness()
    check_swap()
    print("核验通过。以上均为代数、观测通道或指定计算器的性质，未经神经网络训练。")
