"""用标准库核对发布的 CSV、逐种子计数及部分符号映射。无需模型权重。"""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(where, actual, expected):
    if actual != expected:
        raise ValueError(f"{where} 读到 {actual!r}，预期 {expected!r}")


def groups(name, key, size, count, **filters):
    result = defaultdict(list)
    for row in read(name):
        if all(row[k] == v for k, v in filters.items()):
            result[row[key]].append(row)
    check(name + " 分组数", len(result), count)
    for label, rows in result.items():
        check(f"{name}/{label} 种子", sorted(int(r["seed"]) for r in rows), list(range(size)))
    return result


def summary(name, subsets, fields, label="group", **filters):
    table = [r for r in read(name) if all(r[k] == v for k, v in filters.items())]
    check(name + " 分组", sorted(r[label] for r in table), sorted(subsets))
    for row in table:
        arm = row[label]
        rows = subsets[arm]
        for field in fields.split():
            total = sum(int(r[field]) for r in rows)
            check(f"{name}/{arm}/{field}", total, int(row[field]))


def partitions(code, bits):
    return [{x for x, b in zip(code, bits) if b == value} for value in "01"]


def names(code, bits):
    check("符号序列长度", len(code), len(bits))
    return {(x, b) for x in "XY" for b in "01"
            if all((token == x) == (bit == b) for token, bit in zip(code, bits))}


def symbols():
    bits = "01101001"
    for path, field in [("symbol", "b"), ("transformer", "hidden_B")]:
        check(path + " B 的顺序", "".join(r[field] for r in read(path + "/contexts")), bits)
    runs = groups("symbol/checkpoints", "group", 64, 9, step="1000")
    for rows in runs.values():
        for r in rows:
            ids = r["code"].split(".")
            a, b = partitions(ids, bits)
            r["n_perfect"] = float(r["acc_all"]) == 1
            r["n_B_recoverable"] = ids != ["uniform"] and a.isdisjoint(b)
            r["n_one_ID_per_B"] = r["n_B_recoverable"] and len(a) == len(b) == 1
    summary("symbol/summary", runs, "n_perfect n_B_recoverable n_one_ID_per_B")
    pressure = groups("symbol/pressure_raw", "p_hidden", 64, 6, group="only")
    for rows in pressure.values():
        for r in rows:
            a, b = partitions(r["code"].split("."), bits)
            r["B_code"] = a.isdisjoint(b)
    summary("symbol/pressure_summary", pressure, "B_code", "p_hidden")
    print("通过  离散通信 9 组和隐藏压力 6 组")

    runs = groups("transformer/final", "group", 64, 13)
    for arm, rows in runs.items():
        for r in rows:
            code = r["code"]
            stable = names(code, bits) & names(r["prior_code"], bits)
            row = f"transformer/{arm}/{r['seed']}"
            check(row + " 稳定命名", int(r["stable_name"]), int(bool(stable)))
            check(row + " 双命名", int(r["stable_two_new"]), int(len(stable) == 2))
            check(row + " 使用新词", int(r["any_new"]), int(bool(set(code) & set("XY"))))
            r["perfect"] = r["answer_string"] == "".join(b + str(1 - int(b)) for b in bits)
    summary("transformer/summary", runs, "perfect any_new stable_name stable_two_new stable_causal_new")
    print("通过  Transformer 13 组，重新核对 832 条末期答案和命名")


def antibody():
    runs = groups("antibody/final", "kind", 32, 7)
    summary("antibody/summary", runs, "perfect24 perfect32 on_bad_new stable_exact_new stable_strict")
    matches = {(r["seed"], r["note"]): r["matches"] for r in read("antibody/counterfactuals")
               if r["group"] == "limited" and r["step"] == "400"}
    repeats = [r for r in runs["limited"] if int(r["stable_exact_new"])]
    check("稳定重复的种子", sorted(int(r["seed"]) for r in repeats), [1, 6, 24, 28])
    for r in repeats:
        seed, x = r["seed"], r["one_bad"]
        check(f"重复/{seed}", (r["valid"], r["two_bad"]), ("-", x * 2))
        for token in [x, "1"]:
            pattern = [matches[seed, word] for word in ("-", token, token * 2)]
            check(f"撤销/{seed}/{token}", pattern, ["v2", "v1", "initial"])
    for mode, count in [("selectivity", 4), ("three", 5)]:
        base = "antibody/" + mode
        subset = groups(base + "_detail", "arm", 32, count)
        summary(base + "_summary", subset,
                "perfect new_single named_any swap_any undo_any unique_any unique_pair", "arm")
    print("通过  逐条抵消、四例旧词替换和双对象两种设计")


def stigma():
    runs = groups("stigma/results", "arm", 64, 4)
    for arm, rows in runs.items():
        for r in rows:
            stable = names(r["code"], "00111100") & names(r["prior_code"], "00111100")
            named = any(b == "1" for x, b in stable)
            check(f"stigma/{arm}/{r['seed']} 命名", int(r["naming"]), int(named))
    summary("stigma/summary", runs, "naming stable_avoid stable_skip replacement strict strict_swapped",
            "arm", batch="pooled")
    paired = {(arm, r["seed"]): r for arm, rows in runs.items() for r in rows}
    for diff in read("stigma/contrasts"):
        a, b, metric = diff["armA"], diff["armB"], diff["metric"]
        differences = [int(paired[a, str(i)][metric]) - int(paired[b, str(i)][metric]) for i in range(64)]
        check(f"配对差/{a}/{b}/{metric}", mean(differences), float(diff["diff"]))
    for branch, rows in groups("stigma/after_cost", "branch", 64, 2).items():
        for r in rows:
            start = paired["cost", r["seed"]]
            check(f"续训起点/{branch}/{r['seed']}", (r["first_code"], r["original_replacement"]),
                  (start["code"], start["replacement"]))
        check(branch + " 原替换数", sum(int(r["original_replacement"]) for r in rows), 18)
        check(branch + " 保留且全对", sum(int(r["same_name_and_all_correct"]) for r in rows), 17)
    print("通过  负评与成本四分支、配对差和两路续训")


if __name__ == "__main__":
    try:
        symbols()
        antibody()
        stigma()
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as error:
        raise SystemExit(f"核验失败  {error}") from error
    print("CSV 检查完成。未重训、重放权重或重算自助法置信区间。")
