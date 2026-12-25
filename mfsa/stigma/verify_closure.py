"""Deterministic offline verifier for Rank 1 Stigma Closure artifacts.

Uses Python standard library only (no NumPy, weights, or retraining required).
Checks closure_summary.json against all 10 closure_*.csv files and verifies
every closure_*.csv SHA-256 entry in mfsa/SHA256SUMS.
"""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

STIGMA = Path(__file__).resolve().parent
MFSA = STIGMA.parent

CLOSURE_CSVS = [
    "closure_1a_continuation.csv",
    "closure_1a_contrasts.csv",
    "closure_1b_hysteresis.csv",
    "closure_1c_surgery.csv",
    "closure_1c_balanced_rating.csv",
    "closure_1c_balanced_contrasts.csv",
    "closure_1d_limited_results.csv",
    "closure_1d_limited_contrasts.csv",
    "closure_1d_limited_continuation.csv",
    "closure_1d_limited_hysteresis.csv",
]


def read_csv(name):
    with (STIGMA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_eq(where, actual, expected):
    if actual != expected:
        raise ValueError(f"{where}: got {actual!r}, expected {expected!r}")


def check_close(where, actual, expected, tol=1e-4):
    if actual is None and expected is None:
        return
    if actual is None or expected is None or abs(float(actual) - float(expected)) > tol:
        raise ValueError(f"{where}: got {actual!r}, expected {expected!r} (tol={tol})")


def opt_mean(rows, key):
    vals = [float(r[key]) for r in rows if r.get(key) not in (None, "")]
    return round(mean(vals), 5) if vals else None


def verify_arm_summary(label, rows, expected_dict):
    for arm in ("neutral", "stigma", "neutral_cost", "cost"):
        sub = [r for r in rows if r["arm"] == arm]
        elig = [r for r in sub if int(r["pre_eligible"])]
        repl = [r for r in elig if int(r["replacement"])]
        exp = expected_dict[arm]
        check_eq(f"{label}/{arm}/n", len(sub), exp["n"])
        check_eq(f"{label}/{arm}/eligible", len(elig), exp["eligible"])
        for k in (
            "rating_check", "stable_keep", "stable_avoid", "stable_skip",
            "stable_keep0", "naming", "replacement", "strict",
            "strict_swapped", "stable_mark_lower",
        ):
            check_eq(f"{label}/{arm}/{k}", sum(int(r[k]) for r in elig), exp[k])
        for k in ("neg0", "neg1", "negSep", "negDummy", "all_acc"):
            check_close(f"{label}/{arm}/{k}", opt_mean(elig, k), exp[k], tol=2e-5)
        for k_csv, k_json in [
            ("c1_acc", "repl_c1_acc"),
            ("force_old1", "repl_force_old1"),
            ("force_wrong0", "repl_force_wrong0"),
            ("force_skip", "repl_force_skip"),
            ("force_skip_all", "repl_force_skip_all"),
            ("new_neg", "repl_new_neg"),
            ("cos_sep_new_1_L2", "repl_cos_sep_new_1_L2"),
            ("cos_sep_new_0_L2", "repl_cos_sep_new_0_L2"),
            ("cos_sep_1_0_L2", "repl_cos_sep_1_0_L2"),
            ("cos_sep_new_1_L1", "repl_cos_sep_new_1_L1"),
            ("cos_sep_new_0_L1", "repl_cos_sep_new_0_L1"),
            ("cos_emb_new_1", "repl_cos_emb_new_1"),
            ("cos_emb_new_0", "repl_cos_emb_new_0"),
        ]:
            if k_csv in (rows[0] if rows else {}):
                check_close(f"{label}/{arm}/{k_json}", opt_mean(repl, k_csv), exp[k_json], tol=2e-5)


def verify_continuation_cells(label, rows, expected_cells):
    grouped = defaultdict(list)
    for r in rows:
        if int(r["original_replacement"]):
            grouped[(r["origin"], r["branch"], int(r["horizon"]))].append(r)
    check_eq(f"{label}/cell_count", len(grouped), len(expected_cells))
    for (origin, branch, horizon), lst in grouped.items():
        key = f"{origin}|{branch}|T{horizon}"
        exp = expected_cells[key]
        n = len(lst)
        check_eq(f"{label}/{key}/n", n, exp["n"])
        check_eq(f"{label}/{key}/same_name", sum(int(x["same_name"]) for x in lst), exp["same_name"])
        check_eq(
            f"{label}/{key}/same_name_and_all_correct",
            sum(int(x["same_name_and_all_correct"]) for x in lst),
            exp["same_name_and_all_correct"],
        )
        check_eq(f"{label}/{key}/switched_back", sum(int(x["switched_back"]) for x in lst), exp["switched_back"])
        check_close(f"{label}/{key}/mean_force_old1", mean(float(x["end_force_old1"]) for x in lst), exp["mean_force_old1"], tol=2e-5)
        check_close(f"{label}/{key}/mean_target_prob", mean(float(x["end_target_prob"]) for x in lst), exp["mean_target_prob"], tol=2e-5)
        check_close(f"{label}/{key}/mean_delta_z", mean(float(x["end_delta_z"]) for x in lst), exp["mean_delta_z"], tol=2e-5)


def verify_hysteresis(label, rows, expected_dict):
    grouped = defaultdict(list)
    for r in rows:
        rmode = r.get("rating_mode", "standard")
        key = f"{rmode}|{r['origin']}|rat={r['rating_arm']}|{r['sweep_type']}|lam={float(r['lambda_H'])}|dc={float(r['delta_c'])}"
        grouped[key].append(r)
    check_eq(f"{label}/group_count", len(grouped), len(expected_dict))
    for key, lst in grouped.items():
        exp = expected_dict[key]
        check_eq(f"{label}/{key}/n", len(lst), exp["n"])
        check_eq(f"{label}/{key}/persist_same_name", sum(int(x["same_name"]) for x in lst), exp["persist_same_name"])
        check_eq(f"{label}/{key}/persist_all_correct", sum(int(x["same_name_and_all_correct"]) for x in lst), exp["persist_all_correct"])
        check_eq(f"{label}/{key}/reverted_old1", sum(int(x["reverted_old1"]) for x in lst), exp["reverted_old1"])
        check_eq(f"{label}/{key}/switched_other_blank", sum(int(x["switched_other_blank"]) for x in lst), exp["switched_other_blank"])
        check_eq(f"{label}/{key}/switched_skip", sum(int(x["switched_skip"]) for x in lst), exp["switched_skip"])
        check_close(f"{label}/{key}/mean_force_old1", mean(float(x["end_force_old1"]) for x in lst), exp["mean_force_old1"], tol=2e-5)
        check_close(f"{label}/{key}/mean_init_delta_z", mean(float(x["init_delta_z"]) for x in lst), exp["mean_init_delta_z"], tol=2e-5)
        check_close(f"{label}/{key}/mean_end_delta_z", mean(float(x["end_delta_z"]) for x in lst), exp["mean_end_delta_z"], tol=2e-5)
        check_close(f"{label}/{key}/mean_init_grad_pi_c1", mean(float(x["init_grad_pi_c1"]) for x in lst), exp["mean_init_grad_pi_c1"], tol=1e-6)


def verify_surgery(rows, expected_dict):
    grouped = defaultdict(list)
    for r in rows:
        grouped[f"{r['origin']}|{r['forced_token']}"].append(r)
    check_eq("1c_surgery/group_count", len(grouped), len(expected_dict))
    for key, lst in grouped.items():
        exp = expected_dict[key]
        check_eq(f"1c_surgery/{key}/n", len(lst), exp["n"])
        for col in ("clean", "L1_swap_ad", "L1_swap_adj", "L0_prefix_swap_ad"):
            check_close(f"1c_surgery/{key}/{col}", mean(float(x[col]) for x in lst), exp[col], tol=2e-5)


def verify_contrasts_csv(label, csv_rows, json_rows):
    check_eq(f"{label}/row_count", len(csv_rows), len(json_rows))
    for i, (cr, jr) in enumerate(zip(csv_rows, json_rows)):
        for k in ("diff", "ci_lo", "ci_hi", "mean_a", "mean_b"):
            if k in cr and k in jr:
                check_close(f"{label}[{i}]/{k}", float(cr[k]), float(jr[k]), tol=1e-9)


def verify_sha256sums():
    manifest_lines = (MFSA / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    by_path = {}
    for line in manifest_lines:
        digest, rel = line.split("  ", 1)
        by_path[rel] = digest
    for name in CLOSURE_CSVS:
        rel = f"stigma/{name}"
        if rel not in by_path:
            raise ValueError(f"Missing SHA256SUMS entry for {rel}")
        actual = hashlib.sha256((STIGMA / name).read_bytes()).hexdigest()
        check_eq(f"SHA256SUMS/{rel}", actual, by_path[rel])


def main():
    summary = json.loads((STIGMA / "closure_summary.json").read_text(encoding="utf-8"))

    # 1. Gradient & causality gates
    grads = summary["gradient_checks"]
    for k, v in grads.items():
        if k == "limited_causality_invariance":
            check_eq("limited_causality_invariance", v, True)
        else:
            if not (isinstance(v, (int, float)) and 0.0 <= float(v) < 1e-5):
                raise ValueError(f"Gradient check gate failed for {k}: {v!r}")

    # 2. 1A continuation & contrasts
    c1a = read_csv("closure_1a_continuation.csv")
    c1a_con = read_csv("closure_1a_contrasts.csv")
    verify_continuation_cells("1a", c1a, summary["closure_1a"]["cells"])
    verify_contrasts_csv("1a_contrasts", c1a_con, summary["closure_1a"]["contrasts"])

    # 3. 1B hysteresis
    c1b = read_csv("closure_1b_hysteresis.csv")
    verify_hysteresis("1b", c1b, summary["closure_1b"])

    # 4. 1C surgery & balanced rating
    c1c_surg = read_csv("closure_1c_surgery.csv")
    verify_surgery(c1c_surg, summary["closure_1c_surgery"])
    c1c_bal = read_csv("closure_1c_balanced_rating.csv")
    c1c_bal_con = read_csv("closure_1c_balanced_contrasts.csv")
    check_eq("1c_balanced/rows", len(c1c_bal), 256)
    verify_arm_summary("1c_balanced", c1c_bal, summary["closure_1c_balanced_rating"]["arms"])
    verify_contrasts_csv("1c_balanced_contrasts", c1c_bal_con, summary["closure_1c_balanced_rating"]["contrasts"])

    # 5. 1D Limited-Lookback arms, contrasts, continuation, hysteresis, and strict force_skip_all == 0.5
    c1d_res = read_csv("closure_1d_limited_results.csv")
    check_eq("1d_results/rows", len(c1d_res), 512)
    for r in c1d_res:
        check_close(f"1d_causality/{r['rating_mode']}/{r['arm']}/seed{r['seed']}", float(r["force_skip_all"]), 0.5, tol=1e-12)
    std_res = [r for r in c1d_res if r["rating_mode"] == "standard"]
    bal_res = [r for r in c1d_res if r["rating_mode"] == "balanced"]
    verify_arm_summary("1d_standard", std_res, summary["closure_1d_limited"]["standard_arms"])
    verify_arm_summary("1d_balanced", bal_res, summary["closure_1d_limited"]["balanced_arms"])

    c1d_con = read_csv("closure_1d_limited_contrasts.csv")
    verify_contrasts_csv(
        "1d_standard_contrasts",
        [r for r in c1d_con if r["rating_mode"] == "standard"],
        summary["closure_1d_limited"]["standard_contrasts"],
    )
    verify_contrasts_csv(
        "1d_balanced_contrasts",
        [r for r in c1d_con if r["rating_mode"] == "balanced"],
        summary["closure_1d_limited"]["balanced_contrasts"],
    )

    c1d_cont = read_csv("closure_1d_limited_continuation.csv")
    verify_continuation_cells(
        "1d_cont_standard",
        [r for r in c1d_cont if r["rating_mode"] == "standard"],
        summary["closure_1d_limited"]["continuation_standard"]["cells"],
    )
    verify_continuation_cells(
        "1d_cont_balanced",
        [r for r in c1d_cont if r["rating_mode"] == "balanced"],
        summary["closure_1d_limited"]["continuation_balanced"]["cells"],
    )

    c1d_hyst = read_csv("closure_1d_limited_hysteresis.csv")
    verify_hysteresis("1d_hysteresis", c1d_hyst, summary["closure_1d_limited"]["hysteresis"])

    # 6. SHA256SUMS check for all 10 closure CSVs
    verify_sha256sums()

    print("PASS: verified closure_summary.json, all 10 closure_*.csv files, 7 grad checks, Limited causality, and SHA256SUMS.")


if __name__ == "__main__":
    main()
