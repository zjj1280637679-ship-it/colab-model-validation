"""Score saved direct/results responses offline. Run python direct/score.py.

Only complete letter arms enter the paired analysis. A, N and B are required.
No prior agent estimates or scores are used. The fine/ modules require their
original rig, key, compiled rasterizer, local recognition weights and Python
dependencies. They can regenerate the embedding caches on first use.
"""
import csv
import json
import os
import re
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
HERE = Path(__file__).resolve().parent
OUT = HERE / "score"
sys.path[:0] = [str(HERE.parent / "fine"), str(HERE.parent)]

# analysis.py acts on its arguments at import time. micro.py normally writes
# fine/private/microcontrol.csv on import. Keep all reports local to this run.
with patch.object(sys, "argv", [sys.argv[0]]):
    from analysis import stats
    import evaluate
    with patch.object(evaluate, "write"):
        from micro import *

DIALS = "EOTBWNMLJC"
JUDGES = ("arc33", "geo33", "arc17", "geo17", "arc1", "geo1", "equal1",
          "equal33", "equal17")
REQUIRED = "ANB"
CELLS = {(j, k) for j in range(16) for k in range(6)}


def read_trials():
    """Check completeness, sensor values, output alphabet and paired seeds."""
    sensor = json.loads((HERE / "inputs/sensor.json").read_text())
    if (len(sensor) != 16 or any(len(x) != 10 or any(
            type(v) is not int or not 0 <= v <= 8 for v in x) for x in sensor)):
        raise ValueError("Expected 16 ten-dial sensor vectors with levels 0..8")
    files = defaultdict(dict)
    for path in sorted((HERE / "results").glob("*.json")):
        match = re.fullmatch(r"([A-Za-z])(\d{2})_(\d)\.json", path.name)
        if not match:
            raise ValueError(f"Unexpected result filename {path}")
        a, j, k = match.groups()
        files[a][int(j), int(k)] = path
    arms = list(REQUIRED) + sorted(set(files) - set(REQUIRED))
    trials = {}
    for a in arms:
        if files[a].keys() != CELLS:
            if a in REQUIRED or files[a].keys() - CELLS:
                raise ValueError(f"Invalid or incomplete grid for {a}")
            print(f"Skipping unfinished {a} ({len(files[a])}/96)", file=sys.stderr)
            continue
        trials[a] = []
        for (j, k), path in files[a].items():
            r = json.loads(path.read_text())
            if ((r["arm"], r["display"], r["rep"]) != (a, j, k)
                    or r["source"] != sensor[j] or r["seed"] != 42100 + 37*j + k
                    or not re.fullmatch("[0-8]{5}", r["out"])):
                raise ValueError(f"Inconsistent trial {path}")
            # All seeds use the first display permutation, including repeats.
            who = int(perms[0, j])
            trials[a].append(dict(arm=a, display=j, rep=k, seed=r["seed"],
                                  who=who, id=int(ids[who]), source=r["source"],
                                  out=r["out"]))
        trials[a].sort(key=lambda r: (r["rep"], r["who"]))
        if [r["id"] for r in trials[a]] != ids.tolist() * 6:
            raise ValueError(f"Invalid target permutation for {a}")
    return trials


def build_galleries():
    # Identical gallery generation to fine/swap.py, without reading its CSVs.
    gallery = matches2.__globals__["gc"] = {}
    for size, db in ((33, bank), (17, extra())):
        for i, (pool, order) in db.items():
            gallery[size, i] = (np.stack([emb(tuple(t), -.38) for t in pool]),
                                np.stack([rig(t)[:468] for t in pool]), order)
    return gallery


def digits(values):
    return "".join(map(str, values))


@lru_cache(None)
def recognize(i, estimate):
    t = np.array(estimate, dtype=int)
    details = dict(**matches2(t, i), **one(t, i))
    # Additional same-light 33- and 17-way sensitivity checks.
    for size in (33, 17):
        vectors, _, order = galleries[size, i]
        details.update(pack(rank(1 - vectors @ emb(estimate, -.38), order),
                            f"equal{size}"))
    return details


def score_trial(trial):
    i = trial["id"]
    source = np.array(trial["source"])
    gt = par[i]
    est = source.copy()
    est[:5] = list(trial["out"])
    src_err = abs(est - source)
    gt_err = abs(est - gt)
    vertex = np.linalg.norm(rig(est)[:468] - rig(gt)[:468], axis=1)
    return dict(trial, source=digits(source), gt=digits(gt), est=digits(est),
                retain=np.mean(src_err[:5] == 0), exact5=int(not src_err[:5].any()),
                firsthit=np.mean(source[:5] == gt[:5]),
                uhit=np.mean(gt_err[:5] == 0), lhit=np.mean(gt_err[5:] == 0),
                true5=int(not gt_err[:5].any()), fullhit=np.mean(gt_err == 0),
                exact=int(not gt_err.any()), mae_source=src_err[:5].mean(),
                mae_upper=gt_err[:5].mean(), mae_full=gt_err.mean(),
                vd=vertex.mean(), rmse=np.sqrt(np.mean(vertex**2)),
                **{f"abs_source_{d}": int(e) for d, e in zip(DIALS, src_err)},
                **{f"abs_true_{d}": int(e) for d, e in zip(DIALS, gt_err)},
                **recognize(i, tuple(est)))


def write_table(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, controls):
    metrics = ["retain", "exact5", "firsthit", "uhit", "lhit", "true5",
               "fullhit", "exact", "mae_source", "mae_upper", "mae_full",
               "vd", "rmse"]
    metrics += [f"abs_{base}_{d}" for base in ("source", "true") for d in DIALS]
    metrics += [f"{j}_hit" for j in JUDGES]
    design = dict(targets=16, repeats=6, trials_per_arm=96,
                  dials=DIALS, index_base=0, display_permutation=0,
                  retain="mean upper field agreement with sensor (5 per trial)",
                  exact5="all five upper dials match sensor",
                  true5="all five upper dials match true rig",
                  exact="all ten reconstructed dials match true rig",
                  mae_source="upper vs sensor in dial steps",
                  mae_upper="upper vs true rig in dial steps",
                  mae_full="all ten vs true rig in dial steps",
                  equal="same-light recognition. equal33 and equal17 exploratory",
                  paired="B minus comparator. In stats fields A denotes comparator",
                  interval="paired percentile bootstrap over targets and repeats, 30000 draws")
    summary = dict(design=design, arms={}, paired={},
                   perfect_controls={j: sum(r[j+"_hit"] for r in controls)
                                     for j in JUDGES})
    matrices = {}
    for a, trials in rows.items():
        m = matrices[a] = {k: np.array([r[k] for r in trials], dtype=float).reshape(6, 16)
                           for k in metrics}
        counts = {k: int(round(m[k].sum() * n)) for k, n in
                  (("retain", 5), ("exact5", 1), ("firsthit", 5), ("uhit", 5),
                   ("lhit", 5), ("true5", 1), ("fullhit", 10), ("exact", 1))}
        counts.update({j: m[j+"_hit"].sum() for j in JUDGES})
        summary["arms"][a] = dict(counts=counts,
                                  means={k: v.mean() for k, v in m.items()})
        print(a, counts)
    for a in matrices:
        if a != "B":
            summary["paired"][f"B-{a}"] = {
                k: stats((matrices[a][k], matrices["B"][k])) for k in metrics}
    return summary


if __name__ == "__main__":
    responses = read_trials()
    galleries = build_galleries()
    controls = [dict(id=int(i), gt=digits(par[i]), **recognize(int(i), tuple(par[i])))
                for i in ids]
    results = {a: [score_trial(r) for r in trials] for a, trials in responses.items()}
    summary = summarize(results, controls)
    OUT.mkdir(exist_ok=True)
    write_table("raw.csv", [r for trials in results.values() for r in trials])
    write_table("controls.csv", controls)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)
                                      + "\n", encoding="utf-8")
