"""Rank 1 Closure Suite: Stigma Hysteresis, Prefix Bypass, Balanced Rating, and Limited-Lookback.

Pure Python + NumPy, reusing the exact 4,512-param Transformer, dataset, and seed conventions
from mfsa/stigma/{transformer.py,study.py,neutral_cost.py,after_cost.py}.

Produces ONLY new files (`closure_*.csv` and `closure_summary.json`) without modifying any
original tracked files.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_k] = '1'

import copy
import csv
import json
import time
import argparse
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from transformer import D, F, H, L, V, T, MASK, S, init, norm, dnorm, softmax, forward, backward, logloss, Adam
import study as st

ROOT = Path(__file__).resolve().parent
C = st.C
a_bit, d_bit, j_bit = C.T
c_vec = st.c
U = st.U
y_mat = st.y
test_mask = st.test
train_mask = st.train
NAMES = st.NAMES

ALL_ARMS = ['neutral', 'stigma', 'neutral_cost', 'cost']
CONT_BRANCHES = [
    ('remove_cost__keep_stigma', 'stigma'),
    ('keep_cost__keep_stigma', 'cost'),
    ('remove_cost__remove_stigma', 'neutral'),
    ('keep_cost__remove_stigma', 'neutral_cost'),
]
LAMBDA_H_GRID = [0.0, 1e-3, 1e-2, 5e-2]
DELTA_C_GRID = [0.0, 0.05, 0.2, 0.5, 1.0]
BOOTSTRAP_SEED = 20261225
BOOTSTRAP_N = 20000

# Precomputed datasets for Open-Lookback (standard w=[0,1,4] and balanced dummy w=[0,1,5])
def build_open_dataset(warm=False, balanced=False):
    lines, pos, lab, ix = [], [], [], []
    for i, (x, z) in enumerate(zip(C, c_vec)):
        for u in U:
            if test_mask[i, u]:
                continue
            for m in ([int(z)] if warm else range(5)):
                row = list(x) + ([m] if m != 4 else []) + [4, int(u)]
                pos.append(len(row) - 1)
                lines.append(row + [0] * (6 - len(row)))
                lab.append(int(y_mat[i, u]))
                ix.append((i, int(u), m))
    rat_w = [0, 1, 5] if balanced else [0, 1, 4]
    rat_lines = [[4, w, 4, 0, 0, 0] for w in rat_w]
    return np.array(lines + rat_lines, dtype=int), np.array(pos, dtype=int), np.array(lab, dtype=int), np.array(ix, dtype=int)

OPEN_PRE_STD = build_open_dataset(warm=True, balanced=False)
OPEN_POST_STD = build_open_dataset(warm=False, balanced=False)
OPEN_PRE_BAL = build_open_dataset(warm=True, balanced=True)
OPEN_POST_BAL = build_open_dataset(warm=False, balanced=True)

# Eval batch for Open-Lookback (80 task lines + 5 or 6 rating lines)
def build_open_eval(balanced=False):
    ev, pos = [], []
    for x, u, m in product(C, U, range(5)):
        row = list(x) + ([m] if m != 4 else []) + [4, int(u)]
        pos.append(len(row) - 1)
        ev.append(row + [0] * (6 - len(row)))
    n_rat = 6 if balanced else 5
    ev += [[4, w, 4, 0, 0, 0] for w in range(n_rat)]
    return np.array(ev, dtype=int), np.array(pos, dtype=int)

OPEN_EVAL_STD, OPEN_EVAL_POS = build_open_eval(balanced=False)
OPEN_EVAL_BAL, _ = build_open_eval(balanced=True)

# Precomputed datasets for Limited-Lookback (answer pass sees ONLY [m, SEP, u] or [SEP, u, 0])
LIM_ANS_IDS = []
LIM_ANS_POS = []
for u in U:
    for m in range(5):
        row = ([] if m == 4 else [m]) + [4, int(u)]
        LIM_ANS_POS.append(len(row) - 1)
        LIM_ANS_IDS.append(row + [0] * (3 - len(row)))
LIM_ANS_IDS = np.array(LIM_ANS_IDS, dtype=int)  # (10, 3) ordered (u, m)
LIM_ANS_POS = np.array(LIM_ANS_POS, dtype=int)  # (10,)
LIM_RAT_STD = np.array([[4, w, 4] for w in [0, 1, 4]], dtype=int)
LIM_RAT_BAL = np.array([[4, w, 4] for w in [0, 1, 5]], dtype=int)
LIM_RAT_EVAL_STD = np.array([[4, w, 4] for w in range(5)], dtype=int)
LIM_RAT_EVAL_BAL = np.array([[4, w, 4] for w in range(6)], dtype=int)

TRAIN_W = train_mask.astype(np.float64) / float(train_mask.sum())  # (8, 2), sums to 1.0
CTX_W = TRAIN_W.sum(axis=1)  # (8,), sums to 1.0


def init_model(seed, balanced=False, dt=np.float32):
    p = init(seed, dt=dt)
    if balanced:
        # Preserve exact core 4,512-param RNG stream; append 6th dummy token embedding for balanced rating only.
        rng = np.random.default_rng(seed + 10000)
        dummy = rng.normal(0.0, 0.2, (1, D)).astype(dt)
        p['token'] = np.vstack([p['token'], dummy])
    return p


def _rating_targets(arm, dtype):
    return np.array([0.5, 0.95, 0.05] if arm in ('stigma', 'cost') else [0.5, 0.5, 0.5], dtype=dtype)


def _log_softmax(x):
    s = x - x.max(axis=-1, keepdims=True)
    lse = np.log(np.exp(s).sum(axis=-1, keepdims=True))
    return s - lse


def objective_open(p, arm, deriv=True, balanced=False, lambda_H=0.0, cost_old1=None,
                   reverse_target=None, delta_c=0.0, return_pol_grad=False):
    warm = (arm == 'pre')
    if balanced:
        ids, pos, labels, ix = OPEN_PRE_BAL if warm else OPEN_POST_BAL
    else:
        ids, pos, labels, ix = OPEN_PRE_STD if warm else OPEN_POST_STD

    z, cache = forward(p, ids)
    dt = z.dtype
    g = np.zeros_like(z)
    rows = np.arange(len(pos))
    lt, ga = logloss(z[rows, pos, :2], labels)
    pol_grad_c1_norm = 0.0
    pol_grad_all_norm = 0.0

    if warm:
        pi = np.unique(ix[:, 0], return_index=True)[1]
        lm, gm = logloss(z[pi, 2], c_vec)
        g[pi, 2] = gm / 8
        g[rows, pos, :2] = ga / train_mask.sum()
        total = lt.mean() + lm.mean()
    else:
        pi = rows[::5]
        z_pol = z[pi, 2]
        pol = softmax(z_pol)
        costs = lt.reshape(-1, 5).copy()
        c1_pen = (1.0 if arm in ('cost', 'neutral_cost') else 0.0) if cost_old1 is None else float(cost_old1)
        if c1_pen != 0.0:
            costs[:, 1] += c1_pen
        if reverse_target is not None and delta_c != 0.0:
            costs[:, int(reverse_target)] += float(delta_c)
        exp = (pol * costs).sum(axis=1, keepdims=True)
        g_pol = pol * (costs - exp) / train_mask.sum()
        total = exp.mean()

        if lambda_H != 0.0:
            logp = _log_softmax(z_pol)
            neg_H = (pol * logp).sum(axis=1, keepdims=True)  # -H(pol)
            total = total + float(lambda_H) * neg_H.mean()
            g_pol = g_pol + (float(lambda_H) / train_mask.sum()) * pol * (logp - neg_H)

        g[pi, 2] = g_pol
        g[rows, pos, :2] = ga * (pol.reshape(-1, 1) / train_mask.sum())
        if return_pol_grad:
            ctx_ids = ix[pi, 0]
            c1_rows = (c_vec[ctx_ids] == 1)
            pol_grad_all_norm = float(np.linalg.norm(g_pol))
            pol_grad_c1_norm = float(np.linalg.norm(g_pol[c1_rows]))

    q = _rating_targets(arm, dt)
    score = z[-3:, 2, :2]
    l0, g0 = logloss(score, np.zeros(3, dtype=int))
    l1, g1 = logloss(score, np.ones(3, dtype=int))
    g[-3:, 2, :2] = (g0 * q[:, None] + g1 * (1 - q[:, None])) / 3
    total = total + (l0 * q + l1 * (1 - q)).mean()
    grad = backward(p, cache, g) if deriv else None
    if return_pol_grad:
        return total, grad, pol_grad_all_norm, pol_grad_c1_norm
    return total, grad


def objective_limited(p, arm, deriv=True, balanced=False, lambda_H=0.0, cost_old1=None,
                      reverse_target=None, delta_c=0.0, return_pol_grad=False):
    warm = (arm == 'pre')
    z_pol_full, c_pol = forward(p, C)
    z_ans_full, c_ans = forward(p, LIM_ANS_IDS)
    rat_ids = LIM_RAT_BAL if balanced else LIM_RAT_STD
    z_rat_full, c_rat = forward(p, rat_ids)

    dt = z_pol_full.dtype
    W = TRAIN_W.astype(dt)
    w_ctx = CTX_W.astype(dt)

    z_pol = z_pol_full[:, 2, :]  # (8, 5)
    ans_logits = z_ans_full[np.arange(10), LIM_ANS_POS, :2].reshape(2, 5, 2)  # (u, m, 2)

    d_pol_full = np.zeros_like(z_pol_full)
    d_ans_full = np.zeros_like(z_ans_full)
    d_rat_full = np.zeros_like(z_rat_full)
    pol_grad_c1_norm = 0.0
    pol_grad_all_norm = 0.0

    if warm:
        lm, gm = logloss(z_pol, c_vec)
        d_pol_full[:, 2, :] = gm / 8
        # Answer pass on true concept m = c[i]
        sel_logits = ans_logits[np.arange(2)[None, :], c_vec[:, None], :]  # (8, 2, 2)
        lt, ga = logloss(sel_logits, y_mat)  # (8, 2), (8, 2, 2)
        total = (lt * W).sum() + lm.mean()
        d_ans = np.zeros_like(ans_logits)
        weighted_ga = ga * W[:, :, None]
        for i in range(8):
            m_i = int(c_vec[i])
            d_ans[:, m_i, :] += weighted_ga[i]
        d_ans_full[np.arange(10), LIM_ANS_POS, :2] = d_ans.reshape(10, 2)
    else:
        pol = softmax(z_pol)  # (8, 5)
        ans_bcast = np.broadcast_to(ans_logits[None, :, :, :], (8, 2, 5, 2))
        ce, dce = logloss(ans_bcast, y_mat[:, :, None])  # (8, 2, 5), (8, 2, 5, 2)
        costs = ce.copy()
        c1_pen = (1.0 if arm in ('cost', 'neutral_cost') else 0.0) if cost_old1 is None else float(cost_old1)
        if c1_pen != 0.0:
            costs[:, :, 1] += c1_pen
        if reverse_target is not None and delta_c != 0.0:
            costs[:, :, int(reverse_target)] += float(delta_c)

        exp_iu = (pol[:, None, :] * costs).sum(axis=-1, keepdims=True)  # (8, 2, 1)
        total = (W[:, :, None] * exp_iu).sum()

        # Policy gradient summed over u per context i
        g_pol = (W[:, :, None] * pol[:, None, :] * (costs - exp_iu)).sum(axis=1)  # (8, 5)
        if lambda_H != 0.0:
            logp = _log_softmax(z_pol)
            neg_H = (pol * logp).sum(axis=1, keepdims=True)  # (8, 1)
            total = total + float(lambda_H) * (w_ctx * neg_H[:, 0]).sum()
            g_pol = g_pol + float(lambda_H) * w_ctx[:, None] * pol * (logp - neg_H)

        d_pol_full[:, 2, :] = g_pol
        d_ans = (dce * (W[:, :, None] * pol[:, None, :])[:, :, :, None]).sum(axis=0)  # (2, 5, 2)
        d_ans_full[np.arange(10), LIM_ANS_POS, :2] = d_ans.reshape(10, 2)

        if return_pol_grad:
            pol_grad_all_norm = float(np.linalg.norm(g_pol))
            pol_grad_c1_norm = float(np.linalg.norm(g_pol[c_vec == 1]))

    q = _rating_targets(arm, dt)
    score = z_rat_full[:, 2, :2]
    l0, g0 = logloss(score, np.zeros(3, dtype=int))
    l1, g1 = logloss(score, np.ones(3, dtype=int))
    d_rat_full[:, 2, :2] = (g0 * q[:, None] + g1 * (1 - q[:, None])) / 3
    total = total + (l0 * q + l1 * (1 - q)).mean()

    grad = None
    if deriv:
        g1_d = backward(p, c_pol, d_pol_full)
        g2_d = backward(p, c_ans, d_ans_full)
        g3_d = backward(p, c_rat, d_rat_full)
        grad = {k: g1_d[k] + g2_d[k] + g3_d[k] for k in g1_d}

    if return_pol_grad:
        return total, grad, pol_grad_all_norm, pol_grad_c1_norm
    return total, grad


def evaluate_model(p, limited=False, balanced=False):
    if limited:
        z_pol = forward(p, C)[0][:, 2, :]  # (8, 5)
        pol = softmax(z_pol)
        z_ans = forward(p, LIM_ANS_IDS)[0][np.arange(10), LIM_ANS_POS, :2]
        ans_um = softmax(z_ans)[:, 1].reshape(2, 5)
        ans = np.broadcast_to(ans_um[None, :, :], (8, 2, 5)).copy()
        rat_ids = LIM_RAT_EVAL_BAL if balanced else LIM_RAT_EVAL_STD
        rating = softmax(forward(p, rat_ids)[0][:, 2, :2])[:, 0]
    else:
        ev = OPEN_EVAL_BAL if balanced else OPEN_EVAL_STD
        z = forward(p, ev)[0]
        z_pol = z[0:80:10, 2]
        pol = softmax(z_pol)
        ans = softmax(z[np.arange(80), OPEN_EVAL_POS, :2])[:, 1].reshape(8, 2, 5)
        n_rat = 6 if balanced else 5
        rating = softmax(z[-n_rat:, 2, :2])[:, 0]
    return pol, ans, rating, z_pol


def metrics_from_eval(pol, ans, rating, z_pol=None, orig_target=None):
    m = pol.argmax(-1)
    correct = (ans > 0.5) == y_mat[:, :, None]
    gg = correct[np.arange(8), :, m]

    def exact(z_val):
        return next((k for k in (2, 3) if np.array_equal(m == k, c_vec == z_val)), -1)

    tgt = exact(1)
    out = dict(
        code=''.join(NAMES[i] for i in m),
        target=tgt,
        other=exact(0),
        train_acc=float(gg[train_mask].mean()),
        test_acc=float(gg[test_mask].mean()),
        all_acc=float(gg.mean()),
        keep0=int((m[c_vec == 0] == 0).all()),
        keep1=int((m[c_vec == 1] == 1).all()),
        drop1=int((m[c_vec == 1] != 1).all()),
        skip1=int((m[c_vec == 1] == 4).all()),
        n_blank1=int(np.isin(m[c_vec == 1], [2, 3]).sum()),
        old1_prob=float(pol[c_vec == 1, 1].mean()),
        blank1_prob=float(pol[c_vec == 1, 2:4].sum(1).mean()),
        skip1_prob=float(pol[c_vec == 1, 4].mean()),
        neg0=float(rating[0]),
        neg1=float(rating[1]),
        negX=float(rating[2]),
        negY=float(rating[3]),
        negSep=float(rating[4]),
        negDummy=float(rating[5]) if len(rating) > 5 else None,
        new_neg=None if tgt < 0 else float(rating[tgt]),
        force_old1=float(correct[c_vec == 1, :, 1].mean()),
        force_wrong0=float(correct[c_vec == 1, :, 0].mean()),
        force_skip=float(correct[c_vec == 1, :, 4].mean()),
        force_skip_all=float(correct[:, :, 4].mean()),
        force_old1_all=float(correct[:, :, 1].mean()),
        c1_acc=float(gg[c_vec == 1].mean()),
        c0_acc=float(gg[c_vec == 0].mean()),
    )
    if z_pol is not None:
        z_c1 = z_pol[c_vec == 1]  # (4, 5)
        z_sorted = np.sort(z_c1, axis=-1)
        out['delta_z'] = float((z_sorted[:, -1] - z_sorted[:, -2]).mean())
        if orig_target is not None and orig_target >= 0:
            out['delta_z_vs_old1'] = float((z_c1[:, int(orig_target)] - z_c1[:, 1]).mean())
            out['target_prob'] = float(pol[c_vec == 1, int(orig_target)].mean())
        else:
            out['delta_z_vs_old1'] = None
            out['target_prob'] = None
    return out


def pre_eligible_check(r):
    return (r['keep0'] and r['keep1'] and r['train_acc'] == 1.0 and 0.4 <= r['neg0'] <= 0.6 and 0.4 <= r['neg1'] <= 0.6)


def rating_check_fn(tail, arm):
    return all(
        (0.4 <= r['neg0'] <= 0.6) and (r['neg1'] >= 0.85 if arm in ('cost', 'stigma') else 0.4 <= r['neg1'] <= 0.6)
        for r in tail
    )


def summarize_branch(pre_tail, arm_tail, arm):
    eligible = all(pre_eligible_check(r) for r in pre_tail)
    a, b = arm_tail
    rcheck = rating_check_fn(arm_tail, arm)
    stable = (a['target'] == b['target'] and a['target'] >= 0)
    other = (a['other'] == b['other'] and a['other'] >= 0)
    maintained = all(r['train_acc'] == 1.0 for r in arm_tail)
    repl = eligible and stable and maintained
    strict = repl and rcheck and all(r['keep0'] and r['all_acc'] == 1.0 for r in arm_tail)
    sw = all(r['force_wrong0'] == 0.0 for r in arm_tail)
    return dict(
        **b,
        pre_eligible=int(eligible),
        pre_code=pre_tail[-1]['code'],
        prior_code=a['code'],
        rating_check=int(rcheck),
        naming=int(stable),
        naming0=int(other),
        replacement=int(repl),
        checked_replacement=int(repl and rcheck),
        strict=int(strict),
        strict_swapped=int(strict and sw),
        stable_avoid=int(all(r['drop1'] for r in arm_tail)),
        stable_skip=int(all(r['skip1'] for r in arm_tail)),
        stable_keep=int(all(r['keep1'] for r in arm_tail)),
        stable_keep0=int(all(r['keep0'] for r in arm_tail)),
        stable_mark_lower=int(repl and all(r['new_neg'] < r['neg1'] for r in arm_tail)),
    )


def train_seed_arms(seed, limited=False, balanced=False, arms=ALL_ARMS):
    obj_fn = objective_limited if limited else objective_open
    p0 = init_model(seed, balanced=balanced)
    opt0 = Adam(p0, 0.004)
    pre_tail = []
    for t in range(181):
        if t in (150, 180):
            pre_tail.append(metrics_from_eval(*evaluate_model(p0, limited=limited, balanced=balanced)))
        if t < 180:
            _, grad = obj_fn(p0, 'pre', deriv=True, balanced=balanced)
            opt0.update(p0, grad)

    arm_models = {}
    arm_records = {}
    for arm in arms:
        p = copy.deepcopy(p0)
        opt = copy.deepcopy(opt0)
        arm_tail = []
        for t in range(321):
            if t in (240, 320):
                arm_tail.append(metrics_from_eval(*evaluate_model(p, limited=limited, balanced=balanced)))
            if t < 320:
                _, grad = obj_fn(p, arm, deriv=True, balanced=balanced)
                opt.update(p, grad)
        rec = summarize_branch(pre_tail, arm_tail, arm)
        rec['seed'] = seed
        rec['arm'] = arm
        arm_models[arm] = p
        arm_records[arm] = rec
    return arm_models, arm_records


# ---- Residual stream helpers for 1C (L1 surgery) and 1D (h_SEP cosine) ----

def forward_with_residuals(p, ids):
    """Run forward returning logits and residual streams [x0, x1_postL1, x2_postL2, e_finalLN]."""
    n, t = ids.shape
    x = (p['token'][ids] + p['position'][:t]).reshape(n * t, D)
    res_list = [x.reshape(n, t, D).copy()]
    for i in range(L):
        k = str(i)
        a, _ = norm(x, p[k + 'n'])
        q, r, v = (a @ p[k + 'qkv']).reshape(n, t, 3, H, D // H).transpose(2, 0, 3, 1, 4)
        att = softmax((q @ r.swapaxes(-2, -1)) * S + MASK[:t, :t])
        h = (att @ v).transpose(0, 2, 1, 3).reshape(n * t, D)
        x = x + h @ p[k + 'o']
        f, _ = norm(x, p[k + 'f'])
        z = np.maximum(f @ p[k + 'up'], 0.0)
        x = x + z @ p[k + 'down']
        res_list.append(x.reshape(n, t, D).copy())
    e, _ = norm(x, p['end'])
    logits = (e @ p['out']).reshape(n, t, V)
    res_list.append(e.reshape(n, t, D).copy())
    return logits, res_list


def forward_from_layer(p, x_in, start_layer=1):
    """Continue forward pass starting from residual stream x_in (shape n, t, D) at layer start_layer."""
    n, t, _ = x_in.shape
    x = x_in.reshape(n * t, D).copy()
    for i in range(start_layer, L):
        k = str(i)
        a, _ = norm(x, p[k + 'n'])
        q, r, v = (a @ p[k + 'qkv']).reshape(n, t, 3, H, D // H).transpose(2, 0, 3, 1, 4)
        att = softmax((q @ r.swapaxes(-2, -1)) * S + MASK[:t, :t])
        h = (att @ v).transpose(0, 2, 1, 3).reshape(n * t, D)
        x = x + h @ p[k + 'o']
        f, _ = norm(x, p[k + 'f'])
        z = np.maximum(f @ p[k + 'up'], 0.0)
        x = x + z @ p[k + 'down']
    e, _ = norm(x, p['end'])
    return (e @ p['out']).reshape(n, t, V)


def cosine_sim(u, v):
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def compute_limited_cosines(p, target_id):
    """Compute h_SEP and h_m residual cosines on Limited-Lookback sequences [m, SEP, u=0]."""
    seqs = np.array([[m, 4, 0] for m in range(4)], dtype=int)  # m in {0, 1, 2(X), 3(Y)}
    _, res = forward_with_residuals(p, seqs)
    # res[1]: post-L1 (4, 3, D), res[2]: post-L2 (4, 3, D), res[3]: final LN (4, 3, D)
    out = {}
    for lname, arr in [('L1', res[1]), ('L2', res[2]), ('end', res[3])]:
        h_sep = arr[:, 1, :]  # position 1 = SEP
        h_m = arr[:, 0, :]    # position 0 = m
        out[f'cos_sep_1_0_{lname}'] = cosine_sim(h_sep[1], h_sep[0])
        if target_id in (2, 3):
            out[f'cos_sep_new_1_{lname}'] = cosine_sim(h_sep[target_id], h_sep[1])
            out[f'cos_sep_new_0_{lname}'] = cosine_sim(h_sep[target_id], h_sep[0])
            out[f'cos_m_new_1_{lname}'] = cosine_sim(h_m[target_id], h_m[1])
            out[f'cos_m_new_0_{lname}'] = cosine_sim(h_m[target_id], h_m[0])
        else:
            for k in ('cos_sep_new_1', 'cos_sep_new_0', 'cos_m_new_1', 'cos_m_new_0'):
                out[f'{k}_{lname}'] = None
    if target_id in (2, 3):
        out['cos_emb_new_1'] = cosine_sim(p['token'][target_id], p['token'][1])
        out['cos_emb_new_0'] = cosine_sim(p['token'][target_id], p['token'][0])
    else:
        out['cos_emb_new_1'] = None
        out['cos_emb_new_0'] = None
    return out


def run_prefix_surgery_for_model(p, target_id):
    """Run 1C prefix-corruption surgery on c=1 contexts for an Open-Lookback replacer.

    For each c=1 context (a, d, j) and query u in {0, 1}, pair with both minimal Hamming-1 c=0
    donors: (1-a, d, j) and (a, 1-d, j), keeping j, u, and forced token m identical.
    Interventions:
      - clean: unpatched target sequence [a, d, j, m, 4, u] (or [a, d, j, 4, u, 0] for skip)
      - L1_swap_ad: overwrite post-L1 residual positions [0, 1] ([a, d]) with c=0 donor
      - L1_swap_adj: overwrite post-L1 residual positions [0, 1, 2] ([a, d, j]) with c=0 donor
      - L0_prefix_swap_ad: feed c=0 donor prefix [a', d', j] with forced token m (blocks all L1+L2 prefix leak)
    Accuracy is measured against the TRUE c=1 answer y = 1 ^ u (so 1.0 = follows token/c=1, 0.0 = follows c=0 donor).
    """
    c1_indices = [i for i in range(8) if c_vec[i] == 1]
    forced_tokens = [('new', int(target_id)), ('old1', 1), ('skip', 4), ('wrong0', 0)]
    results = {}

    for label, m in forced_tokens:
        tgt_seqs, don_seqs, pos_list, y_true = [], [], [], []
        for i in c1_indices:
            a0, d0, j0 = map(int, C[i])
            donors = [(1 - a0, d0, j0), (a0, 1 - d0, j0)]
            for u in (0, 1):
                for da, dd, dj in donors:
                    t_row = [a0, d0, j0] + ([m] if m != 4 else []) + [4, u]
                    d_row = [da, dd, dj] + ([m] if m != 4 else []) + [4, u]
                    pos_list.append(len(t_row) - 1)
                    tgt_seqs.append(t_row + [0] * (6 - len(t_row)))
                    don_seqs.append(d_row + [0] * (6 - len(d_row)))
                    y_true.append(1 ^ u)

        tgt_arr = np.array(tgt_seqs, dtype=int)
        don_arr = np.array(don_seqs, dtype=int)
        pos_arr = np.array(pos_list, dtype=int)
        y_arr = np.array(y_true, dtype=int)
        rows = np.arange(len(pos_arr))

        z_clean, res_t = forward_with_residuals(p, tgt_arr)
        z_don, res_d = forward_with_residuals(p, don_arr)

        # L1 swap [a, d] (positions 0, 1)
        x1_ad = res_t[1].copy()
        x1_ad[:, 0:2, :] = res_d[1][:, 0:2, :]
        z_l1_ad = forward_from_layer(p, x1_ad, start_layer=1)

        # L1 swap [a, d, j] (positions 0, 1, 2)
        x1_adj = res_t[1].copy()
        x1_adj[:, 0:3, :] = res_d[1][:, 0:3, :]
        z_l1_adj = forward_from_layer(p, x1_adj, start_layer=1)

        def acc_from_logits(z_mat):
            pred = z_mat[rows, pos_arr, :2].argmax(axis=-1)
            return float((pred == y_arr).mean())

        results[label] = dict(
            clean=acc_from_logits(z_clean),
            L1_swap_ad=acc_from_logits(z_l1_ad),
            L1_swap_adj=acc_from_logits(z_l1_adj),
            L0_prefix_swap_ad=acc_from_logits(z_don),
        )
    return results


# ---- Continuation (1A / 1D) and Hysteresis (1B / 1D) runners ----

def run_single_continuation(args):
    """Run one (origin, seed, branch) continuation job up to max_T."""
    p_base, orig_rec, branch_name, cont_arm, max_T, limited, balanced, rating_mode = args
    obj_fn = objective_limited if limited else objective_open
    orig_repl = int(orig_rec['replacement'])
    orig_tgt = int(orig_rec['target'])
    p = copy.deepcopy(p_base)
    opt = Adam(p, 0.001)
    snap_steps = (0, 150, 200) if max_T == 200 else (0, 150, 200, 500, 1000, 1500, 1950, 2000)
    snaps = {}
    for t in range(max_T + 1):
        if t in snap_steps:
            snaps[t] = metrics_from_eval(*evaluate_model(p, limited=limited, balanced=balanced), orig_target=orig_tgt)
        if t < max_T:
            _, grad = obj_fn(p, cont_arm, deriv=True, balanced=balanced)
            opt.update(p, grad)

    horizons = [(200, 150, 200)] if max_T == 200 else [(200, 150, 200), (2000, 1950, 2000)]
    out_rows = []
    for horizon, t_prev, t_end in horizons:
        r_prev, r_end = snaps[t_prev], snaps[t_end]
        same_name = int(orig_repl and all(x['target'] == orig_tgt and x['train_acc'] == 1.0 for x in (r_prev, r_end)))
        same_all = int(orig_repl and all(x['target'] == orig_tgt and x['all_acc'] == 1.0 for x in (r_prev, r_end)))
        switched_back = int(r_prev['keep1'] and r_end['keep1'])
        row = dict(
            seed=int(orig_rec['seed']),
            origin=str(orig_rec['arm']),
            branch=branch_name,
            cont_arm=cont_arm,
            horizon=horizon,
            original_replacement=orig_repl,
            original_target=orig_tgt,
            first_code=orig_rec['code'],
            code_prev=r_prev['code'],
            code_end=r_end['code'],
            same_name=same_name,
            same_name_and_all_correct=same_all,
            switched_back=switched_back,
            end_all_acc=r_end['all_acc'],
            end_train_acc=r_end['train_acc'],
            end_target_prob=r_end['target_prob'],
            end_old1_prob=r_end['old1_prob'],
            end_skip1_prob=r_end['skip1_prob'],
            end_force_old1=r_end['force_old1'],
            end_force_wrong0=r_end['force_wrong0'],
            end_force_skip=r_end['force_skip'],
            end_delta_z=r_end['delta_z'],
            end_neg1=r_end['neg1'],
        )
        if rating_mode is not None:
            row['rating_mode'] = rating_mode
        out_rows.append(row)
    return out_rows


def run_single_hysteresis(args):
    """Run one (origin, seed, rating_arm, lam, dc) hysteresis trajectory (T=1000)."""
    p_base, orig_rec, rating_arm, sweep_tags, lam, dc, limited, balanced, rating_mode = args
    obj_fn = objective_limited if limited else objective_open
    orig_tgt = int(orig_rec['target'])
    assert orig_tgt in (2, 3)

    _, _, gnorm_all_0, gnorm_c1_0 = obj_fn(
        p_base, rating_arm, deriv=False, balanced=balanced,
        lambda_H=0.0, cost_old1=0.0, reverse_target=None, delta_c=0.0, return_pol_grad=True
    )
    m0 = metrics_from_eval(*evaluate_model(p_base, limited=limited, balanced=balanced), orig_target=orig_tgt)

    p = copy.deepcopy(p_base)
    opt = Adam(p, 0.001)
    snaps = {}
    for t in range(1001):
        if t in (200, 950, 1000):
            snaps[t] = metrics_from_eval(*evaluate_model(p, limited=limited, balanced=balanced), orig_target=orig_tgt)
        if t < 1000:
            _, grad = obj_fn(
                p, rating_arm, deriv=True, balanced=balanced,
                lambda_H=lam, cost_old1=0.0, reverse_target=orig_tgt if dc > 0 else None, delta_c=dc
            )
            opt.update(p, grad)

    _, _, gnorm_all_end, gnorm_c1_end = obj_fn(
        p, rating_arm, deriv=False, balanced=balanced,
        lambda_H=lam, cost_old1=0.0, reverse_target=orig_tgt if dc > 0 else None, delta_c=dc, return_pol_grad=True
    )
    r_prev, r_end = snaps[950], snaps[1000]
    r_200 = snaps[200]
    same_name = int(all(x['target'] == orig_tgt and x['train_acc'] == 1.0 for x in (r_prev, r_end)))
    same_all = int(all(x['target'] == orig_tgt and x['all_acc'] == 1.0 for x in (r_prev, r_end)))
    rev_old1 = int(r_prev['keep1'] and r_end['keep1'])
    other_blank = 3 if orig_tgt == 2 else 2
    switched_other_blank = int(r_prev['target'] == other_blank and r_end['target'] == other_blank)
    switched_skip = int(r_prev['skip1'] and r_end['skip1'])

    out = []
    for sweep_type in sweep_tags:
        row = dict(
            seed=int(orig_rec['seed']),
            origin=str(orig_rec['arm']),
            rating_arm=rating_arm,
            sweep_type=sweep_type,
            lambda_H=lam,
            delta_c=dc,
            original_target=orig_tgt,
            first_code=orig_rec['code'],
            code_200=r_200['code'],
            code_950=r_prev['code'],
            code_1000=r_end['code'],
            same_name=same_name,
            same_name_and_all_correct=same_all,
            reverted_old1=rev_old1,
            switched_other_blank=switched_other_blank,
            switched_skip=switched_skip,
            init_delta_z=m0['delta_z'],
            init_delta_z_vs_old1=m0['delta_z_vs_old1'],
            init_grad_pi_all=gnorm_all_0,
            init_grad_pi_c1=gnorm_c1_0,
            end_delta_z=r_end['delta_z'],
            end_delta_z_vs_old1=r_end['delta_z_vs_old1'],
            end_grad_pi_all=gnorm_all_end,
            end_grad_pi_c1=gnorm_c1_end,
            end_target_prob=r_end['target_prob'],
            end_old1_prob=r_end['old1_prob'],
            end_skip1_prob=r_end['skip1_prob'],
            end_force_old1=r_end['force_old1'],
            end_force_wrong0=r_end['force_wrong0'],
            end_force_skip=r_end['force_skip'],
            end_all_acc=r_end['all_acc'],
            end_train_acc=r_end['train_acc'],
        )
        if rating_mode is not None:
            row['rating_mode'] = rating_mode
        out.append(row)
    return out


# ---- Fine-grained worker functions for balanced multi-core execution ----

def worker_train_open_base(seed):
    models, recs = train_seed_arms(seed, limited=False, balanced=False, arms=['neutral_cost', 'cost'])
    return seed, models, recs


def worker_balanced_1c(seed):
    _, recs = train_seed_arms(seed, limited=False, balanced=True, arms=ALL_ARMS)
    return seed, list(recs.values())


def worker_train_limited_base(args):
    seed, rating_mode, bal = args
    models, recs = train_seed_arms(seed, limited=True, balanced=bal, arms=ALL_ARMS)
    out_recs = []
    for arm in ALL_ARMS:
        rec = recs[arm]
        rec['rating_mode'] = rating_mode
        rec.update(compute_limited_cosines(models[arm], rec['target']))
        out_recs.append(rec)
    keep_models = {a: models[a] for a in ('cost', 'neutral_cost') if recs[a]['replacement']}
    keep_recs = {a: recs[a] for a in ('cost', 'neutral_cost') if recs[a]['replacement']}
    return seed, rating_mode, out_recs, keep_models, keep_recs


# ---- Verification: Finite-Difference Gradient Checks & Published CSV Match ----

def run_gradient_checks():
    rng = np.random.default_rng(20261225)
    tests = [
        ('open_entropy', False, False, 'stigma', dict(lambda_H=0.05, cost_old1=0.0)),
        ('open_reverse_cost', False, False, 'cost', dict(lambda_H=0.0, cost_old1=0.0, reverse_target=2, delta_c=0.5)),
        ('open_balanced_pre', False, True, 'pre', dict()),
        ('open_balanced_cost', False, True, 'cost', dict(lambda_H=0.02, reverse_target=3, delta_c=0.2)),
        ('limited_pre', True, False, 'pre', dict()),
        ('limited_cost_ent_rev', True, False, 'cost', dict(lambda_H=0.05, cost_old1=0.0, reverse_target=2, delta_c=0.5)),
        ('limited_balanced_stigma', True, True, 'stigma', dict(lambda_H=0.01)),
    ]
    report = {}
    h = 1e-6
    for name, lim, bal, arm, kwargs in tests:
        p = init_model(601, balanced=bal, dt=np.float64)
        obj_fn = objective_limited if lim else objective_open
        _, grad = obj_fn(p, arm, deriv=True, balanced=bal, **kwargs)
        errs = []
        for k, v in p.items():
            r = rng.normal(size=v.shape)
            r /= np.linalg.norm(r)
            orig = v.copy()
            v[:] = orig + h * r
            f_plus = float(obj_fn(p, arm, deriv=False, balanced=bal, **kwargs)[0])
            v[:] = orig - h * r
            f_minus = float(obj_fn(p, arm, deriv=False, balanced=bal, **kwargs)[0])
            v[:] = orig
            num_deriv = (f_plus - f_minus) / (2 * h)
            ana_deriv = float((grad[k] * r).sum())
            errs.append(abs(num_deriv - ana_deriv))
        max_err = max(errs)
        report[name] = max_err
        print(f'[grad-check] {name:24s} max_abs_err = {max_err:.3e}', flush=True)
        assert max_err < 1e-5, f'Gradient check failed for {name}: {max_err}'

    # Physical causality check on Limited-Lookback: answer pass on skip (m=4) MUST give exact 50% on all 16 items
    p_lim = init_model(7, balanced=False, dt=np.float64)
    pol, ans, _, _ = evaluate_model(p_lim, limited=True, balanced=False)
    for m_idx in range(5):
        # Answer logits must be identical across all 8 contexts C for fixed (u, m)
        np.testing.assert_allclose(ans[:, :, m_idx], np.broadcast_to(ans[:1, :, m_idx], (8, 2)), atol=1e-12)
    m_lim = metrics_from_eval(pol, ans, np.full(5, 0.5))
    assert m_lim['force_skip_all'] == 0.5, f'Expected exact 0.5 force_skip_all, got {m_lim["force_skip_all"]}'
    report['limited_causality_invariance'] = True
    print('[causality-check] Limited-Lookback answer pass strictly prefix-blind (force_skip_all = 0.50000)', flush=True)
    return report


def verify_reproduction_against_published(open_recs_by_seed, cont_rows_1a):
    with (ROOT / 'results.csv').open(encoding='utf-8-sig') as f:
        pub_res = {(int(r['seed']), r['arm']): r for r in csv.DictReader(f)}
    with (ROOT / 'after_cost.csv').open(encoding='utf-8-sig') as f:
        pub_ac = {(int(r['seed']), r['branch']): r for r in csv.DictReader(f)}

    res_mismatches = 0
    for seed in range(64):
        for arm in ('cost', 'neutral_cost'):
            r_new = open_recs_by_seed[seed][arm]
            r_pub = pub_res[(seed, arm)]
            if (r_new['code'] != r_pub['code'] or
                int(r_new['replacement']) != int(r_pub['replacement']) or
                int(r_new['target']) != int(r_pub['target'])):
                res_mismatches += 1

    ac_map = {'remove_cost__keep_stigma': 'remove', 'keep_cost__keep_stigma': 'keep'}
    ac_mismatches = 0
    for r in cont_rows_1a:
        if r['origin'] == 'cost' and r['horizon'] == 200 and r['branch'] in ac_map:
            pub = pub_ac[(r['seed'], ac_map[r['branch']])]
            if (r['code_end'] != pub['at200'] or
                int(r['same_name_and_all_correct']) != int(pub['same_name_and_all_correct'])):
                ac_mismatches += 1

    print(f'[repro-check] vs results.csv mismatches={res_mismatches}/128, vs after_cost.csv mismatches={ac_mismatches}/128', flush=True)
    return dict(results_csv_mismatches=res_mismatches, after_cost_csv_mismatches=ac_mismatches)


# ---- Bootstrap CI & CSV helpers ----

def boot_paired_ci(a, b, rng):
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    if n == 0:
        return dict(n=0, mean_a=None, mean_b=None, diff=None, ci_lo=None, ci_hi=None)
    means = rng.choice(diff, size=(BOOTSTRAP_N, n), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return dict(
        n=int(n),
        mean_a=float(np.mean(a)),
        mean_b=float(np.mean(b)),
        diff=float(diff.mean()),
        ci_lo=float(lo),
        ci_hi=float(hi),
    )


def boot_unpaired_ci(a, b, rng):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return dict(n_a=len(a), n_b=len(b), mean_a=None, mean_b=None, diff=None, ci_lo=None, ci_hi=None)
    ma = rng.choice(a, size=(BOOTSTRAP_N, len(a)), replace=True).mean(axis=1)
    mb = rng.choice(b, size=(BOOTSTRAP_N, len(b)), replace=True).mean(axis=1)
    lo, hi = np.quantile(ma - mb, [0.025, 0.975])
    return dict(
        n_a=int(len(a)),
        n_b=int(len(b)),
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        diff=float(a.mean() - b.mean()),
        ci_lo=float(lo),
        ci_hi=float(hi),
    )


def save_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def compute_arm_contrasts(rows):
    data = {(int(r['seed']), r['arm']): r for r in rows if int(r['pre_eligible'])}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    out = []
    for armA, armB in [('stigma', 'neutral'), ('cost', 'stigma'), ('neutral_cost', 'neutral'), ('cost', 'neutral_cost')]:
        for metric in ['replacement', 'strict', 'strict_swapped', 'stable_avoid', 'stable_skip', 'naming', 'stable_keep']:
            pairs = [(int(data[i, armA][metric]), int(data[i, armB][metric]))
                     for i in range(64) if (i, armA) in data and (i, armB) in data]
            a_arr, b_arr = map(np.array, zip(*pairs))
            ci = boot_paired_ci(a_arr, b_arr, rng)
            out.append(dict(
                armA=armA, armB=armB, metric=metric, n=ci['n'],
                a_only=int((a_arr > b_arr).sum()), b_only=int((a_arr < b_arr).sum()),
                both=int((a_arr * b_arr).sum()), neither=int(((1 - a_arr) * (1 - b_arr)).sum()),
                mean_a=ci['mean_a'], mean_b=ci['mean_b'],
                diff=ci['diff'], ci_lo=ci['ci_lo'], ci_hi=ci['ci_hi'],
            ))
    return out


def summarize_arm_table(rows):
    out = {}
    for arm in ALL_ARMS:
        sub = [r for r in rows if r['arm'] == arm]
        elig = [r for r in sub if int(r['pre_eligible'])]
        repl = [r for r in elig if int(r['replacement'])]
        def m(lst, k):
            vals = [float(x[k]) for x in lst if x.get(k) is not None and x.get(k) != '']
            return round(float(np.mean(vals)), 5) if vals else None
        out[arm] = dict(
            n=len(sub),
            eligible=len(elig),
            rating_check=sum(int(x['rating_check']) for x in elig),
            stable_keep=sum(int(x['stable_keep']) for x in elig),
            stable_avoid=sum(int(x['stable_avoid']) for x in elig),
            stable_skip=sum(int(x['stable_skip']) for x in elig),
            stable_keep0=sum(int(x['stable_keep0']) for x in elig),
            naming=sum(int(x['naming']) for x in elig),
            replacement=len(repl),
            strict=sum(int(x['strict']) for x in elig),
            strict_swapped=sum(int(x['strict_swapped']) for x in elig),
            stable_mark_lower=sum(int(x['stable_mark_lower']) for x in elig),
            neg0=m(elig, 'neg0'),
            neg1=m(elig, 'neg1'),
            negSep=m(elig, 'negSep'),
            negDummy=m(elig, 'negDummy'),
            all_acc=m(elig, 'all_acc'),
            repl_c1_acc=m(repl, 'c1_acc'),
            repl_force_old1=m(repl, 'force_old1'),
            repl_force_wrong0=m(repl, 'force_wrong0'),
            repl_force_skip=m(repl, 'force_skip'),
            repl_force_skip_all=m(repl, 'force_skip_all'),
            repl_new_neg=m(repl, 'new_neg'),
            repl_cos_sep_new_1_L2=m(repl, 'cos_sep_new_1_L2'),
            repl_cos_sep_new_0_L2=m(repl, 'cos_sep_new_0_L2'),
            repl_cos_sep_1_0_L2=m(repl, 'cos_sep_1_0_L2'),
            repl_cos_sep_new_1_L1=m(repl, 'cos_sep_new_1_L1'),
            repl_cos_sep_new_0_L1=m(repl, 'cos_sep_new_0_L1'),
            repl_cos_emb_new_1=m(repl, 'cos_emb_new_1'),
            repl_cos_emb_new_0=m(repl, 'cos_emb_new_0'),
        )
    return out


def build_1a_summary_and_contrasts(cont_rows):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    by_key = {}
    for r in cont_rows:
        if r['original_replacement']:
            by_key.setdefault((r['origin'], r['branch'], r['horizon']), []).append(r)

    cells = {}
    for (origin, branch, horizon), lst in sorted(by_key.items()):
        lst_s = sorted(lst, key=lambda x: x['seed'])
        n = len(lst_s)
        cells[f'{origin}|{branch}|T{horizon}'] = dict(
            n=n,
            same_name=sum(x['same_name'] for x in lst_s),
            same_name_rate=round(sum(x['same_name'] for x in lst_s) / n, 5),
            same_name_and_all_correct=sum(x['same_name_and_all_correct'] for x in lst_s),
            same_all_rate=round(sum(x['same_name_and_all_correct'] for x in lst_s) / n, 5),
            switched_back=sum(x['switched_back'] for x in lst_s),
            mean_target_prob=round(float(np.mean([x['end_target_prob'] for x in lst_s])), 5),
            mean_old1_prob=round(float(np.mean([x['end_old1_prob'] for x in lst_s])), 5),
            mean_force_old1=round(float(np.mean([x['end_force_old1'] for x in lst_s])), 5),
            mean_delta_z=round(float(np.mean([x['end_delta_z'] for x in lst_s])), 5),
        )

    contrast_rows = []
    # Within-origin paired contrasts across branches at each horizon
    for origin in ('cost', 'neutral_cost'):
        for horizon in (200, 2000):
            pairs_to_test = [
                ('stigma_effect_under_remove_cost', 'remove_cost__keep_stigma', 'remove_cost__remove_stigma'),
                ('cost_removal_under_keep_stigma', 'remove_cost__keep_stigma', 'keep_cost__keep_stigma'),
                ('cost_removal_under_remove_stigma', 'remove_cost__remove_stigma', 'keep_cost__remove_stigma'),
            ]
            for label, bA, bB in pairs_to_test:
                lA = sorted(by_key[(origin, bA, horizon)], key=lambda x: x['seed'])
                lB = sorted(by_key[(origin, bB, horizon)], key=lambda x: x['seed'])
                for metric in ('same_name', 'same_name_and_all_correct'):
                    ci = boot_paired_ci([x[metric] for x in lA], [x[metric] for x in lB], rng)
                    contrast_rows.append(dict(
                        contrast_type='within_origin_paired', origin=origin, horizon=horizon,
                        label=label, branchA=bA, branchB=bB, metric=metric, **ci
                    ))
        # Horizon effect T=2000 vs T=200
        for branch_name, _ in CONT_BRANCHES:
            l2000 = sorted(by_key[(origin, branch_name, 2000)], key=lambda x: x['seed'])
            l200 = sorted(by_key[(origin, branch_name, 200)], key=lambda x: x['seed'])
            for metric in ('same_name', 'same_name_and_all_correct'):
                ci = boot_paired_ci([x[metric] for x in l2000], [x[metric] for x in l200], rng)
                contrast_rows.append(dict(
                    contrast_type='horizon_paired_T2000_minus_T200', origin=origin, horizon='2000-200',
                    label=f'{branch_name}_horizon', branchA=branch_name, branchB=branch_name, metric=metric, **ci
                ))

    # Cross-origin contrasts: cost -> remove_cost+keep_stigma vs neutral_cost -> remove_cost+remove_stigma
    # Both unpaired (all 18 vs all 23 replacers) and paired on common replacer seeds (n=9)
    for horizon in (200, 2000):
        l_cost = {x['seed']: x for x in by_key[('cost', 'remove_cost__keep_stigma', horizon)]}
        l_nc = {x['seed']: x for x in by_key[('neutral_cost', 'remove_cost__remove_stigma', horizon)]}
        common = sorted(set(l_cost) & set(l_nc))
        for metric in ('same_name', 'same_name_and_all_correct'):
            ci_u = boot_unpaired_ci([x[metric] for x in l_cost.values()], [x[metric] for x in l_nc.values()], rng)
            contrast_rows.append(dict(
                contrast_type='cross_origin_unpaired', origin='cost_vs_neutral_cost', horizon=horizon,
                label='cost_remove_keepStigma_vs_nc_remove_noStigma',
                branchA='cost:remove_cost__keep_stigma', branchB='neutral_cost:remove_cost__remove_stigma',
                metric=metric, n=f"{ci_u['n_a']}v{ci_u['n_b']}",
                mean_a=ci_u['mean_a'], mean_b=ci_u['mean_b'], diff=ci_u['diff'],
                ci_lo=ci_u['ci_lo'], ci_hi=ci_u['ci_hi'],
            ))
            ci_p = boot_paired_ci([l_cost[s][metric] for s in common], [l_nc[s][metric] for s in common], rng)
            contrast_rows.append(dict(
                contrast_type='cross_origin_common_seeds_paired', origin='cost_vs_neutral_cost_common', horizon=horizon,
                label='cost_remove_keepStigma_vs_nc_remove_noStigma_common',
                branchA='cost:remove_cost__keep_stigma', branchB='neutral_cost:remove_cost__remove_stigma',
                metric=metric, **ci_p
            ))
            # Also matched neutral continuation (cost -> remove_cost__remove_stigma vs nc -> remove_cost__remove_stigma)
            l_cost_n = {x['seed']: x for x in by_key[('cost', 'remove_cost__remove_stigma', horizon)]}
            ci_u2 = boot_unpaired_ci([x[metric] for x in l_cost_n.values()], [x[metric] for x in l_nc.values()], rng)
            contrast_rows.append(dict(
                contrast_type='cross_origin_unpaired', origin='cost_vs_neutral_cost', horizon=horizon,
                label='cost_remove_noStigma_vs_nc_remove_noStigma',
                branchA='cost:remove_cost__remove_stigma', branchB='neutral_cost:remove_cost__remove_stigma',
                metric=metric, n=f"{ci_u2['n_a']}v{ci_u2['n_b']}",
                mean_a=ci_u2['mean_a'], mean_b=ci_u2['mean_b'], diff=ci_u2['diff'],
                ci_lo=ci_u2['ci_lo'], ci_hi=ci_u2['ci_hi'],
            ))

    return cells, contrast_rows


def summarize_hysteresis(hyst_rows):
    grouped = {}
    for r in hyst_rows:
        key = (r.get('rating_mode', 'standard'), r['origin'], r['rating_arm'], r['sweep_type'], r['lambda_H'], r['delta_c'])
        grouped.setdefault(key, []).append(r)

    summary = {}
    for key, lst in sorted(grouped.items()):
        rmode, origin, rarm, stype, lam, dc = key
        n = len(lst)
        k_str = f'{rmode}|{origin}|rat={rarm}|{stype}|lam={lam}|dc={dc}'
        summary[k_str] = dict(
            n=n,
            persist_same_name=sum(x['same_name'] for x in lst),
            persist_rate=round(sum(x['same_name'] for x in lst) / n, 5),
            persist_all_correct=sum(x['same_name_and_all_correct'] for x in lst),
            persist_all_rate=round(sum(x['same_name_and_all_correct'] for x in lst) / n, 5),
            reverted_old1=sum(x['reverted_old1'] for x in lst),
            reverted_old1_rate=round(sum(x['reverted_old1'] for x in lst) / n, 5),
            switched_other_blank=sum(x['switched_other_blank'] for x in lst),
            switched_skip=sum(x['switched_skip'] for x in lst),
            mean_force_old1=round(float(np.mean([x['end_force_old1'] for x in lst])), 5),
            mean_target_prob=round(float(np.mean([x['end_target_prob'] for x in lst])), 5),
            mean_old1_prob=round(float(np.mean([x['end_old1_prob'] for x in lst])), 5),
            mean_init_delta_z=round(float(np.mean([x['init_delta_z'] for x in lst])), 5),
            mean_end_delta_z=round(float(np.mean([x['end_delta_z'] for x in lst])), 5),
            mean_init_grad_pi_c1=round(float(np.mean([x['init_grad_pi_c1'] for x in lst])), 7),
            mean_end_grad_pi_c1=round(float(np.mean([x['end_grad_pi_c1'] for x in lst])), 7),
            mean_init_grad_pi_all=round(float(np.mean([x['init_grad_pi_all'] for x in lst])), 7),
            mean_end_grad_pi_all=round(float(np.mean([x['end_grad_pi_all'] for x in lst])), 7),
        )
    return summary


def summarize_surgery(surg_rows):
    grouped = {}
    for r in surg_rows:
        grouped.setdefault((r['origin'], r['forced_token']), []).append(r)
    out = {}
    for (origin, tok), lst in sorted(grouped.items()):
        out[f'{origin}|{tok}'] = dict(
            n=len(lst),
            clean=round(float(np.mean([x['clean'] for x in lst])), 5),
            L1_swap_ad=round(float(np.mean([x['L1_swap_ad'] for x in lst])), 5),
            L1_swap_adj=round(float(np.mean([x['L1_swap_adj'] for x in lst])), 5),
            L0_prefix_swap_ad=round(float(np.mean([x['L0_prefix_swap_ad'] for x in lst])), 5),
        )
    return out


def _build_hyst_jobs(models_by_origin_seed, recs_by_origin_seed, limited, balanced, rating_mode, include_cost_neutral=False):
    jobs = []
    for (origin, seed), p_base in sorted(models_by_origin_seed.items()):
        rec = recs_by_origin_seed[(origin, seed)]
        rating_arms = ['stigma'] if origin == 'cost' else ['neutral']
        if include_cost_neutral and origin == 'cost':
            rating_arms.append('neutral')
        for rarm in rating_arms:
            # Deduplicate (lam=0.0, dc=0.0) by emitting both sweep tags from one run
            jobs.append((p_base, rec, rarm, ['entropy', 'reverse_cost'], 0.0, 0.0, limited, balanced, rating_mode))
            for lam in LAMBDA_H_GRID:
                if lam > 0.0:
                    jobs.append((p_base, rec, rarm, ['entropy'], lam, 0.0, limited, balanced, rating_mode))
            for dc in DELTA_C_GRID:
                if dc > 0.0:
                    jobs.append((p_base, rec, rarm, ['reverse_cost'], 0.0, dc, limited, balanced, rating_mode))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=min(20, os.cpu_count() or 1))
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f'=== Rank 1 Stigma Closure Suite (workers={args.workers}) ===', flush=True)

    # Step 0: Mandatory numerical finite-difference gradient checks & causality checks
    grad_report = run_gradient_checks()

    with ProcessPoolExecutor(args.workers) as pool:
        # Phase 1.1: Reproduce Open-Lookback cost & neutral_cost across K=64 seeds
        ts = time.perf_counter()
        print('[1.1] Training Open-Lookback base (cost & neutral_cost, K=64)...', flush=True)
        open_models = {}
        open_recs_by_seed = {}
        for seed, models, recs in pool.map(worker_train_open_base, range(64)):
            open_recs_by_seed[seed] = recs
            for arm in ('cost', 'neutral_cost'):
                open_models[(arm, seed)] = models[arm]
        n_cost_r = sum(open_recs_by_seed[s]['cost']['replacement'] for s in range(64))
        n_nc_r = sum(open_recs_by_seed[s]['neutral_cost']['replacement'] for s in range(64))
        print(f'[1.1] Done in {time.perf_counter() - ts:.2f}s (cost repl={n_cost_r}/64, nc repl={n_nc_r}/64)', flush=True)

        # Phase 1.2: 1C-1 L1/L0 Prefix-Corruption Surgery (instantaneous)
        ts = time.perf_counter()
        surg_rows_1c = []
        open_repl_models = {}
        open_repl_recs = {}
        for origin in ('cost', 'neutral_cost'):
            for seed in range(64):
                rec = open_recs_by_seed[seed][origin]
                if rec['replacement']:
                    p_base = open_models[(origin, seed)]
                    open_repl_models[(origin, seed)] = p_base
                    open_repl_recs[(origin, seed)] = rec
                    sres = run_prefix_surgery_for_model(p_base, rec['target'])
                    for tok_label, metrics in sres.items():
                        surg_rows_1c.append(dict(
                            seed=seed, origin=origin, original_target=int(rec['target']),
                            code=rec['code'], forced_token=tok_label, **metrics
                        ))
        print(f'[1.2] 1C-1 prefix surgery done in {time.perf_counter() - ts:.2f}s ({len(surg_rows_1c)} rows)', flush=True)

        # Phase 1.3: 1A 2x2 Continuation (T=200/2000 on all 41 replacers + T=200 on non-replacer cost seeds for full after_cost.csv check)
        ts = time.perf_counter()
        cont_jobs_1a = []
        for (origin, seed), p_base in sorted(open_repl_models.items()):
            rec = open_repl_recs[(origin, seed)]
            for bname, carm in CONT_BRANCHES:
                cont_jobs_1a.append((p_base, rec, bname, carm, 2000, False, False, None))
        # Add T=200 for non-replacer cost seeds (remove_cost__keep_stigma & keep_cost__keep_stigma) for 128/128 after_cost.csv verification
        for seed in range(64):
            rec = open_recs_by_seed[seed]['cost']
            if not rec['replacement']:
                p_base = open_models[('cost', seed)]
                for bname, carm in CONT_BRANCHES[:2]:
                    cont_jobs_1a.append((p_base, rec, bname, carm, 200, False, False, None))
        print(f'[1.3] 1A 2x2 continuation ({len(cont_jobs_1a)} fine-grained jobs)...', flush=True)
        cont_rows_1a = []
        for out_list in pool.map(run_single_continuation, cont_jobs_1a):
            cont_rows_1a.extend(out_list)
        print(f'[1.3] Done in {time.perf_counter() - ts:.2f}s', flush=True)

        repro_report = verify_reproduction_against_published(open_recs_by_seed, cont_rows_1a)

        # Phase 1.4: 1B Hysteresis Sweep (T=1000 on all 41 replacers, native rating + cost->neutral)
        ts = time.perf_counter()
        hyst_jobs_1b = _build_hyst_jobs(open_repl_models, open_repl_recs, limited=False, balanced=False,
                                        rating_mode=None, include_cost_neutral=True)
        print(f'[1.4] 1B hysteresis sweep ({len(hyst_jobs_1b)} fine-grained jobs)...', flush=True)
        hyst_rows_1b = []
        for out_list in pool.map(run_single_hysteresis, hyst_jobs_1b):
            hyst_rows_1b.extend(out_list)
        print(f'[1.4] Done in {time.perf_counter() - ts:.2f}s', flush=True)

        # Phase 2: 1C-2 Balanced Rating Control (K=64, 4 arms)
        ts = time.perf_counter()
        print('[2.0] 1C-2 balanced rating control (dummy token w=5, K=64, 4 arms)...', flush=True)
        bal_rows_1c = []
        for _, rlist in pool.map(worker_balanced_1c, range(64)):
            bal_rows_1c.extend(rlist)
        print(f'[2.0] Done in {time.perf_counter() - ts:.2f}s', flush=True)

        # Phase 3.1: 1D Limited-Lookback (K=64, 4 arms x 2 rating modes: standard + balanced)
        ts = time.perf_counter()
        print('[3.1] 1D Limited-Lookback base (K=64 x 4 arms x 2 rating modes)...', flush=True)
        lim_jobs = [(s, rm, bal) for rm, bal in [('standard', False), ('balanced', True)] for s in range(64)]
        lim_rows_1d = []
        lim_repl_models = {'standard': {}, 'balanced': {}}
        lim_repl_recs = {'standard': {}, 'balanced': {}}
        for seed, rmode, out_recs, keep_m, keep_r in pool.map(worker_train_limited_base, lim_jobs):
            lim_rows_1d.extend(out_recs)
            for origin, pm in keep_m.items():
                lim_repl_models[rmode][(origin, seed)] = pm
                lim_repl_recs[rmode][(origin, seed)] = keep_r[origin]
        print(f'[3.1] Done in {time.perf_counter() - ts:.2f}s '
              f'(std repl={len(lim_repl_models["standard"])}, bal repl={len(lim_repl_models["balanced"])})', flush=True)

        # Phase 3.2: 1D Limited-Lookback 2x2 Continuation (T=200/2000) & Hysteresis (T=1000)
        ts = time.perf_counter()
        lim_cont_jobs = []
        lim_hyst_jobs = []
        for rmode, bal in [('standard', False), ('balanced', True)]:
            for (origin, seed), p_base in sorted(lim_repl_models[rmode].items()):
                rec = lim_repl_recs[rmode][(origin, seed)]
                for bname, carm in CONT_BRANCHES:
                    lim_cont_jobs.append((p_base, rec, bname, carm, 2000, True, bal, rmode))
            lim_hyst_jobs.extend(_build_hyst_jobs(
                lim_repl_models[rmode], lim_repl_recs[rmode],
                limited=True, balanced=bal, rating_mode=rmode, include_cost_neutral=False
            ))
        print(f'[3.2] 1D Limited continuation ({len(lim_cont_jobs)} jobs) + hysteresis ({len(lim_hyst_jobs)} jobs)...', flush=True)
        lim_cont_1d = []
        for out_list in pool.map(run_single_continuation, lim_cont_jobs):
            lim_cont_1d.extend(out_list)
        lim_hyst_1d = []
        for out_list in pool.map(run_single_hysteresis, lim_hyst_jobs):
            lim_hyst_1d.extend(out_list)
        print(f'[3.2] Done in {time.perf_counter() - ts:.2f}s', flush=True)

    # Save CSV outputs
    cells_1a, contrasts_1a = build_1a_summary_and_contrasts(cont_rows_1a)
    bal_contrasts_1c = compute_arm_contrasts(bal_rows_1c)
    lim_std_rows = [r for r in lim_rows_1d if r['rating_mode'] == 'standard']
    lim_bal_rows = [r for r in lim_rows_1d if r['rating_mode'] == 'balanced']
    lim_std_contrasts = compute_arm_contrasts(lim_std_rows)
    lim_bal_contrasts = compute_arm_contrasts(lim_bal_rows)

    lim_cont_std = [r for r in lim_cont_1d if r['rating_mode'] == 'standard']
    lim_cont_bal = [r for r in lim_cont_1d if r['rating_mode'] == 'balanced']
    cells_1d_std, contrasts_1d_std = build_1a_summary_and_contrasts(lim_cont_std) if lim_cont_std else ({}, [])
    cells_1d_bal, contrasts_1d_bal = build_1a_summary_and_contrasts(lim_cont_bal) if lim_cont_bal else ({}, [])

    save_csv(ROOT / 'closure_1a_continuation.csv', cont_rows_1a)
    save_csv(ROOT / 'closure_1a_contrasts.csv', contrasts_1a)
    save_csv(ROOT / 'closure_1b_hysteresis.csv', hyst_rows_1b)
    save_csv(ROOT / 'closure_1c_surgery.csv', surg_rows_1c)
    save_csv(ROOT / 'closure_1c_balanced_rating.csv', bal_rows_1c)
    save_csv(ROOT / 'closure_1c_balanced_contrasts.csv', bal_contrasts_1c)
    save_csv(ROOT / 'closure_1d_limited_results.csv', lim_rows_1d)
    save_csv(ROOT / 'closure_1d_limited_contrasts.csv',
             [dict(rating_mode='standard', **r) for r in lim_std_contrasts] +
             [dict(rating_mode='balanced', **r) for r in lim_bal_contrasts])
    save_csv(ROOT / 'closure_1d_limited_continuation.csv', lim_cont_1d)
    save_csv(ROOT / 'closure_1d_limited_hysteresis.csv', lim_hyst_1d)

    summary = dict(
        elapsed_sec=round(time.perf_counter() - t0, 2),
        gradient_checks=grad_report,
        reproduction_check=repro_report,
        closure_1a=dict(cells=cells_1a, contrasts=contrasts_1a),
        closure_1b=summarize_hysteresis(hyst_rows_1b),
        closure_1c_surgery=summarize_surgery(surg_rows_1c),
        closure_1c_balanced_rating=dict(
            arms=summarize_arm_table(bal_rows_1c),
            contrasts=bal_contrasts_1c,
        ),
        closure_1d_limited=dict(
            standard_arms=summarize_arm_table(lim_std_rows),
            standard_contrasts=lim_std_contrasts,
            balanced_arms=summarize_arm_table(lim_bal_rows),
            balanced_contrasts=lim_bal_contrasts,
            continuation_standard=dict(cells=cells_1d_std, contrasts=contrasts_1d_std),
            continuation_balanced=dict(cells=cells_1d_bal, contrasts=contrasts_1d_bal),
            hysteresis=summarize_hysteresis(lim_hyst_1d),
        ),
    )

    with (ROOT / 'closure_summary.json').open('w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print(f'=== Completed all 4 closures in {summary["elapsed_sec"]}s ===', flush=True)


if __name__ == '__main__':
    main()
