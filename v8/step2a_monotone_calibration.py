"""Workstream A: Test strictly monotonic / bounded smooth S-curve logit calibration on v7 across 15 folds."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from utils import N_SPLITS, REPEAT_SEEDS, SEED, SEG_MAP, get_cv_splits, paired_comparison, score, set_global_determinism

set_global_determinism(SEED)
ROOT = Path(__file__).resolve().parent.parent
V7_CACHE = ROOT / "v7" / "cache"

tr = pd.read_csv(ROOT / "Train.csv")
y = tr["liquidity_stress_next_30d"].values
seg_tr = tr["segment"].map(SEG_MAP).values
splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

v7_o = np.load(V7_CACHE / "v7_best_oof_logits.npy")


def eval_cal(name, fn_tr_va):
    oof = np.zeros_like(v7_o)
    for rep in range(3):
        z = v7_o[rep]
        for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
            oof[rep, va_idx] = fn_tr_va(z[tr_idx], y[tr_idx], seg_tr[tr_idx], z[va_idx], seg_tr[va_idx])
    res = paired_comparison(expit(oof), expit(v7_o), y, splits, name, "v7_best")
    p = np.clip(expit(oof.mean(0)), 1e-6, 1.0 - 1e-6)
    print(
        f"  {name:24s} | bag_LL={res['bag_ll']:.5f} AUC={res['bag_auc']:.5f} Score={res['bag_score']:.5f} | d={res['delta']:+.6f}±{res['se']:.6f} (t={res['t_stat']:+.2f}, {res['pos_repeats']}/3)",
        flush=True,
    )
    return oof, res


# 1. Inspect Cubic_C10 coefficients & monotonicity
print("=== INSPECTING CUBIC & BOUNDED SMOOTH S-CURVES ON v7 ===", flush=True)
coefs = []
for rep in range(3):
    z = v7_o[rep]
    for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
        Xtr = np.column_stack([z[tr_idx], (z[tr_idx] / 3.0) ** 2, (z[tr_idx] / 3.0) ** 3])
        lr = LogisticRegression(C=10.0, max_iter=500).fit(Xtr, y[tr_idx])
        coefs.append([lr.intercept_[0], *lr.coef_[0]])
print("Mean Cubic_C10 coefs [b0, z, (z/3)^2, (z/3)^3]:", np.round(np.mean(coefs, axis=0), 5))

# Test C sweep for Cubic AND Clipped Cubic (z clipped to [-4, +4] in nonlinear terms only!)
for C in [0.5, 2.0, 10.0]:
    def _cub_raw(ztr, ytr, str_, zva, sva_, c=C):
        Xtr = np.column_stack([ztr, (ztr / 3.0) ** 2, (ztr / 3.0) ** 3])
        Xva = np.column_stack([zva, (zva / 3.0) ** 2, (zva / 3.0) ** 3])
        lr = LogisticRegression(C=c, max_iter=500).fit(Xtr, ytr)
        p = np.clip(lr.predict_proba(Xva)[:, 1], 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    def _cub_clip(ztr, ytr, str_, zva, sva_, c=C):
        zc_tr = np.clip(ztr, -4.0, 4.0)
        zc_va = np.clip(zva, -4.0, 4.0)
        Xtr = np.column_stack([ztr, (zc_tr / 3.0) ** 2, (zc_tr / 3.0) ** 3])
        Xva = np.column_stack([zva, (zc_va / 3.0) ** 2, (zc_va / 3.0) ** 3])
        lr = LogisticRegression(C=c, max_iter=500).fit(Xtr, ytr)
        p = np.clip(lr.predict_proba(Xva)[:, 1], 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    eval_cal(f"Cubic_raw_C{C}", _cub_raw)
    eval_cal(f"Cubic_clip4_C{C}", _cub_clip)

# 2. Bounded smooth S-curve basis: z + w1*tanh((z+2)/1.5) + w2*tanh(z/1.5) + w3*tanh((z-1)/1.5)
# Strictly monotone constraint via constrained optimization on derivative >= 0.05 across grid!
def _mono_scurve(ztr, ytr, str_, zva, sva_, lam=1e-4):
    # Centered localized sigmoids/tanh bases covering the S-curve region [-4.5, +1.5] where 90% of LL lives
    def feats(z):
        return np.column_stack([
            z,
            np.tanh((z + 3.0) / 1.0),
            np.tanh((z + 1.8) / 0.8),
            np.tanh((z + 0.6) / 0.8),
            np.tanh((z - 0.8) / 1.0),
        ])

    Ftr = feats(ztr)
    Fva = feats(zva)
    grid = np.linspace(-8.0, 6.0, 200)
    # Derivative of feats w.r.t. z on grid
    dgrid = np.column_stack([
        np.ones_like(grid),
        (1.0 / 1.0) * (1.0 - np.tanh((grid + 3.0) / 1.0) ** 2),
        (1.0 / 0.8) * (1.0 - np.tanh((grid + 1.8) / 0.8) ** 2),
        (1.0 / 0.8) * (1.0 - np.tanh((grid + 0.6) / 0.8) ** 2),
        (1.0 / 1.0) * (1.0 - np.tanh((grid - 0.8) / 1.0) ** 2),
    ])

    def obj(p):
        b0, w = p[0], p[1:]
        eta = b0 + Ftr @ w
        prob = np.clip(expit(eta), 1e-7, 1.0 - 1e-7)
        nll = -np.mean(ytr * np.log(prob) + (1.0 - ytr) * np.log(1.0 - prob))
        return nll + lam * np.sum(w[1:] ** 2)

    x0 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    cons = {"type": "ineq", "fun": lambda p: (dgrid @ p[1:]) - 0.15}  # strictly monotone slope >= 0.15!
    res = minimize(obj, x0, method="SLSQP", constraints=cons, options={"maxiter": 400, "ftol": 1e-9})
    p = res.x
    return p[0] + Fva @ p[1:]


for lam in [1e-4, 5e-4, 2e-3, 1e-2]:
    eval_cal(f"MonoTanh_lam{lam}", lambda a, b, c, d, e, l=lam: _mono_scurve(a, b, c, d, e, lam=l))

# 3. Also test strictly monotone Cubic (df/dz >= 0.2 on [-8, +6])
def _mono_cubic(ztr, ytr, str_, zva, sva_, lam=5e-4):
    zc_tr = np.clip(ztr, -5.0, 5.0)
    zc_va = np.clip(zva, -5.0, 5.0)
    Ftr = np.column_stack([ztr, (zc_tr / 3.0) ** 2, (zc_tr / 3.0) ** 3])
    Fva = np.column_stack([zva, (zc_va / 3.0) ** 2, (zc_va / 3.0) ** 3])
    grid = np.linspace(-5.0, 5.0, 100)
    dgrid = np.column_stack([np.ones_like(grid), (2.0 / 9.0) * grid, (3.0 / 27.0) * (grid ** 2)])

    def obj(p):
        b0, w = p[0], p[1:]
        eta = b0 + Ftr @ w
        prob = np.clip(expit(eta), 1e-7, 1.0 - 1e-7)
        nll = -np.mean(ytr * np.log(prob) + (1.0 - ytr) * np.log(1.0 - prob))
        return nll + lam * np.sum(w[1:] ** 2)

    x0 = np.array([0.0, 1.0, 0.0, 0.0])
    cons = {"type": "ineq", "fun": lambda p: (dgrid @ p[1:]) - 0.20}
    res = minimize(obj, x0, method="SLSQP", constraints=cons, options={"maxiter": 400, "ftol": 1e-9})
    p = res.x
    return p[0] + Fva @ p[1:]

for lam in [1e-4, 5e-4, 2e-3]:
    eval_cal(f"MonoCubic_lam{lam}", lambda a, b, c, d, e, l=lam: _mono_cubic(a, b, c, d, e, lam=l))
