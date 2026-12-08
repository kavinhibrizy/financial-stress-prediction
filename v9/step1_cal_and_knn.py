"""V9 Step 1 (~45s):
A) Higher-resolution monotonic logit calibration (MonoPoly5, MonoCubic+LocalBump, SegMonoCubic) on v8
B) Multi-scale Cosine/RBF Kernel k-NN risk model across all 15 folds (non-parametric radial family)
C) Free-weight simplex stacker (w >= 0, no forced 0.03/uniform bias) across all cached diverse families
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v6"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v8"))

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from exp6_final_stack_and_subs import apply_prior_shift_15fold, eval_segslope_15fold
from features_v4 import add_fold_scale_log_ratios, build_features_v4
from step4_joint_stage2_eval import apply_monocubic, fit_monocubic_calibrator
from utils import N_SPLITS, REPEAT_SEEDS, SEED, SEG_MAP, get_cv_splits, paired_comparison, score, set_global_determinism

set_global_determinism(SEED)
ROOT = Path(__file__).resolve().parent.parent
V5_CACHE = ROOT / "v5" / "cache"
V6_CACHE = ROOT / "v6" / "cache"
V7_CACHE = ROOT / "v7" / "cache"
V9_CACHE = ROOT / "v9" / "cache"

tr = pd.read_csv(ROOT / "Train.csv")
te = pd.read_csv(ROOT / "Test.csv")
raw_cols = [c for c in te.columns if c != "ID"]
y = tr["liquidity_stress_next_30d"].values
seg_tr = tr["segment"].map(SEG_MAP).values
seg_te = te["segment"].map(SEG_MAP).values
splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

v8_o = np.load(V9_CACHE / "v8_base_oof_logits.npy")

# --- PART A: Localized Monotone Calibration on top of v8_o (and on uncalibrated SegSlope) ---
print("=== PART A: HIGHER-RESOLUTION MONOTONE CALIBRATION ON v8 ===", flush=True)
Z4_o = np.stack([np.load(V5_CACHE / f"v3_{m}_oof_logits.npy") for m in ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]], -1)
Z4_t = np.stack([np.load(V5_CACHE / f"v3_{m}_test_logits.npy") for m in ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]], -1)
so_sl, st_sl, _ = eval_segslope_15fold(Z4_o, Z4_t, y, seg_tr, seg_te, splits, lam=0.005, lam_slope=0.005)

def eval_monocal(name, basis_fn, deriv_fn, lam=5e-4):
    cal_o = np.zeros_like(so_sl)
    for rep in range(3):
        z = so_sl[rep]
        for _, (tr_idx, va_idx) in enumerate(splits[rep]):
            Ftr = basis_fn(z[tr_idx])
            Fva = basis_fn(z[va_idx])
            grid = np.linspace(-5.5, 5.5, 120)
            dgrid = deriv_fn(grid)

            def obj(p):
                eta = p[0] + Ftr @ p[1:]
                prob = np.clip(expit(eta), 1e-7, 1.0 - 1e-7)
                return -np.mean(y[tr_idx] * np.log(prob) + (1.0 - y[tr_idx]) * np.log(1.0 - prob)) + lam * np.sum(p[2:] ** 2)

            x0 = np.zeros(1 + Ftr.shape[1]); x0[1] = 1.0
            cons = {"type": "ineq", "fun": lambda p: (dgrid @ p[1:]) - 0.20}
            res = minimize(obj, x0, method="SLSQP", constraints=cons, options={"maxiter": 400, "ftol": 1e-9})
            cal_o[rep, va_idx] = res.x[0] + Fva @ res.x[1:]
    cal_so, _, _ = apply_prior_shift_15fold(cal_o, np.zeros((3, len(te))), y, splits)
    r = paired_comparison(expit(cal_so), expit(v8_o), y, splits, name, "v8_base")
    print(f"  {name:28s} | LL={r['bag_ll']:.5f} AUC={r['bag_auc']:.5f} Score={r['bag_score']:.5f} | vs_v8: d={r['delta']:+.6f}±{r['se']:.6f} (t={r['t_stat']:+.2f}, {r['pos_repeats']}/3)", flush=True)

# 1. MonoPoly5: z, (zc/3)^2..5
def b_poly5(z):
    zc = np.clip(z, -5.0, 5.0) / 3.0
    return np.column_stack([z, zc ** 2, zc ** 3, zc ** 4, zc ** 5])
def d_poly5(g):
    gc = np.clip(g, -5.0, 5.0) / 3.0
    return np.column_stack([np.ones_like(g), (2/3)*gc, gc**2, (4/3)*(gc**3), (5/3)*(gc**4)])

# 2. MonoCubic + localized tanh bases around z=-2.5 and z=-1.5 (the [0.02, 0.20] S-bend!)
def b_cubloc(z):
    zc = np.clip(z, -5.0, 5.0) / 3.0
    return np.column_stack([z, zc ** 2, zc ** 3, np.tanh((z + 3.0) / 0.7), np.tanh((z + 1.8) / 0.7), np.tanh((z + 0.5) / 0.8)])
def d_cubloc(g):
    gc = np.clip(g, -5.0, 5.0) / 3.0
    return np.column_stack([
        np.ones_like(g), (2/3)*gc, gc**2,
        (1/0.7)*(1 - np.tanh((g+3.0)/0.7)**2),
        (1/0.7)*(1 - np.tanh((g+1.8)/0.7)**2),
        (1/0.8)*(1 - np.tanh((g+0.5)/0.8)**2),
    ])

eval_monocal("MonoPoly5_lam5e-4", b_poly5, d_poly5, 5e-4)
eval_monocal("MonoPoly5_lam2e-3", b_poly5, d_poly5, 2e-3)
eval_monocal("MonoCubLoc_lam5e-4", b_cubloc, d_cubloc, 5e-4)
eval_monocal("MonoCubLoc_lam2e-3", b_cubloc, d_cubloc, 2e-3)

# --- PART B: Multi-Scale Gaussian/Cosine k-NN Non-Parametric Model across all 15 folds ---
print("\n=== PART B: NON-PARAMETRIC RADIAL GAUSSIAN KERNEL k-NN MODEL (15 FOLDS) ===", flush=True)
t0 = time.time()
with open(V5_CACHE / "v4_fold_rankings.pkl", "rb") as f:
    fold_rankings = pickle.load(f)
X_v4 = build_features_v4(tr[raw_cols])
X_te_v4 = build_features_v4(te[raw_cols])
cat_cols = X_v4.select_dtypes(include=["object", "string"]).columns.tolist()
for c in cat_cols:
    X_v4[c] = X_v4[c].astype("category")
    X_te_v4[c] = pd.Categorical(X_te_v4[c], categories=X_v4[c].cat.categories)

knn_oof = np.zeros((3, len(tr)))
knn_te = np.zeros((3, len(te)))
for rep, rseed in enumerate(REPEAT_SEEDS):
    for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
        X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
        cols30 = [c for c in fold_rankings[(rep, fold)] if c not in cat_cols][:30]
        ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
        O_tr = ohe.fit_transform(X_tr[cat_cols]).astype(np.float32) * 0.5
        O_va = ohe.transform(X_va[cat_cols]).astype(np.float32) * 0.5
        O_te = ohe.transform(X_te[cat_cols]).astype(np.float32) * 0.5
        qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=rseed + fold)
        qt.fit(pd.concat([X_tr[cols30], X_te[cols30]], ignore_index=True))
        U_tr = np.hstack([qt.transform(X_tr[cols30]).astype(np.float32), O_tr])
        U_va = np.hstack([qt.transform(X_va[cols30]).astype(np.float32), O_va])
        U_te = np.hstack([qt.transform(X_te[cols30]).astype(np.float32), O_te])
        # L2 normalize for fast cosine/Euclidean similarity
        U_tr /= np.maximum(np.linalg.norm(U_tr, axis=1, keepdims=True), 1e-6)
        U_va /= np.maximum(np.linalg.norm(U_va, axis=1, keepdims=True), 1e-6)
        U_te /= np.maximum(np.linalg.norm(U_te, axis=1, keepdims=True), 1e-6)

        y_tr_f = y[tr_idx].astype(np.float32)
        prior = float(y_tr_f.mean())

        def _kernel_pred(U_q, k_top=250, temp=15.0):
            out_p = np.empty(len(U_q), dtype=np.float32)
            for s in range(0, len(U_q), 2000):
                sims = U_q[s : s + 2000] @ U_tr.T  # (B, 32000)
                idx_top = np.argpartition(-sims, k_top, axis=1)[:, :k_top]
                row_i = np.arange(len(sims))[:, None]
                top_sims = sims[row_i, idx_top]
                w = np.exp(temp * (top_sims - top_sims.max(axis=1, keepdims=True)))
                # Bayesian smoothing with 10 pseudo-counts at prior
                num = (w * y_tr_f[idx_top]).sum(axis=1) + 10.0 * prior
                den = w.sum(axis=1) + 10.0
                out_p[s : s + 2000] = num / den
            return logit(np.clip(out_p, 1e-6, 1.0 - 1e-6))

        knn_oof[rep, va_idx] = 0.5 * _kernel_pred(U_va, 250, 14.0) + 0.5 * _kernel_pred(U_va, 800, 10.0)
        knn_te[rep] += (0.5 * _kernel_pred(U_te, 250, 14.0) + 0.5 * _kernel_pred(U_te, 800, 10.0)) / N_SPLITS

p_knn = expit(knn_oof.mean(axis=0))
print(f"Kernel k-NN (15 folds in {time.time()-t0:.1f}s): LL={log_loss(y, p_knn):.5f} AUC={roc_auc_score(y, p_knn):.5f} Score={score(y, p_knn):.5f}", flush=True)
np.save(V9_CACHE / "knn_oof_logits.npy", knn_oof)
np.save(V9_CACHE / "knn_test_logits.npy", knn_te)

# --- PART C: Free-Weight (w >= 0) Simplex Stacker over ALL diverse cached families ---
print("\n=== PART C: FREE-WEIGHT (w>=0) SIMPLEX STACKER OVER ALL DIVERSE FAMILIES ===", flush=True)
cand_list = [
    ("LinLGB_10s", np.load(V5_CACHE / "p2a_LinLGB_30_10s_oof_logits.npy"), np.load(V5_CACHE / "p2a_LinLGB_30_10s_test_logits.npy")),
    ("PLR_35_10s", np.load(V5_CACHE / "p2a_PLR_35_10s_oof_logits.npy"), np.load(V5_CACHE / "p2a_PLR_35_10s_test_logits.npy")),
    ("V4_XGB1", np.load(V5_CACHE / "v3_V4_XGB1_oof_logits.npy"), np.load(V5_CACHE / "v3_V4_XGB1_test_logits.npy")),
    ("V4_LGB2_10s", np.load(V5_CACHE / "p2a_V4_LGB2_10s_oof_logits.npy"), np.load(V5_CACHE / "p2a_V4_LGB2_10s_test_logits.npy")),
    ("PLR45_5s", np.load(V7_CACHE / "PLR45_5s_oof_logits.npy"), np.load(V7_CACHE / "PLR45_5s_test_logits.npy")),
    ("CatBoost_d2", np.load(V6_CACHE / "exp3_CatBoost_d2_oof_logits.npy"), np.load(V6_CACHE / "exp3_CatBoost_d2_test_logits.npy")),
    ("TabM_k32", np.load(V5_CACHE / "p2d_TabM_oof_logits.npy"), np.load(V5_CACHE / "p2d_TabM_test_logits.npy")),
    ("EBM_35", np.load(V5_CACHE / "v3_EBM_35_oof_logits.npy"), np.load(V5_CACHE / "v3_EBM_35_test_logits.npy")),
    ("Kernel_kNN", knn_oof, knn_te),
]
mnames = [c[0] for c in cand_list]
Zo_all = np.stack([c[1] for c in cand_list], -1)
Zt_all = np.stack([c[2] for c in cand_list], -1)

def fit_free_segslope(Z, y_f, seg_f, lam_w=0.001, lam_a=0.005):
    M = Z.shape[1]
    masks = [(seg_f == s) for s in (0, 1, 2)]
    def obj(p):
        w, b0, d, a = p[:M], p[M], p[M+1:M+4], p[M+4:M+7]
        base = Z @ w
        eta = np.empty_like(base)
        for s in (0, 1, 2):
            eta[masks[s]] = b0 + d[s] + (1.0 + a[s]) * base[masks[s]]
        prob = np.clip(expit(eta), 1e-7, 1.0 - 1e-7)
        return -np.mean(y_f * np.log(prob) + (1.0 - y_f) * np.log(1.0 - prob)) + lam_w * np.sum(w ** 2) + 0.01 * np.sum(d ** 2) + lam_a * np.sum(a ** 2)
    x0 = np.concatenate([np.full(M, 1.0 / M), [0.0], np.zeros(3), np.zeros(3)])
    bounds = [(0.0, 1.0)] * M + [(-2.0, 2.0)] + [(-1.0, 1.0)] * 3 + [(-0.5, 0.5)] * 3
    cons = [
        {"type": "eq", "fun": lambda p: np.sum(p[:M]) - 1.0},
        {"type": "eq", "fun": lambda p: np.sum(p[M+1:M+4])},
        {"type": "eq", "fun": lambda p: np.sum(p[M+4:M+7])},
    ]
    res = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 400, "ftol": 1e-9})
    return res.x[:M], res.x[M], res.x[M+1:M+4], res.x[M+4:M+7]

for lam_w in [0.0, 0.001, 0.005]:
    fo = np.zeros((3, len(tr)))
    ws = []
    for rep in range(3):
        for _, (tr_idx, va_idx) in enumerate(splits[rep]):
            w, b0, d, a = fit_free_segslope(Zo_all[rep, tr_idx], y[tr_idx], seg_tr[tr_idx], lam_w=lam_w)
            base = Zo_all[rep, va_idx] @ w
            for s in (0, 1, 2):
                ms = (seg_tr[va_idx] == s)
                fo[rep, va_idx[ms]] = b0 + d[s] + (1.0 + a[s]) * base[ms]
            ws.append(w)
    # Apply MonoCubic + PriorShift
    co = np.zeros_like(fo)
    for rep in range(3):
        for _, (tr_idx, va_idx) in enumerate(splits[rep]):
            pmc = fit_monocubic_calibrator(fo[rep, tr_idx], y[tr_idx], lam=5e-4)
            co[rep, va_idx] = apply_monocubic(fo[rep, va_idx], pmc)
    cso, _, _ = apply_prior_shift_15fold(co, np.zeros((3, len(te))), y, splits)
    r = paired_comparison(expit(cso), expit(v8_o), y, splits, f"Free9_lamw{lam_w}", "v8_base")
    print(f"  Free9_lamw={lam_w:.3f} | LL={r['bag_ll']:.5f} AUC={r['bag_auc']:.5f} Score={r['bag_score']:.5f} | vs_v8: d={r['delta']:+.6f}±{r['se']:.6f} (t={r['t_stat']:+.2f}, {r['pos_repeats']}/3)", flush=True)
    print(f"    weights: {dict(zip(mnames, np.round(np.mean(ws, 0), 4)))}", flush=True)
