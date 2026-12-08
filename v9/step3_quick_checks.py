"""V9 Step 3 (~45s):
A) Untried 4m_10s (LinLGB_30_10s, PLR_35_10s, V4_XGB1, V4_LGB2_10s) & stacker regularization sweep (15 folds)
B) Repeat 0 stack check of SwapDAE_MLP, HGBC, Kernel_kNN on top of v8 / 4m_10s
C) Strict in-fold L2 Logistic residual correction (offset = v8) on top-correlated V4 features (globally & per segment) + MonoCubic lam sweep
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v6"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v8"))

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from exp6_final_stack_and_subs import apply_prior_shift_15fold, eval_segslope_15fold
from features_v4 import add_fold_scale_log_ratios, build_features_v4
from step4_joint_stage2_eval import (
    apply_joint_seg_monocubic,
    apply_monocubic,
    fit_joint_seg_monocubic_stacker,
    fit_monocubic_calibrator,
)
from utils import N_SPLITS, REPEAT_SEEDS, SEED, SEG_MAP, get_cv_splits, paired_comparison, score, set_global_determinism

set_global_determinism(SEED)
ROOT = Path(__file__).resolve().parent.parent
V5_CACHE = ROOT / "v5" / "cache"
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
v8_t = np.load(V9_CACHE / "v8_base_test_logits.npy")

# Load cached pools
lin10_o = np.load(V5_CACHE / "p2a_LinLGB_30_10s_oof_logits.npy")
lin10_t = np.load(V5_CACHE / "p2a_LinLGB_30_10s_test_logits.npy")
plr10_o = np.load(V5_CACHE / "p2a_PLR_35_10s_oof_logits.npy")
plr10_t = np.load(V5_CACHE / "p2a_PLR_35_10s_test_logits.npy")
xgb1_o = np.load(V5_CACHE / "v3_V4_XGB1_oof_logits.npy")
xgb1_t = np.load(V5_CACHE / "v3_V4_XGB1_test_logits.npy")
lgb10_o = np.load(V5_CACHE / "p2a_V4_LGB2_10s_oof_logits.npy")
lgb10_t = np.load(V5_CACHE / "p2a_V4_LGB2_10s_test_logits.npy")
plr45_o = np.load(V7_CACHE / "PLR45_5s_oof_logits.npy")
plr45_t = np.load(V7_CACHE / "PLR45_5s_test_logits.npy")

Z_4m10_o = np.stack([lin10_o, plr10_o, xgb1_o, lgb10_o], -1)
Z_4m10_t = np.stack([lin10_t, plr10_t, xgb1_t, lgb10_t], -1)
Z_5m10_o = np.stack([lin10_o, plr10_o, xgb1_o, lgb10_o, plr45_o], -1)
Z_5m10_t = np.stack([lin10_t, plr10_t, xgb1_t, lgb10_t, plr45_t], -1)
Z_v3_o = np.stack([np.load(V5_CACHE / f"v3_{m}_oof_logits.npy") for m in ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]], -1)
Z_v3_t = np.stack([np.load(V5_CACHE / f"v3_{m}_test_logits.npy") for m in ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]], -1)


def run_pipe_15(Z_o, Z_t, lam=0.005, lam_slope=0.005, lam_cal=5e-4, name="pipe"):
    so_sl, st_sl, info = eval_segslope_15fold(Z_o, Z_t, y, seg_tr, seg_te, splits, lam=lam, lam_slope=lam_slope)
    co = np.zeros_like(so_sl)
    ct = np.zeros_like(st_sl)
    for rep in range(3):
        for _, (tr_idx, va_idx) in enumerate(splits[rep]):
            pmc = fit_monocubic_calibrator(so_sl[rep, tr_idx], y[tr_idx], lam=lam_cal)
            co[rep, va_idx] = apply_monocubic(so_sl[rep, va_idx], pmc)
            ct[rep] += apply_monocubic(st_sl[rep], pmc) / N_SPLITS
    cso, cst, _ = apply_prior_shift_15fold(co, ct, y, splits)
    r = paired_comparison(expit(cso), expit(v8_o), y, splits, name, "v8_base")
    print(
        f"  {name:34s} | LL={r['bag_ll']:.5f} AUC={r['bag_auc']:.5f} Score={r['bag_score']:.5f} | "
        f"vs_v8: d={r['delta']:+.6f}±{r['se']:.6f} (t={r['t_stat']:+.2f}, {r['pos_repeats']}/3) | w={np.round(info['mean_w'], 3)}",
        flush=True,
    )
    return cso, cst, r


print("=== PART A: 4m_10s & STACKER REGULARIZATION SWEEP (15 FOLDS) ===", flush=True)
best_4m10_score = -1.0
best_4m10 = None
for zname, Zo, Zt in [("v3_4m", Z_v3_o, Z_v3_t), ("4m_10s", Z_4m10_o, Z_4m10_t), ("5m_10s", Z_5m10_o, Z_5m10_t)]:
    for lam, lam_sl, lam_c in [
        (0.005, 0.005, 5e-4),
        (0.001, 0.005, 5e-4),
        (0.005, 0.015, 5e-4),
        (0.015, 0.005, 5e-4),
        (0.005, 0.005, 2e-4),
        (0.005, 0.005, 1.5e-3),
    ]:
        if zname == "5m_10s" and (lam != 0.005 or lam_sl != 0.005 or lam_c != 5e-4):
            continue
        cso, cst, r = run_pipe_15(Zo, Zt, lam=lam, lam_slope=lam_sl, lam_cal=lam_c, name=f"{zname}_l{lam}_s{lam_sl}_c{lam_c}")
        if r["bag_score"] > best_4m10_score:
            best_4m10_score = r["bag_score"]
            best_4m10 = (f"{zname}_l{lam}_s{lam_sl}_c{lam_c}", cso, cst)

# Also test free-weight (w>=0) SegSlope on 4m_10s!
def eval_free4(Zo, Zt, lam_w=0.0, lam_a=0.005, name="free4"):
    M = Zo.shape[-1]
    fo = np.zeros((3, len(tr)))
    ft = np.zeros((3, len(te)))
    ws = []
    for rep in range(3):
        for _, (tr_idx, va_idx) in enumerate(splits[rep]):
            masks = [(seg_tr[tr_idx] == s) for s in (0, 1, 2)]
            Ztr = Zo[rep, tr_idx]
            ytr = y[tr_idx]
            def obj(p):
                w, b0, d, a = p[:M], p[M], p[M+1:M+4], p[M+4:M+7]
                base = Ztr @ w
                eta = np.empty_like(base)
                for s in (0, 1, 2):
                    eta[masks[s]] = b0 + d[s] + (1.0 + a[s]) * base[masks[s]]
                prob = np.clip(expit(eta), 1e-7, 1.0 - 1e-7)
                return -np.mean(ytr * np.log(prob) + (1.0 - ytr) * np.log(1.0 - prob)) + lam_w * np.sum(w ** 2) + 0.01 * np.sum(d ** 2) + lam_a * np.sum(a ** 2)
            x0 = np.concatenate([np.full(M, 1.0 / M), [0.0], np.zeros(3), np.zeros(3)])
            bounds = [(0.0, 1.0)] * M + [(-2.0, 2.0)] + [(-1.0, 1.0)] * 3 + [(-0.5, 0.5)] * 3
            cons = [
                {"type": "eq", "fun": lambda p: np.sum(p[:M]) - 1.0},
                {"type": "eq", "fun": lambda p: np.sum(p[M+1:M+4])},
                {"type": "eq", "fun": lambda p: np.sum(p[M+4:M+7])},
            ]
            res = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 400, "ftol": 1e-9})
            w, b0, d, a = res.x[:M], res.x[M], res.x[M+1:M+4], res.x[M+4:M+7]
            ws.append(w)
            bva = Zo[rep, va_idx] @ w
            bte = Zt[rep] @ w
            for s in (0, 1, 2):
                mva = seg_tr[va_idx] == s
                fo[rep, va_idx[mva]] = b0 + d[s] + (1.0 + a[s]) * bva[mva]
                mte = seg_te == s
                ft[rep, mte] += (b0 + d[s] + (1.0 + a[s]) * bte[mte]) / N_SPLITS
    co = np.zeros_like(fo)
    ct = np.zeros_like(ft)
    for rep in range(3):
        for _, (tr_idx, va_idx) in enumerate(splits[rep]):
            pmc = fit_monocubic_calibrator(fo[rep, tr_idx], y[tr_idx], lam=5e-4)
            co[rep, va_idx] = apply_monocubic(fo[rep, va_idx], pmc)
            ct[rep] += apply_monocubic(ft[rep], pmc) / N_SPLITS
    cso, cst, _ = apply_prior_shift_15fold(co, ct, y, splits)
    r = paired_comparison(expit(cso), expit(v8_o), y, splits, name, "v8_base")
    print(
        f"  {name:34s} | LL={r['bag_ll']:.5f} AUC={r['bag_auc']:.5f} Score={r['bag_score']:.5f} | "
        f"vs_v8: d={r['delta']:+.6f}±{r['se']:.6f} (t={r['t_stat']:+.2f}, {r['pos_repeats']}/3) | w={np.round(np.mean(ws, 0), 3)}",
        flush=True,
    )
    return cso, cst

eval_free4(Z_4m10_o, Z_4m10_t, lam_w=0.0, name="Free4_4m10s_lamw0")
eval_free4(Z_4m10_o, Z_4m10_t, lam_w=0.001, name="Free4_4m10s_lamw0.001")

# --- PART B: Repeat 0 Check of SwapDAE_MLP & HGBC on 4m_10s and v8_base ---
print("\n=== PART B: REPEAT 0 STACK CHECK OF SwapDAE_MLP & HGBC ===", flush=True)
swap_o0 = np.load(V9_CACHE / "rep0_SwapDAE_oof.npy")
hgbc_o0 = np.load(V9_CACHE / "rep0_HGBC_oof.npy")
knn_o = np.load(V9_CACHE / "knn_oof_logits.npy")

base_r0 = v8_o[0]
s_base_r0 = score(y, expit(base_r0))
print(f"  Rep0 v8_base : LL={log_loss(y, expit(base_r0)):.5f} AUC={roc_auc_score(y, expit(base_r0)):.5f} Score={s_base_r0:.5f}", flush=True)

for cname, co0 in [("SwapDAE_MLP", swap_o0), ("HGBC_d2", hgbc_o0), ("Kernel_kNN", knn_o[0])]:
    best_a, best_s, best_ll, best_auc = 0.0, s_base_r0, log_loss(y, expit(base_r0)), roc_auc_score(y, expit(base_r0))
    for alpha in [0.005, 0.01, 0.02, 0.03, 0.05, 0.08]:
        z_mix = (1.0 - alpha) * base_r0 + alpha * co0
        # per-fold linear intercept align for fair check
        z_cal = np.zeros_like(z_mix)
        for tr_i, va_i in splits[0]:
            # fit offset shift inside tr_i
            c_i = float(np.mean(base_r0[tr_i] - z_mix[tr_i]))
            z_cal[va_i] = z_mix[va_i] + c_i
        p_m = expit(z_cal)
        sc = score(y, p_m)
        if sc > best_s:
            best_a, best_s, best_ll, best_auc = alpha, sc, log_loss(y, p_m), roc_auc_score(y, p_m)
    print(f"  +{cname:12s} (best alpha={best_a:.3f}): LL={best_ll:.5f} AUC={best_auc:.5f} Score={best_s:.5f} (d={best_s - s_base_r0:+.6f})", flush=True)

# --- PART C: Strict In-Fold L2 Logistic Residual Correction (offset = v8_base) on Top V4 Residual Features ---
print("\n=== PART C: 15-FOLD IN-FOLD L2 RESIDUAL CORRECTION ON v8_base ===", flush=True)
t0 = time.time()
X_v4 = build_features_v4(tr[raw_cols])
cat_cols = X_v4.select_dtypes(include=["object", "string"]).columns.tolist()
num_cols_base = [c for c in X_v4.columns if c not in cat_cols]

# Pre-build fold scale log ratios and run L2 residual fit
def fit_l2_logit_offset(X_tr, y_tr, offset_tr, C=1e-3):
    """Minimize mean_NLL(y, offset + b + X @ w) + (0.5 / (N * C)) * ||w||^2."""
    n, d = X_tr.shape
    reg = 1.0 / (n * C)
    def obj_grad(params):
        b = params[0]
        w = params[1:]
        eta = offset_tr + b + X_tr @ w
        p = expit(eta)
        p_clip = np.clip(p, 1e-7, 1.0 - 1e-7)
        loss = -np.mean(y_tr * np.log(p_clip) + (1.0 - y_tr) * np.log(1.0 - p_clip)) + 0.5 * reg * np.dot(w, w)
        diff = (p - y_tr) / n
        gb = np.sum(diff)
        gw = X_tr.T @ diff + reg * w
        return loss, np.concatenate([[gb], gw])
    res = minimize(obj_grad, np.zeros(1 + d), jac=True, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-9})
    return res.x[0], res.x[1:]

for top_k, C_reg, per_seg in [
    (15, 1e-3, False),
    (30, 5e-4, False),
    (15, 2e-3, True),
    (10, 5e-3, True),
]:
    res_oof = np.zeros_like(v8_o)
    for rep in range(3):
        for _, (tr_idx, va_idx) in enumerate(splits[rep]):
            _, Xtr_f = None, None
            Xtr_df, Xva_df = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx])
            all_num = [c for c in Xtr_df.columns if c not in cat_cols]
            Xtr_raw = np.nan_to_num(Xtr_df[all_num].values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            Xva_raw = np.nan_to_num(Xva_df[all_num].values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            # Winsorize using tr_idx quantiles [0.5%, 99.5%]
            lo = np.quantile(Xtr_raw, 0.005, axis=0)
            hi = np.quantile(Xtr_raw, 0.995, axis=0)
            Xtr_raw = np.clip(Xtr_raw, lo, hi)
            Xva_raw = np.clip(Xva_raw, lo, hi)
            sc_f = StandardScaler()
            Xtr_s = sc_f.fit_transform(Xtr_raw)
            Xva_s = sc_f.transform(Xva_raw)

            off_tr = v8_o[rep, tr_idx]
            off_va = v8_o[rep, va_idx]
            resid_tr = y[tr_idx] - expit(off_tr)

            if not per_seg:
                corrs = np.abs((Xtr_s.T @ (resid_tr - resid_tr.mean())) / (len(tr_idx) * (resid_tr.std() + 1e-12)))
                sel = np.argsort(-corrs)[:top_k]
                b, w = fit_l2_logit_offset(Xtr_s[:, sel], y[tr_idx], off_tr, C=C_reg)
                res_oof[rep, va_idx] = off_va + b + Xva_s[:, sel] @ w
            else:
                out_va = np.copy(off_va)
                for s in (0, 1, 2):
                    mtr = seg_tr[tr_idx] == s
                    mva = seg_tr[va_idx] == s
                    rs = resid_tr[mtr]
                    Xs_tr = Xtr_s[mtr]
                    Xs_c = Xs_tr - Xs_tr.mean(axis=0)
                    std_c = Xs_c.std(axis=0) + 1e-8
                    corrs = np.abs((Xs_c.T @ (rs - rs.mean())) / (len(rs) * std_c * (rs.std() + 1e-12)))
                    sel = np.argsort(-corrs)[:top_k]
                    b, w = fit_l2_logit_offset(Xs_tr[:, sel], y[tr_idx][mtr], off_tr[mtr], C=C_reg)
                    out_va[mva] = off_va[mva] + b + Xva_s[mva][:, sel] @ w
                res_oof[rep, va_idx] = out_va

    rso, _, _ = apply_prior_shift_15fold(res_oof, np.zeros((3, len(te))), y, splits)
    rc = paired_comparison(expit(rso), expit(v8_o), y, splits, f"Resid_k{top_k}_C{C_reg}_seg{per_seg}", "v8_base")
    print(
        f"  Resid top_k={top_k:2d} C={C_reg:.0e} per_seg={str(per_seg):5s} | LL={rc['bag_ll']:.5f} AUC={rc['bag_auc']:.5f} Score={rc['bag_score']:.5f} | "
        f"vs_v8: d={rc['delta']:+.6f}±{rc['se']:.6f} (t={rc['t_stat']:+.2f}, {rc['pos_repeats']}/3)",
        flush=True,
    )

print(f"\nDone in {time.time() - t0:.1f}s.", flush=True)
