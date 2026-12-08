"""V9 Deep Diagnostic on top of V8 baseline (0.73804 CV / 0.74143 LB):
1. Cache clean v8 baseline OOF & Test logits (4m_v3 SegSlope005 -> MonoCubic5e-4 -> PriorShift0.15)
2. Check relaxed within-customer time-shift overlap (exact integer volumes / 1% floats for m1..m5 vs m2..m6)
3. Scan y - p_v8 residuals globally & per segment (HVC/LVC/MVC) & earning_pattern across raw + v8 + quadratic interactions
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
from scipy.special import expit
from scipy.stats import pearsonr
from sklearn.metrics import log_loss, roc_auc_score

from exp6_final_stack_and_subs import apply_prior_shift_15fold, eval_segslope_15fold
from features_v4 import CHANNELS, MONTHS_OLD_TO_NEW
from fe_v8 import add_fold_v8_features, build_features_v8_base
from step4_joint_stage2_eval import apply_monocubic, fit_monocubic_calibrator
from utils import N_SPLITS, REPEAT_SEEDS, SEED, SEG_MAP, get_cv_splits, score, set_global_determinism

set_global_determinism(SEED)
ROOT = Path(__file__).resolve().parent.parent
V5_CACHE = ROOT / "v5" / "cache"
V9_CACHE = ROOT / "v9" / "cache"

tr = pd.read_csv(ROOT / "Train.csv")
te = pd.read_csv(ROOT / "Test.csv")
raw_cols = [c for c in te.columns if c != "ID"]
y = tr["liquidity_stress_next_30d"].values
seg_tr = tr["segment"].map(SEG_MAP).values
seg_te = te["segment"].map(SEG_MAP).values
splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

# 1. Reconstruct exact v8/sub_1 baseline logits cleanly inside v9/cache
Z4_o = np.stack([np.load(V5_CACHE / f"v3_{m}_oof_logits.npy") for m in ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]], -1)
Z4_t = np.stack([np.load(V5_CACHE / f"v3_{m}_test_logits.npy") for m in ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]], -1)
so_sl, st_sl, _ = eval_segslope_15fold(Z4_o, Z4_t, y, seg_tr, seg_te, splits, lam=0.005, lam_slope=0.005)
cal_o = np.zeros_like(so_sl)
cal_t = np.zeros_like(st_sl)
for rep in range(3):
    for _, (tr_idx, va_idx) in enumerate(splits[rep]):
        p_mc = fit_monocubic_calibrator(so_sl[rep, tr_idx], y[tr_idx], lam=5e-4)
        cal_o[rep, va_idx] = apply_monocubic(so_sl[rep, va_idx], p_mc)
        cal_t[rep] += apply_monocubic(st_sl[rep], p_mc) / N_SPLITS
v8_o, v8_t, _ = apply_prior_shift_15fold(cal_o, cal_t, y, splits)
np.save(V9_CACHE / "v8_base_oof_logits.npy", v8_o)
np.save(V9_CACHE / "v8_base_test_logits.npy", v8_t)

p_v8 = np.clip(expit(v8_o.mean(axis=0)), 1e-6, 1.0 - 1e-6)
print(f"V8 Baseline Reproduction: bag_LL={log_loss(y, p_v8):.5f} | AUC={roc_auc_score(y, p_v8):.5f} | Score={score(y, p_v8):.5f}", flush=True)

# 2. Check relaxed within-customer time-window shift (lag=1..5 months across the 7 rows per customer!)
print("\n=== CHECK 2: RELAXED WITHIN-CUSTOMER TIME-SHIFT OVERLAP (VOLUMES + BAL) ===", flush=True)
static_cols = ["arpu", "age", "gender", "region", "smartphone", "segment", "earning_pattern", "x_90_d_activity_rate"]
al = pd.concat([tr[raw_cols], te[raw_cols]], ignore_index=True)
al["cid"] = al.groupby(static_cols, sort=False).ngroup()
# Build integer volume vector (7 channels) per month m6..m1: shape (70000, 6, 7)
vol_cols = [[f"{m}_{ch}_volume" for ch, _ in CHANNELS] for m in MONTHS_OLD_TO_NEW]
V = np.stack([al[cols].values.astype(np.int64) for cols in vol_cols], axis=1)  # (70000, 6, 7)
B = np.stack([al[f"{m}_daily_avg_bal"].values for m in MONTHS_OLD_TO_NEW], axis=1)  # (70000, 6)

# Sort by cid so each customer is contiguous block of 7 rows
order = np.argsort(al["cid"].values, kind="mergesort")
V_s = V[order].reshape(10000, 7, 6, 7)
B_s = B[order].reshape(10000, 7, 6)

# Check if any two rows (r1 != r2) of same customer share >= 2 consecutive months of non-zero volume vectors!
exact_2mo_matches = 0
bal_1pct_matches = 0
for r1 in range(7):
    for r2 in range(7):
        if r1 == r2:
            continue
        # Compare month k on r1 vs month l on r2 for 2-month block (k,k+1) vs (l,l+1)
        for k in range(5):
            for l in range(5):
                m_vol = np.all(V_s[:, r1, k : k + 2, :] == V_s[:, r2, l : l + 2, :], axis=(1, 2))
                # Ignore trivial all-zero blocks
                nz = (V_s[:, r1, k : k + 2, :].sum(axis=(1, 2)) > 0)
                exact_2mo_matches += int(np.sum(m_vol & nz))
                # Also 1% balance match on 2 consecutive non-zero months
                b1, b2 = B_s[:, r1, k : k + 2], B_s[:, r2, l : l + 2]
                m_bal = np.all(np.abs(b1 - b2) <= 0.01 * np.maximum(np.abs(b1), 1.0), axis=1) & (b1.min(axis=1) > 100.0)
                bal_1pct_matches += int(np.sum(m_bal))

print(f"Non-zero 2-month exact integer volume matches within same customer (10k x 42 pairs x 25 lags): {exact_2mo_matches}", flush=True)
print(f"Non-trivial 2-month within-1% balance matches within same customer: {bal_1pct_matches}", flush=True)

# 3. V8 residual scan (y - p_v8) globally & per segment (HVC/LVC/MVC) + per earning_pattern
print("\n=== CHECK 3: RESIDUAL CORRELATIONS AFTER V8 CALIBRATION (y - p_v8) ===", flush=True)
resid = y - p_v8
X_v8 = build_features_v8_base(tr[raw_cols])
cat_cols = X_v8.select_dtypes(include=["object", "string"]).columns.tolist()
for c in cat_cols:
    X_v8[c] = X_v8[c].astype("category")
tr0, va0 = splits[0][0]
_, X0_va = add_fold_v8_features(X_v8.iloc[tr0], X_v8.iloc[va0])
num_cols = [c for c in X0_va.columns if c not in cat_cols]

for sub_name, sub_mask_all in [
    ("ALL (R0F0)", np.ones(len(va0), dtype=bool)),
    ("HVC (R0F0)", tr.iloc[va0]["segment"].values == "HVC"),
    ("LVC (R0F0)", tr.iloc[va0]["segment"].values == "LVC"),
    ("MVC (R0F0)", tr.iloc[va0]["segment"].values == "MVC"),
    ("Weekly (R0F0)", tr.iloc[va0]["earning_pattern"].values == "Weekly Earner"),
]:
    hits = []
    r_sub = resid[va0][sub_mask_all]
    for c in num_cols:
        vals = np.nan_to_num(X0_va[c].values[sub_mask_all].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if vals.std() < 1e-8:
            continue
        rho, pv = pearsonr(r_sub, vals)
        hits.append((abs(rho), rho, pv, c))
    hits.sort(reverse=True)
    print(f"  {sub_name:15s} (n={sub_mask_all.sum():4d}): top 5 residual Pearson r:")
    for _, rho, pv, c in hits[:5]:
        print(f"    {c:40s}: r={rho:+.5f} (p={pv:.2e})")

# Also check OOF Prob Bin calibration AFTER v8 MonoCubic!
print("\n=== CHECK 4: V8 OOF PROB BIN CALIBRATION CHECK ===", flush=True)
bins = [0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.70, 1.0]
ll_i = -(y * np.log(p_v8) + (1 - y) * np.log(1 - p_v8))
for a, b in zip(bins[:-1], bins[1:]):
    m = (p_v8 >= a) & (p_v8 < b)
    print(f"  [{a:.2f}, {b:.2f}): n={m.sum():5d} pos_rate={y[m].mean():.4f} mean_p={p_v8[m].mean():.4f} | LL={ll_i[m].mean():.5f} share={ll_i[m].sum()/ll_i.sum():.3f}")
