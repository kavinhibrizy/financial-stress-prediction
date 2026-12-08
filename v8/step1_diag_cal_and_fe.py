"""Step 1 Diagnostic:
A) Test out-of-fold non-linear S-curve logit calibration on v7 OOF (Spline / Cubic / Isotonic / Beta-Logit)
B) Screen V8 new engineered features against v7 OOF residuals (Pearson r + depth-1/depth-2 residual booster)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import pearsonr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import SplineTransformer

from fe_v8 import add_fold_v8_features, build_features_v8_base
from utils import N_SPLITS, REPEAT_SEEDS, SEED, get_cv_splits, paired_comparison, score, set_global_determinism

set_global_determinism(SEED)
ROOT = Path(__file__).resolve().parent.parent
V7_CACHE = ROOT / "v7" / "cache"

tr = pd.read_csv(ROOT / "Train.csv")
te = pd.read_csv(ROOT / "Test.csv")
raw_cols = [c for c in te.columns if c != "ID"]
y = tr["liquidity_stress_next_30d"].values
splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

v7_o = np.load(V7_CACHE / "v7_best_oof_logits.npy")

# --- PART A: Out-of-fold non-linear logit calibration on v7 ---
print("=== PART A: OOF NONLINEAR LOGIT CALIBRATION ON v7 ===", flush=True)
oof_iso = np.zeros_like(v7_o)
oof_spl = np.zeros_like(v7_o)
oof_cub = np.zeros_like(v7_o)
oof_beta = np.zeros_like(v7_o)

for rep in range(3):
    z = v7_o[rep]
    p_raw = expit(z)
    for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
        # 1. Isotonic
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1.0 - 1e-4)
        iso.fit(p_raw[tr_idx], y[tr_idx])
        pv_iso = np.clip(iso.predict(p_raw[va_idx]), 1e-6, 1.0 - 1e-6)
        oof_iso[rep, va_idx] = np.log(pv_iso / (1.0 - pv_iso))

        # 2. Penalized B-spline in logit space
        st = SplineTransformer(n_knots=8, degree=3, knots="quantile")
        S_tr = st.fit_transform(z[tr_idx, None])
        S_va = st.transform(z[va_idx, None])
        lr = LogisticRegression(C=1.0, max_iter=500)
        lr.fit(S_tr, y[tr_idx])
        pv_spl = np.clip(lr.predict_proba(S_va)[:, 1], 1e-6, 1.0 - 1e-6)
        oof_spl[rep, va_idx] = np.log(pv_spl / (1.0 - pv_spl))

        # 3. Ridge-regularized Cubic Logit: b0 + w1*z + w2*z^2 + w3*z^3
        X_cub_tr = np.column_stack([z[tr_idx], (z[tr_idx] / 3.0) ** 2, (z[tr_idx] / 3.0) ** 3])
        X_cub_va = np.column_stack([z[va_idx], (z[va_idx] / 3.0) ** 2, (z[va_idx] / 3.0) ** 3])
        lrc = LogisticRegression(C=10.0, max_iter=500)
        lrc.fit(X_cub_tr, y[tr_idx])
        pv_cub = np.clip(lrc.predict_proba(X_cub_va)[:, 1], 1e-6, 1.0 - 1e-6)
        oof_cub[rep, va_idx] = np.log(pv_cub / (1.0 - pv_cub))

        # 4. Beta calibration: a*log(p) - b*log(1-p) + c
        lp_tr = np.column_stack([np.log(np.clip(p_raw[tr_idx], 1e-6, 1.0 - 1e-6)), np.log(1.0 - np.clip(p_raw[tr_idx], 1e-6, 1.0 - 1e-6))])
        lp_va = np.column_stack([np.log(np.clip(p_raw[va_idx], 1e-6, 1.0 - 1e-6)), np.log(1.0 - np.clip(p_raw[va_idx], 1e-6, 1.0 - 1e-6))])
        lrb = LogisticRegression(C=100.0, max_iter=500)
        lrb.fit(lp_tr, y[tr_idx])
        pv_b = np.clip(lrb.predict_proba(lp_va)[:, 1], 1e-6, 1.0 - 1e-6)
        oof_beta[rep, va_idx] = np.log(pv_b / (1.0 - pv_b))

for nm, arr in [("Isotonic", oof_iso), ("Spline_C1", oof_spl), ("Cubic_C10", oof_cub), ("BetaCal", oof_beta)]:
    res = paired_comparison(expit(arr), expit(v7_o), y, splits, nm, "v7_best")
    print(f"  {nm:12s}: bag_LL={res['bag_ll']:.5f} AUC={res['bag_auc']:.5f} Score={res['bag_score']:.5f} | d={res['delta']:+.6f} ± {res['se']:.6f} (t={res['t_stat']:+.2f}, {res['pos_repeats']}/3)", flush=True)

# --- PART B: V8 New Features Residual Screen ---
print("\n=== PART B: V8 FEATURE RESIDUAL SCREEN VS v7_best ===", flush=True)
t0 = time.time()
X_v8 = build_features_v8_base(tr[raw_cols])
X_te_v8 = build_features_v8_base(te[raw_cols])
cat_cols = X_v8.select_dtypes(include=["object", "string"]).columns.tolist()
for c in cat_cols:
    X_v8[c] = X_v8[c].astype("category")
    X_te_v8[c] = pd.Categorical(X_te_v8[c], categories=X_v8[c].cat.categories)

# Compute fold-safe v8 features on R0F0 for correlation check, then 15-fold residual LGBM
tr_idx0, va_idx0 = splits[0][0]
X0_tr, X0_va, _ = add_fold_v8_features(X_v8.iloc[tr_idx0], X_v8.iloc[va_idx0], X_te_v8)
v8_new_cols = [c for c in X0_va.columns if c.startswith("v8_") or c.endswith("_seg_z") or "_log_m1" in c]
print(f"Built {X0_va.shape[1]} total features ({len(v8_new_cols)} new V8 cols) in {time.time()-t0:.1f}s", flush=True)

p_v7_bag = expit(v7_o.mean(axis=0))
resid0 = y[va_idx0] - p_v7_bag[va_idx0]
all_num_cols = [c for c in X0_va.columns if c not in cat_cols]
hits = []
for c in all_num_cols:
    vals = np.nan_to_num(X0_va[c].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if vals.std() < 1e-8:
        continue
    r, pv = pearsonr(resid0, vals)
    hits.append((abs(r), r, pv, c))
hits.sort(reverse=True)
print("Top 20 Pearson correlations with v7 residual on R0F0 (all numeric cols):")
for _, r, pv, c in hits[:20]:
    print(f"  {c:42s}: r={r:+.5f} (p={pv:.2e})")

# Full 15-fold residual booster on V8 features with init_score = v7_o
res_lgb_o = np.zeros_like(v7_o)
best_iters = []
for rep, rseed in enumerate(REPEAT_SEEDS):
    base_l = v7_o[rep]
    for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
        X_tr, X_va = add_fold_v8_features(X_v8.iloc[tr_idx], X_v8.iloc[va_idx])
        m = lgb.LGBMClassifier(
            max_depth=2,
            num_leaves=3,
            learning_rate=0.02,
            n_estimators=1500,
            min_child_samples=150,
            reg_lambda=20.0,
            colsample_bytree=0.4,
            subsample=0.8,
            subsample_freq=1,
            random_state=rseed + fold,
            n_jobs=-1,
            verbose=-1,
        )
        m.fit(
            X_tr,
            y[tr_idx],
            init_score=base_l[tr_idx],
            eval_X=X_va,
            eval_y=y[va_idx],
            eval_init_score=[base_l[va_idx]],
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        best_iters.append(m.best_iteration_)
        res_lgb_o[rep, va_idx] = base_l[va_idx] + m.predict(X_va, raw_score=True)

res_v8 = paired_comparison(expit(res_lgb_o), expit(v7_o), y, splits, "v7+V8ResLGB", "v7_best")
print(
    f"\n15-fold Residual LGBM(depth=2, leaves=3) on ALL V8 feats: avg_iter={np.mean(best_iters):.1f} | bag_LL={res_v8['bag_ll']:.5f} AUC={res_v8['bag_auc']:.5f} Score={res_v8['bag_score']:.5f} | d={res_v8['delta']:+.6f}±{res_v8['se']:.6f} (t={res_v8['t_stat']:+.2f}, {res_v8['pos_repeats']}/3)",
    flush=True,
)
