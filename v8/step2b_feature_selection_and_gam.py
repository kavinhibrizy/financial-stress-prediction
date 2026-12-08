"""Step 2b: True Model-Specific Feature Selection on V8 (1351 cols) + Untapped Convex SplineGAM."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer

from fe_v8 import add_fold_v8_features, build_features_v8_base
from stacker import eval_constrained_seg_stacker
from utils import N_SPLITS, REPEAT_SEEDS, SEED, SEG_MAP, get_cv_splits, paired_comparison, score, set_global_determinism

set_global_determinism(SEED)
ROOT = Path(__file__).resolve().parent.parent
V5_CACHE = ROOT / "v5" / "cache"
V7_CACHE = ROOT / "v7" / "cache"
V8_CACHE = ROOT / "v8" / "cache"

tr = pd.read_csv(ROOT / "Train.csv")
te = pd.read_csv(ROOT / "Test.csv")
raw_cols = [c for c in te.columns if c != "ID"]
y = tr["liquidity_stress_next_30d"].values
seg_tr = tr["segment"].map(SEG_MAP).values
seg_te = te["segment"].map(SEG_MAP).values
splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

t0 = time.time()
X_v8 = build_features_v8_base(tr[raw_cols])
X_te_v8 = build_features_v8_base(te[raw_cols])
cat_cols = X_v8.select_dtypes(include=["object", "string"]).columns.tolist()
for c in cat_cols:
    X_v8[c] = X_v8[c].astype("category")
    X_te_v8[c] = pd.Categorical(X_te_v8[c], categories=X_v8[c].cat.categories)
print(f"V8 base ({X_v8.shape[1]} cols) built in {time.time()-t0:.1f}s", flush=True)

v3_names = ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]
Z_base0_o = np.stack([np.load(V5_CACHE / f"v3_{m}_oof_logits.npy")[0:1] for m in v3_names] + [np.load(V7_CACHE / "PLR45_5s_oof_logits.npy")[0:1]], -1)
Z_base0_t = np.stack([np.load(V5_CACHE / f"v3_{m}_test_logits.npy")[0:1] for m in v3_names] + [np.load(V7_CACHE / "PLR45_5s_test_logits.npy")[0:1]], -1)

# Screen on Repeat 0 (5 folds) first:
# 1) Multi-criteria feature selection inside each fold (LGBM-ET gain + LGBM-std gain + L1 Logistic on QT)
# 2) SplineGAM on top 45 and top 80 features (and with segment interactions on top 15)
gam45_o = np.zeros(len(tr)); gam45_t = np.zeros(len(te))
gam80_o = np.zeros(len(tr)); gam80_t = np.zeros(len(te))
gam_int_o = np.zeros(len(tr)); gam_int_t = np.zeros(len(te))
l1_oof = np.zeros(len(tr)); l1_t = np.zeros(len(te))

rep0_rankings = {}
for fold, (tr_idx, va_idx) in enumerate(splits[0]):
    ft0 = time.time()
    y_tr, y_va = y[tr_idx], y[va_idx]
    X_tr, X_va, X_te = add_fold_v8_features(X_v8.iloc[tr_idx], X_v8.iloc[va_idx], X_te_v8)
    num_cols = [c for c in X_tr.columns if c not in cat_cols]

    # Clean inf/nan
    Xtr_num = np.nan_to_num(X_tr[num_cols].values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Xva_num = np.nan_to_num(X_va[num_cols].values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Xte_num = np.nan_to_num(X_te[num_cols].values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    # Screener 1: LGBM standard gain on V8
    sc1 = lgb.LGBMClassifier(
        n_estimators=700, learning_rate=0.05, num_leaves=3, max_depth=2,
        colsample_bytree=0.4, subsample=0.8, subsample_freq=1, min_child_samples=50, reg_lambda=5.0,
        random_state=42 + fold, n_jobs=-1, verbose=-1
    )
    sc1.fit(X_tr, y_tr)
    imp_lgb = pd.Series(sc1.booster_.feature_importance(importance_type="gain"), index=X_tr.columns)

    # Screener 2: LGBM extra_trees gain on V8 (reduces greedy colinearity bias!)
    sc2 = lgb.LGBMClassifier(
        n_estimators=900, learning_rate=0.05, num_leaves=4, max_depth=2, extra_trees=True,
        colsample_bytree=0.35, subsample=0.8, subsample_freq=1, min_child_samples=60, reg_lambda=8.0,
        random_state=142 + fold, n_jobs=-1, verbose=-1
    )
    sc2.fit(X_tr, y_tr)
    imp_et = pd.Series(sc2.booster_.feature_importance(importance_type="gain"), index=X_tr.columns)

    # Rank fusion (normalized gain sum) for numeric features
    r_lgb = imp_lgb[num_cols] / max(float(imp_lgb[num_cols].sum()), 1e-6)
    r_et = imp_et[num_cols] / max(float(imp_et[num_cols].sum()), 1e-6)
    comb_rank = (r_lgb + r_et).sort_values(ascending=False)
    ranked_v8_num = comb_rank.index.tolist()
    rep0_rankings[fold] = {
        "combined": ranked_v8_num,
        "lgb": imp_lgb.sort_values(ascending=False).index.tolist(),
        "et": imp_et.sort_values(ascending=False).index.tolist(),
    }
    if fold == 0:
        v8_in_top60 = [c for c in ranked_v8_num[:60] if c.startswith("v8_") or c.endswith("_seg_z") or "_log_m1" in c]
        print(f"F0 Top-60 V8 new cols ({len(v8_in_top60)}/60): {v8_in_top60[:15]}", flush=True)

    # QuantileTransform top 150 numeric features for L1 & SplineGAM
    cols150 = ranked_v8_num[:150]
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=42 + fold)
    qt.fit(np.vstack([Xtr_num[:, [num_cols.index(c) for c in cols150]], Xte_num[:, [num_cols.index(c) for c in cols150]]]))
    idx150 = [num_cols.index(c) for c in cols150]
    Xq_tr = qt.transform(Xtr_num[:, idx150])
    Xq_va = qt.transform(Xva_num[:, idx150])
    Xq_te = qt.transform(Xte_num[:, idx150])

    ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    O_tr = ohe.fit_transform(X_tr[cat_cols])
    O_va = ohe.transform(X_va[cat_cols])
    O_te = ohe.transform(X_te[cat_cols])

    # L1-regularized Logistic selection check on Quantile top 150
    lr_l1 = LogisticRegression(C=0.05, penalty="l1", solver="liblinear", max_iter=500, random_state=42 + fold)
    lr_l1.fit(np.hstack([Xq_tr, O_tr]), y_tr)
    l1_oof[va_idx] = logit(np.clip(lr_l1.predict_proba(np.hstack([Xq_va, O_va]))[:, 1], 1e-6, 1.0 - 1e-6))
    l1_t += logit(np.clip(lr_l1.predict_proba(np.hstack([Xq_te, O_te]))[:, 1], 1e-6, 1.0 - 1e-6)) / N_SPLITS

    # Convex B-Spline GAM (45 features, 8 knots)
    sp45 = SplineTransformer(n_knots=8, degree=3, knots="quantile", include_bias=False)
    S45_tr = np.hstack([sp45.fit_transform(Xq_tr[:, :45]), O_tr])
    S45_va = np.hstack([sp45.transform(Xq_va[:, :45]), O_va])
    S45_te = np.hstack([sp45.transform(Xq_te[:, :45]), O_te])
    m45 = LogisticRegression(C=0.05, max_iter=600)
    m45.fit(S45_tr, y_tr)
    gam45_o[va_idx] = logit(np.clip(m45.predict_proba(S45_va)[:, 1], 1e-6, 1.0 - 1e-6))
    gam45_t += logit(np.clip(m45.predict_proba(S45_te)[:, 1], 1e-6, 1.0 - 1e-6)) / N_SPLITS

    # Convex B-Spline GAM (80 features, 8 knots)
    sp80 = SplineTransformer(n_knots=8, degree=3, knots="quantile", include_bias=False)
    S80_tr = np.hstack([sp80.fit_transform(Xq_tr[:, :80]), O_tr])
    S80_va = np.hstack([sp80.transform(Xq_va[:, :80]), O_va])
    S80_te = np.hstack([sp80.transform(Xq_te[:, :80]), O_te])
    m80 = LogisticRegression(C=0.03, max_iter=600)
    m80.fit(S80_tr, y_tr)
    gam80_o[va_idx] = logit(np.clip(m80.predict_proba(S80_va)[:, 1], 1e-6, 1.0 - 1e-6))
    gam80_t += logit(np.clip(m80.predict_proba(S80_te)[:, 1], 1e-6, 1.0 - 1e-6)) / N_SPLITS

    # SplineGAM 45 + Segment interactions on top 15 features
    seg_ohe_tr = np.column_stack([(seg_tr[tr_idx] == s).astype(float) for s in (0, 1, 2)])
    seg_ohe_va = np.column_stack([(seg_tr[va_idx] == s).astype(float) for s in (0, 1, 2)])
    seg_ohe_te = np.column_stack([(seg_te == s).astype(float) for s in (0, 1, 2)])
    sp15 = SplineTransformer(n_knots=6, degree=2, knots="quantile", include_bias=False)
    s15_tr = sp15.fit_transform(Xq_tr[:, :15])
    s15_va = sp15.transform(Xq_va[:, :15])
    s15_te = sp15.transform(Xq_te[:, :15])
    inter_tr = np.hstack([s15_tr * seg_ohe_tr[:, [s]] for s in (0, 1)])
    inter_va = np.hstack([s15_va * seg_ohe_va[:, [s]] for s in (0, 1)])
    inter_te = np.hstack([s15_te * seg_ohe_te[:, [s]] for s in (0, 1)])
    mi = LogisticRegression(C=0.03, max_iter=600)
    mi.fit(np.hstack([S45_tr, inter_tr]), y_tr)
    gam_int_o[va_idx] = logit(np.clip(mi.predict_proba(np.hstack([S45_va, inter_va]))[:, 1], 1e-6, 1.0 - 1e-6))
    gam_int_t += logit(np.clip(mi.predict_proba(np.hstack([S45_te, inter_te]))[:, 1], 1e-6, 1.0 - 1e-6)) / N_SPLITS

    print(
        f"R0F{fold} ({time.time()-ft0:4.1f}s) | L1_150={score(y_va, expit(l1_oof[va_idx])):.5f} | Spline45={score(y_va, expit(gam45_o[va_idx])):.5f} | Spline80={score(y_va, expit(gam80_o[va_idx])):.5f} | SplineInt={score(y_va, expit(gam_int_o[va_idx])):.5f}",
        flush=True,
    )

so_b, _, _ = eval_constrained_seg_stacker(Z_base0_o, Z_base0_t, y, seg_tr, seg_te, [splits[0]], lam=0.005)
sc_b = score(y, expit(so_b[0]))
print(f"\n=== REPEAT 0 SUMMARY (Base 5-model Stack = {sc_b:.5f}) ===", flush=True)
for nm, ao, at in [("L1_150", l1_oof, l1_t), ("Spline45", gam45_o, gam45_t), ("Spline80", gam80_o, gam80_t), ("SplineInt", gam_int_o, gam_int_t)]:
    so_p, _, ip = eval_constrained_seg_stacker(
        np.concatenate([Z_base0_o, ao[None, ..., None]], -1),
        np.concatenate([Z_base0_t, at[None, ..., None]], -1),
        y, seg_tr, seg_te, [splits[0]], lam=0.005
    )
    sc_p = score(y, expit(so_p[0]))
    print(f"  {nm:12s}: standalone={score(y, expit(ao)):.5f} (LL={log_loss(y, expit(ao)):.5f}) | Stack={sc_p:.5f} (d={sc_p-sc_b:+.6f}) | w={np.round(ip['mean_w'], 4)}", flush=True)

import pickle
with open(V8_CACHE / "rep0_v8_rankings.pkl", "wb") as f:
    pickle.dump(rep0_rankings, f)
np.save(V8_CACHE / "rep0_Spline45_oof.npy", gam45_o)
np.save(V8_CACHE / "rep0_Spline80_oof.npy", gam80_o)
np.save(V8_CACHE / "rep0_SplineInt_oof.npy", gam_int_o)
