"""Phase 2b: Evaluate multi-scale temporal features with V4_XGB1 and V4_LGB2 across 15 paired folds."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from scipy.special import expit

from utils import SEED, REPEAT_SEEDS, N_SPLITS, set_global_determinism, score, get_cv_splits, probs_to_logits, paired_comparison
from features_v4 import add_fold_scale_log_ratios
from features_v5 import build_multiscale_base, add_fold_multiscale_log_ratios

set_global_determinism(SEED)

ROOT = Path(__file__).resolve().parent.parent
V5_DIR = Path(__file__).resolve().parent
CACHE_DIR = V5_DIR / "cache"

tr = pd.read_csv(ROOT / "Train.csv")
te = pd.read_csv(ROOT / "Test.csv")
TARGET = "liquidity_stress_next_30d"
ID_COL = "ID"
raw_cols = [c for c in tr.columns if c not in [ID_COL, TARGET]]
y = tr[TARGET].values
splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

t0 = time.time()
X_ms, win_all = build_multiscale_base(tr[raw_cols])
X_te_ms, win_te = build_multiscale_base(te[raw_cols])
cat_cols = X_ms.select_dtypes(include=["object", "string"]).columns.tolist()
for c in cat_cols:
    X_ms[c] = X_ms[c].astype("category")
    X_te_ms[c] = pd.Categorical(X_te_ms[c], categories=X_ms[c].cat.categories)
print(f"Multiscale base features: {X_ms.shape[1]} in {time.time()-t0:.1f}s", flush=True)

def _slice_win(w_dict, idx):
    return {name: {wk: arr[idx] for wk, arr in wd.items()} for name, wd in w_dict.items()}

xgb1_oof = np.zeros((3, len(tr)))
xgb1_te = np.zeros((3, len(te)))
lgb2_oof = np.zeros((3, len(tr)))
lgb2_te = np.zeros((3, len(te)))

for rep, rseed in enumerate(REPEAT_SEEDS):
    for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
        ft0 = time.time()
        y_tr, y_va = y[tr_idx], y[va_idx]
        X_tr, X_va, X_te = add_fold_scale_log_ratios(X_ms.iloc[tr_idx], X_ms.iloc[va_idx], X_te_ms)
        X_tr, X_va, X_te = add_fold_multiscale_log_ratios(
            X_tr, X_va, X_te,
            _slice_win(win_all, tr_idx), _slice_win(win_all, va_idx), win_te
        )

        sc = lgb.LGBMClassifier(
            n_estimators=700, learning_rate=0.05, num_leaves=3, max_depth=2,
            colsample_bytree=0.5, subsample=0.8, subsample_freq=1,
            min_child_samples=50, reg_lambda=5.0, random_state=rseed + fold, n_jobs=-1, verbose=-1
        )
        sc.fit(X_tr, y_tr)
        ranked = pd.Series(sc.booster_.feature_importance(importance_type="gain"), index=X_tr.columns).sort_values(ascending=False).index.tolist()
        sel400 = ranked[:400] + [c for c in cat_cols if c not in ranked[:400]]

        mx1 = xgb.XGBClassifier(
            n_estimators=10000, learning_rate=0.03, max_depth=1, min_child_weight=25,
            subsample=0.8, colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=3.0,
            tree_method="hist", enable_categorical=True, eval_metric="logloss",
            early_stopping_rounds=220, random_state=rseed + fold, n_jobs=-1
        )
        mx1.fit(X_tr[sel400], y_tr, eval_set=[(X_va[sel400], y_va)], verbose=False)
        xgb1_oof[rep, va_idx] = probs_to_logits(mx1.predict_proba(X_va[sel400])[:, 1])
        xgb1_te[rep] += probs_to_logits(mx1.predict_proba(X_te[sel400])[:, 1]) / N_SPLITS

        va_l2, te_l2 = [], []
        for sd in range(3):
            ml2 = lgb.LGBMClassifier(
                n_estimators=10000, learning_rate=0.03, num_leaves=2, max_depth=1,
                subsample_for_bin=50000, colsample_bytree=0.5, subsample=0.8, subsample_freq=1,
                min_child_samples=50, reg_alpha=0.5, reg_lambda=3.0,
                random_state=rseed + fold * 10 + sd, n_jobs=-1, verbose=-1
            )
            ml2.fit(X_tr[sel400], y_tr, eval_X=X_va[sel400], eval_y=y_va, callbacks=[lgb.early_stopping(220, verbose=False)])
            va_l2.append(probs_to_logits(ml2.predict_proba(X_va[sel400])[:, 1]))
            te_l2.append(probs_to_logits(ml2.predict_proba(X_te[sel400])[:, 1]))
        lgb2_oof[rep, va_idx] = np.mean(va_l2, axis=0)
        lgb2_te[rep] += np.mean(te_l2, axis=0) / N_SPLITS

        print(
            f"R{rep}F{fold} ({time.time()-ft0:4.1f}s) | MS_XGB1={score(y_va, expit(xgb1_oof[rep, va_idx])):.5f} | MS_LGB2={score(y_va, expit(lgb2_oof[rep, va_idx])):.5f}",
            flush=True
        )

np.save(CACHE_DIR / "p2b_MS_XGB1_oof_logits.npy", xgb1_oof)
np.save(CACHE_DIR / "p2b_MS_XGB1_test_logits.npy", xgb1_te)
np.save(CACHE_DIR / "p2b_MS_LGB2_oof_logits.npy", lgb2_oof)
np.save(CACHE_DIR / "p2b_MS_LGB2_test_logits.npy", lgb2_te)

v4_xgb1_oof = expit(np.load(CACHE_DIR / "v3_V4_XGB1_oof_logits.npy"))
v4_lgb2_oof = expit(np.load(CACHE_DIR / "v3_V4_LGB2_oof_logits.npy"))

print("\n=== PAIRED 15-FOLD RESULTS: MULTISCALE V5 VS V4 ===", flush=True)
for name, o_new, o_ref in [
    ("MS_XGB1 vs V4_XGB1", expit(xgb1_oof), v4_xgb1_oof),
    ("MS_LGB2 vs V4_LGB2", expit(lgb2_oof), v4_lgb2_oof),
]:
    res = paired_comparison(o_new, o_ref, y, splits, name, "ref")
    print(f"  {name:22s} -> delta={res['delta']:+.6f} ± {res['se']:.6f} (t={res['t_stat']:+.2f}), pos_rep={res['pos_repeats']}/3, bag_LL={res['bag_ll']:.5f}, bag_AUC={res['bag_auc']:.5f}, bag_Score={res['bag_score']:.5f} (bag_delta={res['bag_delta']:+.6f}) | PASS={res['passed']}", flush=True)
