"""Phase 2a (Part 1): Expand LinLGB_30 (5 -> 10 seeds) and V4_LGB2 (3 -> 10 seeds) on 15 folds and cache fold rankings."""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import logit, expit
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import log_loss, roc_auc_score

from utils import SEED, REPEAT_SEEDS, N_SPLITS, set_global_determinism, score, get_cv_splits, probs_to_logits, paired_comparison
from features_v4 import build_features_v4, add_fold_scale_log_ratios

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
X_v4 = build_features_v4(tr[raw_cols])
X_te_v4 = build_features_v4(te[raw_cols])
cat_cols = X_v4.select_dtypes(include=["object", "string"]).columns.tolist()
for c in cat_cols:
    X_v4[c] = X_v4[c].astype("category")
    X_te_v4[c] = pd.Categorical(X_te_v4[c], categories=X_v4[c].cat.categories)
print(f"V4 base features ready ({X_v4.shape[1]}) in {time.time()-t0:.1f}s", flush=True)

lin5_oof = np.zeros((3, len(tr)))
lin10_oof = np.zeros((3, len(tr)))
lin5_te = np.zeros((3, len(te)))
lin10_te = np.zeros((3, len(te)))

lgb3_oof = np.zeros((3, len(tr)))
lgb10_oof = np.zeros((3, len(tr)))
lgb3_te = np.zeros((3, len(te)))
lgb10_te = np.zeros((3, len(te)))

fold_rankings = {}

for rep, rseed in enumerate(REPEAT_SEEDS):
    for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
        ft0 = time.time()
        y_tr, y_va = y[tr_idx], y[va_idx]
        X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)

        sc = lgb.LGBMClassifier(
            n_estimators=700, learning_rate=0.05, num_leaves=3, max_depth=2,
            colsample_bytree=0.5, subsample=0.8, subsample_freq=1,
            min_child_samples=50, reg_lambda=5.0, random_state=rseed + fold, n_jobs=-1, verbose=-1
        )
        sc.fit(X_tr, y_tr)
        ranked = pd.Series(sc.booster_.feature_importance(importance_type="gain"), index=X_tr.columns).sort_values(ascending=False).index.tolist()
        fold_rankings[(rep, fold)] = ranked
        num_ranked = [c for c in ranked if c not in cat_cols]
        sel400 = ranked[:400] + [c for c in cat_cols if c not in ranked[:400]]

        ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
        ohe_tr = pd.DataFrame(ohe.fit_transform(X_tr[cat_cols]), columns=ohe.get_feature_names_out(cat_cols), index=X_tr.index)
        ohe_va = pd.DataFrame(ohe.transform(X_va[cat_cols]), columns=ohe.get_feature_names_out(cat_cols), index=X_va.index)
        ohe_te = pd.DataFrame(ohe.transform(X_te[cat_cols]), columns=ohe.get_feature_names_out(cat_cols), index=X_te.index)

        # 1. LinLGB_30: 10 seeds (track 5-seed and 10-seed)
        cols30 = num_ranked[:30]
        lo, hi = X_tr[cols30].quantile(0.005), X_tr[cols30].quantile(0.995)
        Xtr_l = pd.concat([X_tr[cols30].clip(lo, hi, axis=1), ohe_tr], axis=1)
        Xva_l = pd.concat([X_va[cols30].clip(lo, hi, axis=1), ohe_va], axis=1)
        Xte_l = pd.concat([X_te[cols30].clip(lo, hi, axis=1), ohe_te], axis=1)

        va_l_seeds, te_l_seeds = [], []
        for sd in range(10):
            ml = lgb.LGBMClassifier(
                objective="binary", linear_tree=True, num_leaves=2, max_depth=1,
                learning_rate=0.02, n_estimators=5000, min_child_samples=100, reg_lambda=10.0,
                linear_lambda=5.0, feature_fraction_bynode=0.35, bagging_fraction=0.75, bagging_freq=1,
                max_bin=255, random_state=rseed + fold * 10 + sd, n_jobs=-1, verbose=-1
            )
            ml.fit(Xtr_l, y_tr, eval_X=Xva_l, eval_y=y_va, callbacks=[lgb.early_stopping(150, verbose=False)])
            va_l_seeds.append(probs_to_logits(ml.predict_proba(Xva_l)[:, 1]))
            te_l_seeds.append(probs_to_logits(ml.predict_proba(Xte_l)[:, 1]))

        lin5_oof[rep, va_idx] = np.mean(va_l_seeds[:5], axis=0)
        lin10_oof[rep, va_idx] = np.mean(va_l_seeds, axis=0)
        lin5_te[rep] += np.mean(te_l_seeds[:5], axis=0) / N_SPLITS
        lin10_te[rep] += np.mean(te_l_seeds, axis=0) / N_SPLITS

        # 2. V4_LGB2: 10 seeds (track 3-seed and 10-seed)
        va_g_seeds, te_g_seeds = [], []
        for sd in range(10):
            mg = lgb.LGBMClassifier(
                n_estimators=10000, learning_rate=0.03, num_leaves=2, max_depth=1,
                subsample_for_bin=50000, colsample_bytree=0.5, subsample=0.8, subsample_freq=1,
                min_child_samples=50, reg_alpha=0.5, reg_lambda=3.0,
                random_state=rseed + fold * 10 + sd, n_jobs=-1, verbose=-1
            )
            mg.fit(X_tr[sel400], y_tr, eval_X=X_va[sel400], eval_y=y_va, callbacks=[lgb.early_stopping(220, verbose=False)])
            va_g_seeds.append(probs_to_logits(mg.predict_proba(X_va[sel400])[:, 1]))
            te_g_seeds.append(probs_to_logits(mg.predict_proba(X_te[sel400])[:, 1]))

        lgb3_oof[rep, va_idx] = np.mean(va_g_seeds[:3], axis=0)
        lgb10_oof[rep, va_idx] = np.mean(va_g_seeds, axis=0)
        lgb3_te[rep] += np.mean(te_g_seeds[:3], axis=0) / N_SPLITS
        lgb10_te[rep] += np.mean(te_g_seeds, axis=0) / N_SPLITS

        print(
            f"R{rep}F{fold} ({time.time()-ft0:4.1f}s) | "
            f"Lin5={score(y_va, expit(lin5_oof[rep, va_idx])):.5f} Lin10={score(y_va, expit(lin10_oof[rep, va_idx])):.5f} | "
            f"LGB3={score(y_va, expit(lgb3_oof[rep, va_idx])):.5f} LGB10={score(y_va, expit(lgb10_oof[rep, va_idx])):.5f}",
            flush=True
        )

with open(CACHE_DIR / "v4_fold_rankings.pkl", "wb") as f:
    pickle.dump(fold_rankings, f)

np.save(CACHE_DIR / "p2a_LinLGB_30_5s_oof_logits.npy", lin5_oof)
np.save(CACHE_DIR / "p2a_LinLGB_30_10s_oof_logits.npy", lin10_oof)
np.save(CACHE_DIR / "p2a_LinLGB_30_5s_test_logits.npy", lin5_te)
np.save(CACHE_DIR / "p2a_LinLGB_30_10s_test_logits.npy", lin10_te)

np.save(CACHE_DIR / "p2a_V4_LGB2_3s_oof_logits.npy", lgb3_oof)
np.save(CACHE_DIR / "p2a_V4_LGB2_10s_oof_logits.npy", lgb10_oof)
np.save(CACHE_DIR / "p2a_V4_LGB2_3s_test_logits.npy", lgb3_te)
np.save(CACHE_DIR / "p2a_V4_LGB2_10s_test_logits.npy", lgb10_te)

print("\n=== PAIRED 15-FOLD RESULTS: 10 SEEDS VS 5/3 SEEDS ===", flush=True)
for name, o_new, o_ref in [
    ("LinLGB_30 (10s vs 5s)", expit(lin10_oof), expit(lin5_oof)),
    ("V4_LGB2 (10s vs 3s)", expit(lgb10_oof), expit(lgb3_oof)),
]:
    res = paired_comparison(o_new, o_ref, y, splits, name, "ref")
    print(f"  {name:24s} -> delta={res['delta']:+.6f} ± {res['se']:.6f} (t={res['t_stat']:+.2f}), pos_rep={res['pos_repeats']}/3, bag_LL={res['bag_ll']:.5f}, bag_AUC={res['bag_auc']:.5f}, bag_Score={res['bag_score']:.5f} (bag_delta={res['bag_delta']:+.6f}) | PASS={res['passed']}", flush=True)
