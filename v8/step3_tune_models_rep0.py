"""Step 3a: Tune LinLGB (linear_tree), ExtraTrees-LGBM, standard LGBM, and XGBoost on V8 selected features (Repeat 0)."""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v6"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from exp6_final_stack_and_subs import apply_prior_shift_15fold, eval_segslope_15fold
from fe_v8 import add_fold_v8_features, build_features_v8_base
from utils import N_SPLITS, REPEAT_SEEDS, SEED, SEG_MAP, get_cv_splits, score, set_global_determinism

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

with open(V8_CACHE / "rep0_v8_rankings.pkl", "rb") as f:
    rep0_rankings = pickle.load(f)

X_v8 = build_features_v8_base(tr[raw_cols])
X_te_v8 = build_features_v8_base(te[raw_cols])
cat_cols = X_v8.select_dtypes(include=["object", "string"]).columns.tolist()
for c in cat_cols:
    X_v8[c] = X_v8[c].astype("category")
    X_te_v8[c] = pd.Categorical(X_te_v8[c], categories=X_v8[c].cat.categories)

model_names = [
    "LinLGB_V8_35",
    "LinLGB_V8_60",
    "LinLGB_V8_80_d2",
    "LGB_ET_V8",
    "LGB_V8_tuned",
    "XGB_V8_tuned",
]
oofs = {m: np.zeros(len(tr)) for m in model_names}
tes = {m: np.zeros(len(te)) for m in model_names}

rseed = REPEAT_SEEDS[0]
for fold, (tr_idx, va_idx) in enumerate(splits[0]):
    ft0 = time.time()
    y_tr, y_va = y[tr_idx], y[va_idx]
    X_tr, X_va, X_te = add_fold_v8_features(X_v8.iloc[tr_idx], X_v8.iloc[va_idx], X_te_v8)
    ranked_num = rep0_rankings[fold]["combined"]
    sel450 = ranked_num[:450] + cat_cols

    ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    ohe_tr = pd.DataFrame(ohe.fit_transform(X_tr[cat_cols]), columns=ohe.get_feature_names_out(cat_cols), index=X_tr.index)
    ohe_va = pd.DataFrame(ohe.transform(X_va[cat_cols]), columns=ohe.get_feature_names_out(cat_cols), index=X_va.index)
    ohe_te = pd.DataFrame(ohe.transform(X_te[cat_cols]), columns=ohe.get_feature_names_out(cat_cols), index=X_te.index)

    def _run_lin(colsN, max_depth, num_leaves, lin_lam, reg_lam, min_child, ff_node, max_bin, seeds=3):
        lo, hi = X_tr[colsN].quantile(0.005), X_tr[colsN].quantile(0.995)
        Xtr_l = pd.concat([X_tr[colsN].clip(lo, hi, axis=1), ohe_tr], axis=1)
        Xva_l = pd.concat([X_va[colsN].clip(lo, hi, axis=1), ohe_va], axis=1)
        Xte_l = pd.concat([X_te[colsN].clip(lo, hi, axis=1), ohe_te], axis=1)
        vas, tes_ = [], []
        for sd in range(seeds):
            ml = lgb.LGBMClassifier(
                objective="binary", linear_tree=True, num_leaves=num_leaves, max_depth=max_depth,
                learning_rate=0.02, n_estimators=5000, min_child_samples=min_child, reg_lambda=reg_lam,
                linear_lambda=lin_lam, feature_fraction_bynode=ff_node, bagging_fraction=0.75, bagging_freq=1,
                max_bin=max_bin, random_state=rseed + fold * 10 + sd, n_jobs=-1, verbose=-1
            )
            ml.fit(Xtr_l, y_tr, eval_X=Xva_l, eval_y=y_va, callbacks=[lgb.early_stopping(150, verbose=False)])
            vas.append(logit(np.clip(ml.predict_proba(Xva_l)[:, 1], 1e-6, 1.0 - 1e-6)))
            tes_.append(logit(np.clip(ml.predict_proba(Xte_l)[:, 1], 1e-6, 1.0 - 1e-6)))
        return np.mean(vas, axis=0), np.mean(tes_, axis=0)

    oofs["LinLGB_V8_35"][va_idx], t_ = _run_lin(ranked_num[:35], 1, 2, 15.0, 20.0, 150, 0.45, 255)
    tes["LinLGB_V8_35"] += t_ / N_SPLITS
    oofs["LinLGB_V8_60"][va_idx], t_ = _run_lin(ranked_num[:60], 1, 2, 25.0, 25.0, 200, 0.35, 127)
    tes["LinLGB_V8_60"] += t_ / N_SPLITS
    oofs["LinLGB_V8_80_d2"][va_idx], t_ = _run_lin(ranked_num[:80], 2, 3, 40.0, 40.0, 250, 0.30, 127)
    tes["LinLGB_V8_80_d2"] += t_ / N_SPLITS

    # ExtraTrees LGBM & Tuned LGBM
    for nm, et_flag, ps in [("LGB_ET_V8", True, 20.0), ("LGB_V8_tuned", False, 5.0)]:
        vas, tes_ = [], []
        for sd in range(3):
            ml = lgb.LGBMClassifier(
                n_estimators=12000, learning_rate=0.02, num_leaves=2, max_depth=1, extra_trees=et_flag,
                path_smooth=ps, subsample_for_bin=50000, colsample_bytree=0.30, subsample=0.8, subsample_freq=1,
                min_child_samples=120, reg_alpha=1.5, reg_lambda=15.0,
                random_state=rseed + fold * 10 + sd, n_jobs=-1, verbose=-1
            )
            ml.fit(X_tr[sel450], y_tr, eval_X=X_va[sel450], eval_y=y_va, callbacks=[lgb.early_stopping(250, verbose=False)])
            vas.append(logit(np.clip(ml.predict_proba(X_va[sel450])[:, 1], 1e-6, 1.0 - 1e-6)))
            tes_.append(logit(np.clip(ml.predict_proba(X_te[sel450])[:, 1], 1e-6, 1.0 - 1e-6)))
        oofs[nm][va_idx] = np.mean(vas, axis=0)
        tes[nm] += np.mean(tes_, axis=0) / N_SPLITS

    # Tuned XGBoost on V8 450
    mx = xgb.XGBClassifier(
        n_estimators=12000, learning_rate=0.02, max_depth=1, min_child_weight=80,
        subsample=0.8, colsample_bytree=0.30, reg_alpha=2.0, reg_lambda=15.0,
        tree_method="hist", enable_categorical=True, eval_metric="logloss",
        early_stopping_rounds=250, random_state=rseed + fold, n_jobs=-1
    )
    mx.fit(X_tr[sel450], y_tr, eval_set=[(X_va[sel450], y_va)], verbose=False)
    oofs["XGB_V8_tuned"][va_idx] = logit(np.clip(mx.predict_proba(X_va[sel450])[:, 1], 1e-6, 1.0 - 1e-6))
    tes["XGB_V8_tuned"] += logit(np.clip(mx.predict_proba(X_te[sel450])[:, 1], 1e-6, 1.0 - 1e-6)) / N_SPLITS

    print(
        f"R0F{fold} ({time.time()-ft0:4.1f}s) | Lin35={score(y_va, expit(oofs['LinLGB_V8_35'][va_idx])):.5f} | Lin60={score(y_va, expit(oofs['LinLGB_V8_60'][va_idx])):.5f} | Lin80d2={score(y_va, expit(oofs['LinLGB_V8_80_d2'][va_idx])):.5f} | LGB_ET={score(y_va, expit(oofs['LGB_ET_V8'][va_idx])):.5f} | LGBt={score(y_va, expit(oofs['LGB_V8_tuned'][va_idx])):.5f} | XGBt={score(y_va, expit(oofs['XGB_V8_tuned'][va_idx])):.5f}",
        flush=True,
    )

# Compare against v5/v7 Repeat 0 refs
lin_ref = score(y, expit(np.load(V5_CACHE / "p2a_LinLGB_30_10s_oof_logits.npy")[0]))
xgb_ref = score(y, expit(np.load(V5_CACHE / "v3_V4_XGB1_oof_logits.npy")[0]))
lgb_ref = score(y, expit(np.load(V5_CACHE / "p2a_V4_LGB2_10s_oof_logits.npy")[0]))

Z10_r0_o = np.stack([
    np.load(V5_CACHE / "p2a_LinLGB_30_10s_oof_logits.npy")[0:1],
    np.load(V5_CACHE / "p2a_PLR_35_10s_oof_logits.npy")[0:1],
    np.load(V5_CACHE / "v3_V4_XGB1_oof_logits.npy")[0:1],
    np.load(V5_CACHE / "p2a_V4_LGB2_10s_oof_logits.npy")[0:1],
    np.load(V7_CACHE / "PLR45_5s_oof_logits.npy")[0:1],
], -1)
Z10_r0_t = np.stack([
    np.load(V5_CACHE / "p2a_LinLGB_30_10s_test_logits.npy")[0:1],
    np.load(V5_CACHE / "p2a_PLR_35_10s_test_logits.npy")[0:1],
    np.load(V5_CACHE / "v3_V4_XGB1_test_logits.npy")[0:1],
    np.load(V5_CACHE / "p2a_V4_LGB2_10s_test_logits.npy")[0:1],
    np.load(V7_CACHE / "PLR45_5s_test_logits.npy")[0:1],
], -1)
from stacker import eval_constrained_seg_stacker
so_b, _, _ = eval_constrained_seg_stacker(Z10_r0_o, Z10_r0_t, y, seg_tr, seg_te, [splits[0]], lam=0.005)
sc_b = score(y, expit(so_b[0]))

print(f"\n=== REPEAT 0 REFS: Lin10s={lin_ref:.5f}, XGB1={xgb_ref:.5f}, LGB10s={lgb_ref:.5f} | Stack={sc_b:.5f} ===", flush=True)
for nm in model_names:
    sc_s = score(y, expit(oofs[nm]))
    ll_s = log_loss(y, expit(oofs[nm]))
    so_p, _, ip = eval_constrained_seg_stacker(
        np.concatenate([Z10_r0_o, oofs[nm][None, ..., None]], -1),
        np.concatenate([Z10_r0_t, tes[nm][None, ..., None]], -1),
        y, seg_tr, seg_te, [splits[0]], lam=0.005
    )
    sc_p = score(y, expit(so_p[0]))
    print(f"  {nm:16s}: LL={ll_s:.5f} Sc={sc_s:.5f} | Stack={sc_p:.5f} (d={sc_p-sc_b:+.6f}) w={np.round(ip['mean_w'], 4)}", flush=True)
    np.save(V8_CACHE / f"rep0_{nm}_oof.npy", oofs[nm])
    np.save(V8_CACHE / f"rep0_{nm}_te.npy", tes[nm])
