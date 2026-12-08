"""V9 Step 5b (runs under v6\.venv_cb): CatBoost depth=1 (oblivious stumps) on V4 top-150 & top-300 features (Repeat 0, 3 seeds, clean inner-val)."""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from features_v4 import add_fold_scale_log_ratios, build_features_v4
from utils import N_SPLITS, REPEAT_SEEDS, SEED, get_cv_splits, score, set_global_determinism


def main():
    set_global_determinism(SEED)
    t0 = time.time()
    ROOT = Path(__file__).resolve().parent.parent
    V5_CACHE = ROOT / "v5" / "cache"
    V9_CACHE = ROOT / "v9" / "cache"

    tr = pd.read_csv(ROOT / "Train.csv")
    te = pd.read_csv(ROOT / "Test.csv")
    raw_cols = [c for c in te.columns if c != "ID"]
    y = tr["liquidity_stress_next_30d"].values
    splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)
    rep0_splits = splits[0]
    rseed = REPEAT_SEEDS[0]

    with open(V5_CACHE / "v4_fold_rankings.pkl", "rb") as f:
        fold_rankings = pickle.load(f)

    X_v4 = build_features_v4(tr[raw_cols])
    X_te_v4 = build_features_v4(te[raw_cols])
    cat_cols = X_v4.select_dtypes(include=["object", "string"]).columns.tolist()
    for c in cat_cols:
        X_v4[c] = X_v4[c].astype(str)
        X_te_v4[c] = X_te_v4[c].astype(str)

    for top_k, tag in [(150, "CB_d1_top150"), (300, "CB_d1_top300")]:
        oof = np.zeros(len(tr))
        te_l = np.zeros(len(te))
        for fold, (tr_idx, va_idx) in enumerate(rep0_splits):
            ft0 = time.time()
            y_tr, y_va = y[tr_idx], y[va_idx]
            X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
            ranked_num = [c for c in fold_rankings[(0, fold)] if c not in cat_cols]
            cols = ranked_num[:top_k] + cat_cols

            va_s, te_s = [], []
            for sd in range(3):
                sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=rseed + fold * 100 + sd)
                in_tr, in_va = next(sss.split(X_tr, y_tr))
                cb = CatBoostClassifier(
                    loss_function="Logloss",
                    depth=1,
                    learning_rate=0.03,
                    iterations=6000,
                    l2_leaf_reg=15.0,
                    random_strength=2.0,
                    bootstrap_type="Bayesian",
                    bagging_temperature=1.0,
                    rsm=0.35,
                    border_count=128,
                    od_type="Iter",
                    od_wait=200,
                    thread_count=20,
                    random_seed=rseed + fold * 100 + sd,
                    cat_features=cat_cols,
                    verbose=0,
                )
                cb.fit(X_tr.iloc[in_tr][cols], y_tr[in_tr], eval_set=(X_tr.iloc[in_va][cols], y_tr[in_va]), use_best_model=True)
                va_s.append(logit(np.clip(cb.predict_proba(X_va[cols])[:, 1], 1e-6, 1.0 - 1e-6)))
                te_s.append(logit(np.clip(cb.predict_proba(X_te[cols])[:, 1], 1e-6, 1.0 - 1e-6)))

            oof[va_idx] = np.mean(va_s, axis=0)
            te_l += np.mean(te_s, axis=0) / N_SPLITS
            p_va = expit(oof[va_idx])
            print(f"{tag} R0F{fold} ({time.time()-ft0:4.1f}s) | LL={log_loss(y_va, p_va):.5f} Score={score(y_va, p_va):.5f}", flush=True)

        np.save(V9_CACHE / f"rep0_{tag}_oof.npy", oof)
        np.save(V9_CACHE / f"rep0_{tag}_te.npy", te_l)
        p_all = expit(oof)
        print(f"=== {tag} (Rep0): LL={log_loss(y, p_all):.5f} AUC={roc_auc_score(y, p_all):.5f} Score={score(y, p_all):.5f} ===\n", flush=True)

    print(f"Done CatBoost d=1 in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
