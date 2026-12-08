"""Experiment 3: CatBoost depth=2 oblivious trees on top 150 v4 features + categorical combinations."""

from __future__ import annotations

import argparse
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

from features_v4 import add_fold_scale_log_ratios, build_features_v4
from stacker import eval_constrained_seg_stacker, eval_equal_weight_logit
from utils import (
    N_SPLITS,
    REPEAT_SEEDS,
    SEED,
    SEG_MAP,
    get_cv_splits,
    paired_comparison,
    score,
    set_global_determinism,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--iterations", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=0.03)
    args = parser.parse_args()

    set_global_determinism(SEED)
    ROOT = Path(__file__).resolve().parent.parent
    V5_CACHE = ROOT / "v5" / "cache"
    V6_CACHE = ROOT / "v6" / "cache"

    tr = pd.read_csv(ROOT / "Train.csv")
    te = pd.read_csv(ROOT / "Test.csv")
    raw_cols = [c for c in te.columns if c != "ID"]
    y = tr["liquidity_stress_next_30d"].values
    splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

    with open(V5_CACHE / "v4_fold_rankings.pkl", "rb") as f:
        fold_rankings = pickle.load(f)

    X_v4 = build_features_v4(tr[raw_cols])
    X_te_v4 = build_features_v4(te[raw_cols])
    cat_cols = X_v4.select_dtypes(include=["object", "string"]).columns.tolist()
    for c in cat_cols:
        X_v4[c] = X_v4[c].astype(str)
        X_te_v4[c] = X_te_v4[c].astype(str)

    cb_oof = np.zeros((3, len(tr)))
    cb_te = np.zeros((3, len(te)))

    for rep, rseed in enumerate(REPEAT_SEEDS):
        for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
            ft0 = time.time()
            y_tr, y_va = y[tr_idx], y[va_idx]
            X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
            ranked_num = [c for c in fold_rankings[(rep, fold)] if c not in cat_cols]
            cols = ranked_num[:150] + cat_cols

            cb = CatBoostClassifier(
                loss_function="Logloss",
                depth=2,
                learning_rate=args.lr,
                iterations=args.iterations,
                l2_leaf_reg=30,
                random_strength=2,
                bootstrap_type="Bayesian",
                bagging_temperature=1,
                rsm=0.3,
                border_count=64,
                od_type="Iter",
                od_wait=200,
                thread_count=20,
                random_seed=rseed + fold,
                cat_features=cat_cols,
                verbose=0,
            )
            cb.fit(X_tr[cols], y_tr, eval_set=(X_va[cols], y_va), use_best_model=True)

            p_va = cb.predict_proba(X_va[cols])[:, 1]
            p_te = cb.predict_proba(X_te[cols])[:, 1]
            cb_oof[rep, va_idx] = logit(np.clip(p_va, 1e-6, 1.0 - 1e-6))
            cb_te[rep] += logit(np.clip(p_te, 1e-6, 1.0 - 1e-6)) / N_SPLITS

            print(
                f"R{rep}F{fold} ({time.time()-ft0:4.1f}s, best_iter={cb.get_best_iteration()}) | CB LL={log_loss(y_va, p_va):.5f} Score={score(y_va, p_va):.5f}",
                flush=True,
            )
            if args.benchmark:
                return

    np.save(V6_CACHE / "exp3_CatBoost_d2_oof_logits.npy", cb_oof)
    np.save(V6_CACHE / "exp3_CatBoost_d2_test_logits.npy", cb_te)

    bag_p = expit(cb_oof.mean(axis=0))
    print(
        f"\n=== STANDALONE CatBoost depth=2 (bagged 3 repeats): LL={log_loss(y, bag_p):.5f} | AUC={roc_auc_score(y, bag_p):.5f} | Score={score(y, bag_p):.5f} ===",
        flush=True,
    )

    v3_names = ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]
    Z_base_oof = np.stack([np.load(V5_CACHE / f"v3_{m}_oof_logits.npy") for m in v3_names], axis=-1)
    Z_base_te = np.stack([np.load(V5_CACHE / f"v3_{m}_test_logits.npy") for m in v3_names], axis=-1)
    Z_plus_oof = np.concatenate([Z_base_oof, cb_oof[..., None]], axis=-1)
    Z_plus_te = np.concatenate([Z_base_te, cb_te[..., None]], axis=-1)

    seg_tr = tr["segment"].map(SEG_MAP).values
    seg_te = te["segment"].map(SEG_MAP).values

    eq_base, _, _ = eval_equal_weight_logit(Z_base_oof, Z_base_te, y, splits)
    eq_plus, _, _ = eval_equal_weight_logit(Z_plus_oof, Z_plus_te, y, splits)
    seg_base = np.load(V5_CACHE / "v3_segstack_oof_logits.npy")
    seg_plus, _, info_seg = eval_constrained_seg_stacker(Z_plus_oof, Z_plus_te, y, seg_tr, seg_te, splits, lam=0.005)

    r_eq = paired_comparison(expit(eq_plus), expit(eq_base), y, splits, "Eq+CatBoost", "EqBase")
    r_seg = paired_comparison(expit(seg_plus), expit(seg_base), y, splits, "Seg+CatBoost", "SegBase")
    print(f"  Stack EqualWeight -> delta={r_eq['delta']:+.6f} ± {r_eq['se']:.6f} (t={r_eq['t_stat']:+.2f}), pos_rep={r_eq['pos_repeats']}/3 | bag_Score={r_eq['bag_score']:.5f} (bag_d={r_eq['bag_delta']:+.6f}) | PASS={r_eq['passed']}", flush=True)
    print(f"  Stack SegStack    -> delta={r_seg['delta']:+.6f} ± {r_seg['se']:.6f} (t={r_seg['t_stat']:+.2f}), pos_rep={r_seg['pos_repeats']}/3 | bag_Score={r_seg['bag_score']:.5f} (bag_d={r_seg['bag_delta']:+.6f}) | PASS={r_seg['passed']}", flush=True)
    print(f"  SegStack weights: {dict(zip(v3_names + ['CatBoost_d2'], np.round(info_seg['mean_w'], 4)))}", flush=True)


if __name__ == "__main__":
    main()
