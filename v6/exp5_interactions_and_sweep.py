"""Experiment 5:
A) XGB1 top-N sweep (100, 200 vs 400) across 15 folds
B) Segment-constrained Stage-2 interaction booster (init_score = v3_segstack)
C) Per-segment slopes in Stage-2 logit stacker (+3 params)
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from features_v4 import add_fold_scale_log_ratios, build_features_v4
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


def fit_segstack_with_slopes(Z, y, seg, lam=0.005, lam_slope=0.01):
    """Constrained simplex weights w_m >= 0.03 + global b0 + seg offsets d_s + seg slopes a_s."""
    M = Z.shape[1]
    seg_masks = [(seg == s) for s in (0, 1, 2)]

    def loss_fn(params):
        w = params[:M]
        b0 = params[M]
        d = params[M + 1 : M + 4]
        a = params[M + 4 : M + 7]
        base = Z @ w
        eta = b0 + np.zeros_like(base)
        for s in (0, 1, 2):
            m_s = seg_masks[s]
            eta[m_s] = b0 + d[s] + (1.0 + a[s]) * base[m_s]
        p = np.clip(expit(eta), 1e-7, 1.0 - 1e-7)
        nll = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        pen = lam * np.sum((w - 1.0 / M) ** 2) + 0.01 * np.sum(d ** 2) + lam_slope * np.sum(a ** 2)
        return nll + pen

    x0 = np.concatenate([np.full(M, 1.0 / M), [0.0], np.zeros(3), np.zeros(3)])
    bounds = [(0.03, 1.0)] * M + [(-2.0, 2.0)] + [(-1.0, 1.0)] * 3 + [(-0.5, 0.5)] * 3
    cons = [
        {"type": "eq", "fun": lambda p: np.sum(p[:M]) - 1.0},
        {"type": "eq", "fun": lambda p: np.sum(p[M + 1 : M + 4])},
        {"type": "eq", "fun": lambda p: np.sum(p[M + 4 : M + 7])},
    ]
    res = minimize(loss_fn, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 400, "ftol": 1e-9})
    p = res.x
    return p[:M], p[M], p[M + 1 : M + 4], p[M + 4 : M + 7]


def apply_segstack_slopes(Z, seg, w, b0, d, a):
    base = Z @ w
    eta = np.empty_like(base)
    for s in (0, 1, 2):
        ms = (seg == s)
        eta[ms] = b0 + d[s] + (1.0 + a[s]) * base[ms]
    return eta


def main():
    set_global_determinism(SEED)
    ROOT = Path(__file__).resolve().parent.parent
    V5_CACHE = ROOT / "v5" / "cache"
    V6_CACHE = ROOT / "v6" / "cache"

    tr = pd.read_csv(ROOT / "Train.csv")
    te = pd.read_csv(ROOT / "Test.csv")
    raw_cols = [c for c in te.columns if c != "ID"]
    y = tr["liquidity_stress_next_30d"].values
    seg_tr = tr["segment"].map(SEG_MAP).values
    seg_te = te["segment"].map(SEG_MAP).values
    splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

    with open(V5_CACHE / "v4_fold_rankings.pkl", "rb") as f:
        fold_rankings = pickle.load(f)

    # --- PART C FIRST (2s): Per-segment slopes in Stage-2 stacker ---
    print("=== PART C: STAGE-2 LOGIT STACKER WITH PER-SEGMENT SLOPES ===", flush=True)
    v3_names = ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]
    Z_oof = np.stack([np.load(V5_CACHE / f"v3_{m}_oof_logits.npy") for m in v3_names], -1)
    Z_te = np.stack([np.load(V5_CACHE / f"v3_{m}_test_logits.npy") for m in v3_names], -1)
    v3_seg_oof = np.load(V5_CACHE / "v3_segstack_oof_logits.npy")

    for lam_sl in [0.005, 0.02, 0.05]:
        sl_oof = np.zeros_like(v3_seg_oof)
        sl_te = np.zeros((3, len(te)))
        a_list = []
        for rep in range(3):
            for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
                w, b0, d, a = fit_segstack_with_slopes(Z_oof[rep, tr_idx], y[tr_idx], seg_tr[tr_idx], lam=0.005, lam_slope=lam_sl)
                sl_oof[rep, va_idx] = apply_segstack_slopes(Z_oof[rep, va_idx], seg_tr[va_idx], w, b0, d, a)
                sl_te[rep] += apply_segstack_slopes(Z_te[rep], seg_te, w, b0, d, a) / N_SPLITS
                a_list.append(a)
        res_sl = paired_comparison(expit(sl_oof), expit(v3_seg_oof), y, splits, f"SegSlope(lam={lam_sl})", "v3_SegStack")
        print(
            f"  lam_slope={lam_sl:.3f} -> delta={res_sl['delta']:+.6f} ± {res_sl['se']:.6f} (t={res_sl['t_stat']:+.2f}), pos_rep={res_sl['pos_repeats']}/3 | bag_LL={res_sl['bag_ll']:.5f}, bag_Score={res_sl['bag_score']:.5f} (bag_d={res_sl['bag_delta']:+.6f}) | mean_a={np.round(np.mean(a_list, 0), 4)}",
            flush=True,
        )

    # --- PART A & B: Build V4 features once for XGB1 Top-N sweep & Stage-2 interactions ---
    t0 = time.time()
    X_v4 = build_features_v4(tr[raw_cols])
    X_te_v4 = build_features_v4(te[raw_cols])
    cat_cols = X_v4.select_dtypes(include=["object", "string"]).columns.tolist()
    for c in cat_cols:
        X_v4[c] = X_v4[c].astype("category")
        X_te_v4[c] = pd.Categorical(X_te_v4[c], categories=X_v4[c].cat.categories)
    print(f"\nV4 base built in {time.time()-t0:.1f}s", flush=True)

    xgb_100_oof = np.zeros((3, len(tr)))
    xgb_100_te = np.zeros((3, len(te)))
    xgb_200_oof = np.zeros((3, len(tr)))
    xgb_200_te = np.zeros((3, len(te)))
    inter_oof = np.zeros_like(v3_seg_oof)
    inter_iters = []

    ep_map = {k: i for i, k in enumerate(sorted(tr["earning_pattern"].unique()))}
    ep_code_all = tr["earning_pattern"].map(ep_map).values
    ep_code_te = te["earning_pattern"].map(ep_map).values
    inter_te = np.zeros((3, len(te)))

    for rep, rseed in enumerate(REPEAT_SEEDS):
        base_l = v3_seg_oof[rep]
        for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
            ft0 = time.time()
            y_tr, y_va = y[tr_idx], y[va_idx]
            X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
            ranked = fold_rankings[(rep, fold)]

            # Part A: XGB1 Top-100 and Top-200
            for N, o_arr, t_arr in [(100, xgb_100_oof, xgb_100_te), (200, xgb_200_oof, xgb_200_te)]:
                selN = ranked[:N] + [c for c in cat_cols if c not in ranked[:N]]
                mx = xgb.XGBClassifier(
                    n_estimators=10000,
                    learning_rate=0.03,
                    max_depth=1,
                    min_child_weight=25,
                    subsample=0.8,
                    colsample_bytree=0.5,
                    reg_alpha=0.5,
                    reg_lambda=3.0,
                    tree_method="hist",
                    enable_categorical=True,
                    eval_metric="logloss",
                    early_stopping_rounds=220,
                    random_state=rseed + fold,
                    n_jobs=-1,
                )
                mx.fit(X_tr[selN], y_tr, eval_set=[(X_va[selN], y_va)], verbose=False)
                o_arr[rep, va_idx] = logit(np.clip(mx.predict_proba(X_va[selN])[:, 1], 1e-6, 1.0 - 1e-6))
                t_arr[rep] += logit(np.clip(mx.predict_proba(X_te[selN])[:, 1], 1e-6, 1.0 - 1e-6)) / N_SPLITS

            # Part B: Segment-constrained Stage-2 interaction booster (inner-val early stopping!)
            top20 = [c for c in ranked if c not in cat_cols][:20]
            X_s2_tr = X_tr[top20].copy()
            X_s2_va = X_va[top20].copy()
            X_s2_te = X_te[top20].copy()
            X_s2_tr["seg_code"] = pd.Categorical(seg_tr[tr_idx], categories=[0, 1, 2])
            X_s2_tr["ep_code"] = pd.Categorical(ep_code_all[tr_idx], categories=[0, 1, 2])
            X_s2_va["seg_code"] = pd.Categorical(seg_tr[va_idx], categories=[0, 1, 2])
            X_s2_va["ep_code"] = pd.Categorical(ep_code_all[va_idx], categories=[0, 1, 2])
            X_s2_te["seg_code"] = pd.Categorical(seg_te, categories=[0, 1, 2])
            X_s2_te["ep_code"] = pd.Categorical(ep_code_te, categories=[0, 1, 2])
            seg_idx = len(top20)
            ep_idx = len(top20) + 1
            constraints = [[i, seg_idx] for i in range(len(top20))] + [[i, ep_idx] for i in range(len(top20))]

            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=rseed + fold)
            in_tr, in_va = next(sss.split(X_s2_tr, y_tr))
            mi = lgb.LGBMClassifier(
                max_depth=2,
                num_leaves=4,
                learning_rate=0.01,
                n_estimators=2000,
                min_child_samples=300,
                reg_lambda=30.0,
                colsample_bytree=0.8,
                subsample=0.8,
                subsample_freq=1,
                interaction_constraints=constraints,
                random_state=rseed + fold,
                n_jobs=-1,
                verbose=-1,
            )
            mi.fit(
                X_s2_tr.iloc[in_tr],
                y_tr[in_tr],
                init_score=base_l[tr_idx][in_tr],
                eval_X=X_s2_tr.iloc[in_va],
                eval_y=y_tr[in_va],
                eval_init_score=[base_l[tr_idx][in_va]],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            inter_iters.append(mi.best_iteration_)
            margin_va = mi.predict(X_s2_va, raw_score=True)
            inter_oof[rep, va_idx] = base_l[va_idx] + margin_va
            inter_te[rep] += mi.predict(X_s2_te, raw_score=True) / N_SPLITS

            print(
                f"R{rep}F{fold} ({time.time()-ft0:4.1f}s) | XGB100={score(y_va, expit(xgb_100_oof[rep, va_idx])):.5f} | XGB200={score(y_va, expit(xgb_200_oof[rep, va_idx])):.5f} | InterIter={mi.best_iteration_}",
                flush=True,
            )

    np.save(V6_CACHE / "exp5_V4_XGB1_top100_oof.npy", xgb_100_oof)
    np.save(V6_CACHE / "exp5_V4_XGB1_top100_test.npy", xgb_100_te)
    np.save(V6_CACHE / "exp5_V4_XGB1_top200_oof.npy", xgb_200_oof)
    np.save(V6_CACHE / "exp5_V4_XGB1_top200_test.npy", xgb_200_te)

    ref_xgb400 = np.load(V5_CACHE / "v3_V4_XGB1_oof_logits.npy")
    print("\n=== PART A: XGB1 TOP-N SWEEP VS V4_XGB1 (400) ===", flush=True)
    for label, arr in [("XGB1_top100", xgb_100_oof), ("XGB1_top200", xgb_200_oof)]:
        res = paired_comparison(expit(arr), expit(ref_xgb400), y, splits, label, "XGB1_400")
        print(
            f"  {label:14s}: delta={res['delta']:+.6f} ± {res['se']:.6f} (t={res['t_stat']:+.2f}), pos_rep={res['pos_repeats']}/3 | bag_LL={res['bag_ll']:.5f}, bag_AUC={res['bag_auc']:.5f}, bag_Score={res['bag_score']:.5f} (bag_d={res['bag_delta']:+.6f}) | PASS={res['passed']}",
            flush=True,
        )

    base_ll = log_loss(y, expit(v3_seg_oof.mean(axis=0)))
    inter_ll = log_loss(y, expit(inter_oof.mean(axis=0)))
    res_in = paired_comparison(expit(inter_oof), expit(v3_seg_oof), y, splits, "Stage2_Inter", "v3_SegStack")
    print("\n=== PART B: SEGMENT-CONSTRAINED STAGE-2 INTERACTION BOOSTER ===", flush=True)
    print(f"  Avg best_iteration: {np.mean(inter_iters):.1f} | Bagged LL: {base_ll:.6f} -> {inter_ll:.6f} (dLL={base_ll-inter_ll:+.6f})", flush=True)
    print(
        f"  Paired Score: delta={res_in['delta']:+.6f} ± {res_in['se']:.6f} (t={res_in['t_stat']:+.2f}), pos_rep={res_in['pos_repeats']}/3 | bag_Score={res_in['bag_score']:.5f} | dLL>=0.0003: {(base_ll - inter_ll) >= 0.0003}",
        flush=True,
    )


if __name__ == "__main__":
    main()
