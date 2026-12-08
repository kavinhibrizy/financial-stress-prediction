"""V9 Step 5c: Promote validated PLR35_PureDis (10 seeds, plus 5s track & fold-clean 4-family Teacher) across ALL 15 folds (3 repeats x 5 folds).
Saves incrementally after each repeat to v9/cache/:
  - v9_PLR35_PureDis_5s_{oof,test}_logits.npy
  - v9_PLR35_PureDis_10s_{oof,test}_logits.npy
  - v9_Teacher4_{oof,test}_logits.npy
"""

from __future__ import annotations

import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v6"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v8"))

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from exp6_final_stack_and_subs import apply_prior_shift_15fold, eval_segslope_15fold
from features_v4 import add_fold_scale_log_ratios, build_features_v4
from step4_joint_stage2_eval import apply_monocubic, fit_monocubic_calibrator
from utils import N_SPLITS, REPEAT_SEEDS, SEED, SEG_MAP, get_cv_splits, paired_comparison, probs_to_logits, score, set_global_determinism


def _train_pure_plr_worker(args):
    import numpy as np
    import torch
    import torch.nn as nn
    from rtdl_num_embeddings import PeriodicEmbeddings
    from scipy.special import logit

    torch.set_num_threads(4)
    sd, d_emb, n_freq, dropout, wd, epochs, Xq_tr, Xc_tr, y_tr, Xq_va, Xc_va, Xq_te, Xc_te, p_te_soft, dist_w = args
    torch.manual_seed(sd)
    np.random.seed(sd)

    n_num, n_cat = Xq_tr.shape[1], Xc_tr.shape[1]
    emb = PeriodicEmbeddings(n_num, d_embedding=d_emb, n_frequencies=n_freq, frequency_init_scale=0.05, lite=False)
    head = nn.Sequential(nn.Linear(n_num * d_emb + n_cat, 256), nn.SiLU(), nn.Dropout(dropout), nn.Linear(256, 1))
    model = nn.Module()
    model.emb = emb
    model.head = head

    if p_te_soft is not None:
        xn_tr = np.vstack([Xq_tr, Xq_te]).astype(np.float32)
        xc_tr = np.vstack([Xc_tr, Xc_te]).astype(np.float32)
        y_comb = np.concatenate([y_tr.astype(np.float32), p_te_soft.astype(np.float32)])
        w_comb = np.concatenate([np.ones(len(y_tr), dtype=np.float32), np.full(len(p_te_soft), dist_w, dtype=np.float32)])
    else:
        xn_tr = np.array(Xq_tr, dtype=np.float32, copy=True)
        xc_tr = np.array(Xc_tr, dtype=np.float32, copy=True)
        y_comb = y_tr.astype(np.float32)
        w_comb = np.ones(len(y_tr), dtype=np.float32)

    xn_t = torch.from_numpy(xn_tr)
    xc_t = torch.from_numpy(xc_tr)
    y_t = torch.from_numpy(y_comb)
    w_t = torch.from_numpy(w_comb)

    bs = 512
    n_tot = len(y_comb)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=epochs, steps_per_epoch=(n_tot + bs - 1) // bs)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tot)
        for i in range(0, n_tot, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            z = model.head(torch.cat([model.emb(xn_t[idx]).flatten(1), xc_t[idx]], dim=1)).squeeze(-1)
            loss = (loss_fn(z, y_t[idx]) * w_t[idx]).mean()
            loss.backward()
            opt.step()
            sched.step()

    model.eval()
    vn_t = torch.from_numpy(np.array(Xq_va, dtype=np.float32, copy=True))
    vc_t = torch.from_numpy(np.array(Xc_va, dtype=np.float32, copy=True))
    tn_t = torch.from_numpy(np.array(Xq_te, dtype=np.float32, copy=True))
    tc_t = torch.from_numpy(np.array(Xc_te, dtype=np.float32, copy=True))
    with torch.no_grad():
        p_va = torch.sigmoid(model.head(torch.cat([model.emb(vn_t).flatten(1), vc_t], dim=1)).squeeze(-1)).numpy()
        p_te = torch.sigmoid(model.head(torch.cat([model.emb(tn_t).flatten(1), tc_t], dim=1)).squeeze(-1)).numpy()
    return logit(np.clip(p_va, 1e-6, 1.0 - 1e-6)), logit(np.clip(p_te, 1e-6, 1.0 - 1e-6))


def main():
    set_global_determinism(SEED)
    t_start = time.time()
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

    with open(V5_CACHE / "v4_fold_rankings.pkl", "rb") as f:
        fold_rankings = pickle.load(f)

    X_v4 = build_features_v4(tr[raw_cols])
    X_te_v4 = build_features_v4(te[raw_cols])
    cat_cols = X_v4.select_dtypes(include=["object", "string"]).columns.tolist()
    for c in cat_cols:
        X_v4[c] = X_v4[c].astype("category")
        X_te_v4[c] = pd.Categorical(X_te_v4[c], categories=X_v4[c].cat.categories)

    dis5_o = np.zeros((3, len(tr)))
    dis5_t = np.zeros((3, len(te)))
    dis10_o = np.zeros((3, len(tr)))
    dis10_t = np.zeros((3, len(te)))
    tch_o = np.zeros((3, len(tr)))
    tch_t = np.zeros((3, len(te)))

    with ProcessPoolExecutor(max_workers=5) as pool:
        for rep, rseed in enumerate(REPEAT_SEEDS):
            for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
                ft0 = time.time()
                y_tr, y_va = y[tr_idx], y[va_idx]
                X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
                ranked = fold_rankings[(rep, fold)]
                num_ranked = [c for c in ranked if c not in cat_cols]
                sel400 = ranked[:400] + [c for c in cat_cols if c not in ranked[:400]]
                cols30 = num_ranked[:30]
                cols35 = num_ranked[:35]

                ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
                ohe_tr_arr = ohe.fit_transform(X_tr[cat_cols]).astype(np.float32)
                ohe_va_arr = ohe.transform(X_va[cat_cols]).astype(np.float32)
                ohe_te_arr = ohe.transform(X_te[cat_cols]).astype(np.float32)
                ohe_cols = list(ohe.get_feature_names_out(cat_cols))

                zcols = [c for c in X_tr.columns if c.endswith("_rec3_zero") or c.endswith("_past3_zero")]
                Xc_tr = np.hstack([ohe_tr_arr, X_tr[zcols].values.astype(np.float32)])
                Xc_va = np.hstack([ohe_va_arr, X_va[zcols].values.astype(np.float32)])
                Xc_te = np.hstack([ohe_te_arr, X_te[zcols].values.astype(np.float32)])

                qt35 = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=rseed + fold)
                qt35.fit(pd.concat([X_tr[cols35], X_te[cols35]], ignore_index=True))
                Xq35_tr = qt35.transform(X_tr[cols35]).astype(np.float32)
                Xq35_va = qt35.transform(X_va[cols35]).astype(np.float32)
                Xq35_te = qt35.transform(X_te[cols35]).astype(np.float32)

                # Fold-clean 4-family Teacher strictly inside tr_idx (90/10 inner split for tree early stopping)
                sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=rseed + fold * 19)
                in_tr, in_va = next(sss.split(X_tr, y_tr))

                lo, hi = X_tr.iloc[in_tr][cols30].quantile(0.005), X_tr.iloc[in_tr][cols30].quantile(0.995)
                Xtr_l = pd.concat([X_tr[cols30].clip(lo, hi, axis=1), pd.DataFrame(ohe_tr_arr, columns=ohe_cols, index=X_tr.index)], axis=1)
                Xva_l = pd.concat([X_va[cols30].clip(lo, hi, axis=1), pd.DataFrame(ohe_va_arr, columns=ohe_cols, index=X_va.index)], axis=1)
                Xte_l = pd.concat([X_te[cols30].clip(lo, hi, axis=1), pd.DataFrame(ohe_te_arr, columns=ohe_cols, index=X_te.index)], axis=1)

                ml_t = lgb.LGBMClassifier(
                    objective="binary", linear_tree=True, num_leaves=2, max_depth=1,
                    learning_rate=0.02, n_estimators=5000, min_child_samples=100, reg_lambda=10.0,
                    linear_lambda=5.0, feature_fraction_bynode=0.35, bagging_fraction=0.75, bagging_freq=1,
                    max_bin=255, random_state=rseed + fold, n_jobs=-1, verbose=-1
                )
                ml_t.fit(Xtr_l.iloc[in_tr], y_tr[in_tr], eval_X=Xtr_l.iloc[in_va], eval_y=y_tr[in_va], callbacks=[lgb.early_stopping(150, verbose=False)])

                mg_t = lgb.LGBMClassifier(
                    n_estimators=8000, learning_rate=0.03, num_leaves=2, max_depth=1,
                    subsample_for_bin=50000, colsample_bytree=0.5, subsample=0.8, subsample_freq=1,
                    min_child_samples=50, reg_alpha=0.5, reg_lambda=3.0, random_state=rseed + fold, n_jobs=-1, verbose=-1
                )
                mg_t.fit(X_tr.iloc[in_tr][sel400], y_tr[in_tr], eval_X=X_tr.iloc[in_va][sel400], eval_y=y_tr[in_va], callbacks=[lgb.early_stopping(200, verbose=False)])

                mx_t = xgb.XGBClassifier(
                    n_estimators=8000, learning_rate=0.03, max_depth=1, min_child_weight=25, subsample=0.8, colsample_bytree=0.5,
                    reg_alpha=0.5, reg_lambda=3.0, tree_method="hist", enable_categorical=True, eval_metric="logloss",
                    early_stopping_rounds=200, random_state=rseed + fold, n_jobs=-1
                )
                mx_t.fit(X_tr.iloc[in_tr][sel400], y_tr[in_tr], eval_set=[(X_tr.iloc[in_va][sel400], y_tr[in_va])], verbose=False)

                t_plr_res = list(pool.map(
                    _train_pure_plr_worker,
                    [(rseed + fold * 500 + sd, 12, 32, 0.35, 2e-2, 18, Xq35_tr, Xc_tr, y_tr, Xq35_va, Xc_va, Xq35_te, Xc_te, None, 0.0) for sd in range(3)]
                ))
                z_va_teach = (
                    0.22 * probs_to_logits(ml_t.predict_proba(Xva_l)[:, 1])
                    + 0.18 * probs_to_logits(mg_t.predict_proba(X_va[sel400])[:, 1])
                    + 0.20 * probs_to_logits(mx_t.predict_proba(X_va[sel400])[:, 1])
                    + 0.40 * np.mean([r[0] for r in t_plr_res], axis=0)
                )
                z_te_teach = (
                    0.22 * probs_to_logits(ml_t.predict_proba(Xte_l)[:, 1])
                    + 0.18 * probs_to_logits(mg_t.predict_proba(X_te[sel400])[:, 1])
                    + 0.20 * probs_to_logits(mx_t.predict_proba(X_te[sel400])[:, 1])
                    + 0.40 * np.mean([r[1] for r in t_plr_res], axis=0)
                )
                tch_o[rep, va_idx] = z_va_teach
                tch_t[rep] += z_te_teach / N_SPLITS
                p_te_soft = np.clip(expit(z_te_teach), 1e-4, 1.0 - 1e-4)

                # Student PLR35_PureDis: 10 seeds (2 batches of 5)
                tasks_10 = [
                    (rseed + fold * 100 + sd, 12, 32, 0.35, 2e-2, 18, Xq35_tr, Xc_tr, y_tr, Xq35_va, Xc_va, Xq35_te, Xc_te, p_te_soft, 0.50)
                    for sd in range(10)
                ]
                res_10 = list(pool.map(_train_pure_plr_worker, tasks_10))
                dis5_o[rep, va_idx] = np.mean([r[0] for r in res_10[:5]], axis=0)
                dis5_t[rep] += np.mean([r[1] for r in res_10[:5]], axis=0) / N_SPLITS
                dis10_o[rep, va_idx] = np.mean([r[0] for r in res_10], axis=0)
                dis10_t[rep] += np.mean([r[1] for r in res_10], axis=0) / N_SPLITS

                print(
                    f"R{rep}F{fold} ({time.time()-ft0:4.1f}s) | Tch4={score(y_va, expit(tch_o[rep, va_idx])):.5f} | "
                    f"Dis5s={score(y_va, expit(dis5_o[rep, va_idx])):.5f} | Dis10s={score(y_va, expit(dis10_o[rep, va_idx])):.5f}",
                    flush=True,
                )

            # Checkpoint after every repeat
            np.save(V9_CACHE / "v9_PLR35_PureDis_5s_oof_logits.npy", dis5_o)
            np.save(V9_CACHE / "v9_PLR35_PureDis_5s_test_logits.npy", dis5_t)
            np.save(V9_CACHE / "v9_PLR35_PureDis_10s_oof_logits.npy", dis10_o)
            np.save(V9_CACHE / "v9_PLR35_PureDis_10s_test_logits.npy", dis10_t)
            np.save(V9_CACHE / "v9_Teacher4_oof_logits.npy", tch_o)
            np.save(V9_CACHE / "v9_Teacher4_test_logits.npy", tch_t)
            p_r = expit(dis10_o[rep])
            print(f"--> Checkpoint Repeat {rep} PLR35_PureDis_10s: LL={log_loss(y, p_r):.5f} AUC={roc_auc_score(y, p_r):.5f} Score={score(y, p_r):.5f}", flush=True)

    # Full 15-fold standalone & paired evaluation vs v8_base
    v8_o = np.load(V9_CACHE / "v8_base_oof_logits.npy")
    plr10_o = np.load(V5_CACHE / "p2a_PLR_35_10s_oof_logits.npy")
    plr10_t = np.load(V5_CACHE / "p2a_PLR_35_10s_test_logits.npy")
    lin10_o = np.load(V5_CACHE / "p2a_LinLGB_30_10s_oof_logits.npy")
    lin10_t = np.load(V5_CACHE / "p2a_LinLGB_30_10s_test_logits.npy")
    xgb1_o = np.load(V5_CACHE / "v3_V4_XGB1_oof_logits.npy")
    xgb1_t = np.load(V5_CACHE / "v3_V4_XGB1_test_logits.npy")
    lgb10_o = np.load(V5_CACHE / "p2a_V4_LGB2_10s_oof_logits.npy")
    lgb10_t = np.load(V5_CACHE / "p2a_V4_LGB2_10s_test_logits.npy")

    print("\n=== FULL 15-FOLD STANDALONE SUMMARY ===", flush=True)
    for m, ao in [
        ("Teacher4 (15f)", tch_o),
        ("PLR_35_10s [Ref]", plr10_o),
        ("PLR35_PureDis_5s", dis5_o),
        ("PLR35_PureDis_10s", dis10_o),
    ]:
        pb = expit(ao.mean(axis=0))
        print(f"  {m:22s} | LL={log_loss(y, pb):.5f} AUC={roc_auc_score(y, pb):.5f} Score={score(y, pb):.5f}", flush=True)

    r_sa = paired_comparison(expit(dis10_o), expit(plr10_o), y, splits, "PLR35_PureDis_10s", "PLR_35_10s")
    print(f"  Paired Dis10s vs PLR_35_10s: d={r_sa['delta']:+.6f}±{r_sa['se']:.6f} (t={r_sa['t_stat']:+.2f}, {r_sa['pos_repeats']}/3)", flush=True)

    print("\n=== FULL 15-FOLD STACK EVALUATION vs v8_base ===", flush=True)
    for cname, Zo, Zt in [
        ("4m_10s", np.stack([lin10_o, plr10_o, xgb1_o, lgb10_o], -1), np.stack([lin10_t, plr10_t, xgb1_t, lgb10_t], -1)),
        ("4m_10s+Dis10s (5m)", np.stack([lin10_o, plr10_o, xgb1_o, lgb10_o, dis10_o], -1), np.stack([lin10_t, plr10_t, xgb1_t, lgb10_t, dis10_t], -1)),
        ("Repl_Dis10s_in_4m", np.stack([lin10_o, dis10_o, xgb1_o, lgb10_o], -1), np.stack([lin10_t, dis10_t, xgb1_t, lgb10_t], -1)),
        ("Repl_AvgPLR_in_4m", np.stack([lin10_o, 0.5 * (plr10_o + dis10_o), xgb1_o, lgb10_o], -1), np.stack([lin10_t, 0.5 * (plr10_t + dis10_t), xgb1_t, lgb10_t], -1)),
    ]:
        so_sl, st_sl, info = eval_segslope_15fold(Zo, Zt, y, seg_tr, seg_te, splits, lam=0.005, lam_slope=0.015)
        co = np.zeros_like(so_sl)
        for rep in range(3):
            for _, (tr_i, va_i) in enumerate(splits[rep]):
                pmc = fit_monocubic_calibrator(so_sl[rep, tr_i], y[tr_i], lam=5e-4)
                co[rep, va_i] = apply_monocubic(so_sl[rep, va_i], pmc)
        cso, _, _ = apply_prior_shift_15fold(co, np.zeros_like(st_sl), y, splits)
        r = paired_comparison(expit(cso), expit(v8_o), y, splits, cname, "v8_base")
        print(
            f"  {cname:22s} | LL={r['bag_ll']:.5f} AUC={r['bag_auc']:.5f} Score={r['bag_score']:.5f} | "
            f"vs_v8: d={r['delta']:+.6f}±{r['se']:.6f} (t={r['t_stat']:+.2f}, {r['pos_repeats']}/3) | w={np.round(info['mean_w'], 3)}",
            flush=True,
        )

    print(f"\nDone Step 5c in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
