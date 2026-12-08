"""V9 Step 5 (~4-5 min, Repeat 0 = 5 folds): Clean leak-free V4 tuning & Pure OneCycle PLR Distillation!
Candidates evaluated on Repeat 0 (5 folds):
  1. PLR35_Pure_5s      : Exact PLR_35 arch, fixed 16-epoch OneCycle on 100% tr_idx (zero va leakage, 5 seeds)
  2. PLR35_PureDis_5s   : Exact PLR_35 arch + fold-clean Teacher soft Test labels (w=0.5), 16-ep OneCycle (5 seeds)
  3. PLR40_Wide_5s      : Top 40, d_emb=16, n_freq=48, Dropout=0.40, 16-ep OneCycle on 100% tr_idx (5 seeds)
  4. V4_XGB1_5s         : 5-seed V4_XGB1 (clean 90/10 inner-val early stopping)
  5. V4_XGB1_Tuned_5s   : Top 250, depth=1, lr=0.02, mcw=50, colsample=0.35, max_bin=127, reg_lambda=8 (5 seeds, inner-val)
  6. V4_LGB_Top200_5s   : Top 200, depth=1, lr=0.02, mcs=100, ffn=0.30, max_bin=127, reg_lambda=8 (5 seeds, inner-val)
Plus checks CatBoost d=1 cached files if present, both standalone and in Repeat-0 SegSlope -> MonoCubic -> PriorShift(0.15) stack!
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
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from exp6_final_stack_and_subs import apply_prior_shift_15fold, eval_segslope_15fold
from features_v4 import add_fold_scale_log_ratios, build_features_v4
from step4_joint_stage2_eval import apply_monocubic, fit_monocubic_calibrator
from utils import N_SPLITS, REPEAT_SEEDS, SEED, SEG_MAP, get_cv_splits, probs_to_logits, score, set_global_determinism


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


def eval_rep0_stack(cand_list, Z_base0, Z_base0_t, y, seg_tr, seg_te, rep0_splits, v8_o0):
    print("\n--- REPEAT 0 STACK EVALUATION (SegSlope(0.005, 0.015) -> MonoCubic(5e-4) -> PriorShift(0.15)) ---", flush=True)
    base_sc = None
    for label, Z0_o, Z0_t in [("4m_10s_rep0", Z_base0, Z_base0_t)] + cand_list:
        Z_o3 = Z0_o[None, ...]
        Z_t3 = Z0_t[None, ...]
        so_sl, st_sl, info = eval_segslope_15fold(Z_o3, Z_t3, y, seg_tr, seg_te, [rep0_splits], lam=0.005, lam_slope=0.015)
        co = np.zeros_like(so_sl)
        for _, (tr_i, va_i) in enumerate(rep0_splits):
            pmc = fit_monocubic_calibrator(so_sl[0, tr_i], y[tr_i], lam=5e-4)
            co[0, va_i] = apply_monocubic(so_sl[0, va_i], pmc)
        cso, _, _ = apply_prior_shift_15fold(co, np.zeros((1, len(seg_te))), y, [rep0_splits])
        p_c = expit(cso[0])
        sc = score(y, p_c)
        if base_sc is None:
            base_sc = sc
        print(
            f"  {label:30s} | LL={log_loss(y, p_c):.5f} AUC={roc_auc_score(y, p_c):.5f} Score={sc:.5f} | "
            f"d_v8={sc - score(y, expit(v8_o0)):+.6f} d_base={sc - base_sc:+.6f} | w={np.round(info['mean_w'], 3)}",
            flush=True,
        )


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
    rep0_splits = splits[0]
    rseed = REPEAT_SEEDS[0]

    with open(V5_CACHE / "v4_fold_rankings.pkl", "rb") as f:
        fold_rankings = pickle.load(f)

    X_v4 = build_features_v4(tr[raw_cols])
    X_te_v4 = build_features_v4(te[raw_cols])
    cat_cols = X_v4.select_dtypes(include=["object", "string"]).columns.tolist()
    for c in cat_cols:
        X_v4[c] = X_v4[c].astype("category")
        X_te_v4[c] = pd.Categorical(X_te_v4[c], categories=X_v4[c].cat.categories)

    names = [
        "PLR35_Pure_5s",
        "PLR35_PureDis_5s",
        "PLR40_Wide_5s",
        "V4_XGB1_5s",
        "V4_XGB1_Tuned_5s",
        "V4_LGB_Top200_5s",
    ]
    oofs = {m: np.zeros(len(tr)) for m in names}
    tes = {m: np.zeros(len(te)) for m in names}

    with ProcessPoolExecutor(max_workers=5) as pool:
        for fold, (tr_idx, va_idx) in enumerate(rep0_splits):
            ft0 = time.time()
            y_tr, y_va = y[tr_idx], y[va_idx]
            X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
            ranked = fold_rankings[(0, fold)]
            num_ranked = [c for c in ranked if c not in cat_cols]
            sel400 = ranked[:400] + [c for c in cat_cols if c not in ranked[:400]]
            sel250 = ranked[:250] + [c for c in cat_cols if c not in ranked[:250]]
            sel200 = ranked[:200] + [c for c in cat_cols if c not in ranked[:200]]
            cols35 = num_ranked[:35]
            cols40 = num_ranked[:40]

            ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
            ohe_tr = ohe.fit_transform(X_tr[cat_cols]).astype(np.float32)
            ohe_va = ohe.transform(X_va[cat_cols]).astype(np.float32)
            ohe_te = ohe.transform(X_te[cat_cols]).astype(np.float32)
            zcols = [c for c in X_tr.columns if c.endswith("_rec3_zero") or c.endswith("_past3_zero")]
            Xc_tr = np.hstack([ohe_tr, X_tr[zcols].values.astype(np.float32)])
            Xc_va = np.hstack([ohe_va, X_va[zcols].values.astype(np.float32)])
            Xc_te = np.hstack([ohe_te, X_te[zcols].values.astype(np.float32)])

            qt35 = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=rseed + fold)
            qt35.fit(pd.concat([X_tr[cols35], X_te[cols35]], ignore_index=True))
            Xq35_tr = qt35.transform(X_tr[cols35]).astype(np.float32)
            Xq35_va = qt35.transform(X_va[cols35]).astype(np.float32)
            Xq35_te = qt35.transform(X_te[cols35]).astype(np.float32)

            qt40 = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=rseed + fold + 77)
            qt40.fit(pd.concat([X_tr[cols40], X_te[cols40]], ignore_index=True))
            Xq40_tr = qt40.transform(X_tr[cols40]).astype(np.float32)
            Xq40_va = qt40.transform(X_va[cols40]).astype(np.float32)
            Xq40_te = qt40.transform(X_te[cols40]).astype(np.float32)

            # Fast tr-only Teacher (1 LGB2 + 1 XGB1 + 2 PLR_Pure) -> clean fold soft Test labels
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=rseed + fold * 19)
            in_tr, in_va = next(sss.split(X_tr, y_tr))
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
                [(rseed + fold * 500 + sd, 12, 32, 0.35, 2e-2, 18, Xq35_tr, Xc_tr, y_tr, Xq35_va, Xc_va, Xq35_te, Xc_te, None, 0.0) for sd in range(2)]
            ))
            z_te_teach = 0.25 * probs_to_logits(mg_t.predict_proba(X_te[sel400])[:, 1]) + 0.25 * probs_to_logits(mx_t.predict_proba(X_te[sel400])[:, 1]) + 0.50 * np.mean([r[1] for r in t_plr_res], axis=0)
            p_te_soft = np.clip(expit(z_te_teach), 1e-4, 1.0 - 1e-4)

            # 1-3: PLRs (5 seeds parallel)
            res1 = list(pool.map(_train_pure_plr_worker, [(rseed + fold * 100 + sd, 12, 32, 0.35, 2e-2, 18, Xq35_tr, Xc_tr, y_tr, Xq35_va, Xc_va, Xq35_te, Xc_te, None, 0.0) for sd in range(5)]))
            res2 = list(pool.map(_train_pure_plr_worker, [(rseed + fold * 100 + sd, 12, 32, 0.35, 2e-2, 18, Xq35_tr, Xc_tr, y_tr, Xq35_va, Xc_va, Xq35_te, Xc_te, p_te_soft, 0.50) for sd in range(5)]))
            res3 = list(pool.map(_train_pure_plr_worker, [(rseed + fold * 100 + sd, 16, 48, 0.40, 3e-2, 18, Xq40_tr, Xc_tr, y_tr, Xq40_va, Xc_va, Xq40_te, Xc_te, None, 0.0) for sd in range(5)]))
            for m, res in zip(["PLR35_Pure_5s", "PLR35_PureDis_5s", "PLR40_Wide_5s"], [res1, res2, res3]):
                oofs[m][va_idx] = np.mean([r[0] for r in res], axis=0)
                tes[m] += np.mean([r[1] for r in res], axis=0) / N_SPLITS

            # 4-6: Clean 5-seed V4_XGB1, V4_XGB1_Tuned, V4_LGB_Top200 (internal 90/10 inner-val early stopping)
            x1_va, x1_te, xt_va, xt_te, lg_va, lg_te = [], [], [], [], [], []
            for sd in range(5):
                s_sd = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=rseed + fold * 100 + sd)
                it, iv = next(s_sd.split(X_tr, y_tr))

                m_x1 = xgb.XGBClassifier(
                    n_estimators=8000, learning_rate=0.03, max_depth=1, min_child_weight=25, subsample=0.8, colsample_bytree=0.5,
                    reg_alpha=0.5, reg_lambda=3.0, tree_method="hist", enable_categorical=True, eval_metric="logloss",
                    early_stopping_rounds=220, random_state=rseed + fold * 10 + sd, n_jobs=-1
                )
                m_x1.fit(X_tr.iloc[it][sel400], y_tr[it], eval_set=[(X_tr.iloc[iv][sel400], y_tr[iv])], verbose=False)
                x1_va.append(probs_to_logits(m_x1.predict_proba(X_va[sel400])[:, 1]))
                x1_te.append(probs_to_logits(m_x1.predict_proba(X_te[sel400])[:, 1]))

                m_xt = xgb.XGBClassifier(
                    n_estimators=10000, learning_rate=0.02, max_depth=1, min_child_weight=50, subsample=0.75, colsample_bytree=0.35,
                    reg_alpha=1.5, reg_lambda=8.0, max_bin=127, tree_method="hist", enable_categorical=True, eval_metric="logloss",
                    early_stopping_rounds=250, random_state=rseed + fold * 10 + sd, n_jobs=-1
                )
                m_xt.fit(X_tr.iloc[it][sel250], y_tr[it], eval_set=[(X_tr.iloc[iv][sel250], y_tr[iv])], verbose=False)
                xt_va.append(probs_to_logits(m_xt.predict_proba(X_va[sel250])[:, 1]))
                xt_te.append(probs_to_logits(m_xt.predict_proba(X_te[sel250])[:, 1]))

                m_lg = lgb.LGBMClassifier(
                    n_estimators=10000, learning_rate=0.02, num_leaves=2, max_depth=1,
                    feature_fraction_bynode=0.30, bagging_fraction=0.75, bagging_freq=1, max_bin=127,
                    min_child_samples=100, reg_alpha=1.5, reg_lambda=8.0,
                    random_state=rseed + fold * 10 + sd, n_jobs=-1, verbose=-1
                )
                m_lg.fit(X_tr.iloc[it][sel200], y_tr[it], eval_X=X_tr.iloc[iv][sel200], eval_y=y_tr[iv], callbacks=[lgb.early_stopping(250, verbose=False)])
                lg_va.append(probs_to_logits(m_lg.predict_proba(X_va[sel200])[:, 1]))
                lg_te.append(probs_to_logits(m_lg.predict_proba(X_te[sel200])[:, 1]))

            for m, va_l, te_l in [("V4_XGB1_5s", x1_va, x1_te), ("V4_XGB1_Tuned_5s", xt_va, xt_te), ("V4_LGB_Top200_5s", lg_va, lg_te)]:
                oofs[m][va_idx] = np.mean(va_l, axis=0)
                tes[m] += np.mean(te_l, axis=0) / N_SPLITS

            print(
                f"R0F{fold} ({time.time()-ft0:5.1f}s) | " +
                " | ".join(f"{m[:9]}={score(y_va, expit(oofs[m][va_idx])):.5f}" for m in names),
                flush=True,
            )

    for m in names:
        np.save(V9_CACHE / f"rep0_{m}_oof.npy", oofs[m])
        np.save(V9_CACHE / f"rep0_{m}_te.npy", tes[m])

    # Load CatBoost d=1 if already written
    for cb_tag in ["CB_d1_top150", "CB_d1_top300"]:
        po = V9_CACHE / f"rep0_{cb_tag}_oof.npy"
        pt = V9_CACHE / f"rep0_{cb_tag}_te.npy"
        if po.exists() and pt.exists():
            oofs[cb_tag] = np.load(po)
            tes[cb_tag] = np.load(pt)
            names.append(cb_tag)

    print("\n=== REPEAT 0 STANDALONE SUMMARY (Step 5 + CatBoost d=1) ===", flush=True)
    for m in names:
        p = expit(oofs[m])
        print(f"  {m:22s} | LL={log_loss(y, p):.5f} AUC={roc_auc_score(y, p):.5f} Score={score(y, p):.5f}", flush=True)

    v8_o0 = np.load(V9_CACHE / "v8_base_oof_logits.npy")[0]
    lin10_o0 = np.load(V5_CACHE / "p2a_LinLGB_30_10s_oof_logits.npy")[0]
    lin10_t0 = np.load(V5_CACHE / "p2a_LinLGB_30_10s_test_logits.npy")[0]
    plr10_o0 = np.load(V5_CACHE / "p2a_PLR_35_10s_oof_logits.npy")[0]
    plr10_t0 = np.load(V5_CACHE / "p2a_PLR_35_10s_test_logits.npy")[0]
    xgb1_o0 = np.load(V5_CACHE / "v3_V4_XGB1_oof_logits.npy")[0]
    xgb1_t0 = np.load(V5_CACHE / "v3_V4_XGB1_test_logits.npy")[0]
    lgb10_o0 = np.load(V5_CACHE / "p2a_V4_LGB2_10s_oof_logits.npy")[0]
    lgb10_t0 = np.load(V5_CACHE / "p2a_V4_LGB2_10s_test_logits.npy")[0]

    Z_b0 = np.stack([lin10_o0, plr10_o0, xgb1_o0, lgb10_o0], -1)
    Z_b0t = np.stack([lin10_t0, plr10_t0, xgb1_t0, lgb10_t0], -1)

    cands = []
    for m in names:
        cands.append((f"+{m}", np.column_stack([Z_b0, oofs[m]]), np.column_stack([Z_b0t, tes[m]])))
    cands.append(("Repl_XGB5s_in_4m", np.stack([lin10_o0, plr10_o0, oofs["V4_XGB1_5s"], lgb10_o0], -1), np.stack([lin10_t0, plr10_t0, tes["V4_XGB1_5s"], lgb10_t0], -1)))
    cands.append(("Repl_XGBTun_in_4m", np.stack([lin10_o0, plr10_o0, oofs["V4_XGB1_Tuned_5s"], lgb10_o0], -1), np.stack([lin10_t0, plr10_t0, tes["V4_XGB1_Tuned_5s"], lgb10_t0], -1)))
    cands.append(("Repl_PLRDis_in_4m", np.stack([lin10_o0, oofs["PLR35_PureDis_5s"], xgb1_o0, lgb10_o0], -1), np.stack([lin10_t0, tes["PLR35_PureDis_5s"], xgb1_t0, lgb10_t0], -1)))
    if "CB_d1_top150" in oofs:
        cands.append(("5m+CB_d1+PureDis (6m)", np.column_stack([Z_b0, oofs["CB_d1_top150"], oofs["PLR35_PureDis_5s"]]), np.column_stack([Z_b0t, tes["CB_d1_top150"], tes["PLR35_PureDis_5s"]])))

    eval_rep0_stack(cands, Z_b0, Z_b0t, y, seg_tr, seg_te, rep0_splits, v8_o0)
    print(f"\nDone Step 5 in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
