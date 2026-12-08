"""V9 Step 4 (~4-5 min, Repeat 0 = 5 folds):
1. Build a strictly fold-clean Teacher ensemble trained ONLY on tr_idx (using internal 90/10 inner-val)
   to generate soft probabilities p_te_soft on the 30,000 unlabeled Test rows.
2. Evaluate on Repeat 0 (5 folds):
   - PLR_35_Ctrl        : Clean control with tr_idx early-stopping (5 seeds)
   - PLR_35_SWA_Skip    : PLR_35 + linear skip + CosineAnnealingLR + SWA (5 seeds)
   - PLR_35_Distill     : PLR_35 + Linear skip + Cosine/SWA + Test soft-label distillation w=0.5 (5 seeds)
   - LinLGB_30_Distill  : LinLGB_30 trained on (tr_idx w=1.0 + Test soft-label w=0.4) (5 seeds)
3. Evaluate Repeat 0 CV standalone AND stacked with 4m_10s (replacing or extending) using SegSlope -> MonoCubic -> PriorShift(0.15).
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


def _train_plr_worker(args):
    import numpy as np
    import torch
    import torch.nn as nn
    from rtdl_num_embeddings import PeriodicEmbeddings
    from scipy.special import logit
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedShuffleSplit

    torch.set_num_threads(4)
    (
        mode,
        sd,
        Xq_tr,
        Xc_tr,
        y_tr,
        Xq_va,
        Xc_va,
        Xq_te,
        Xc_te,
        p_te_soft,
        distill_w,
    ) = args

    torch.manual_seed(sd)
    np.random.seed(sd)

    # Clean internal split inside tr_idx (never touches va_idx)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=sd)
    in_tr, in_va = next(sss.split(Xq_tr, y_tr))

    n_num, n_cat = Xq_tr.shape[1], Xc_tr.shape[1]

    class PLRNet(nn.Module):
        def __init__(self, use_skip: bool):
            super().__init__()
            self.emb = PeriodicEmbeddings(
                n_num, d_embedding=12, n_frequencies=32, frequency_init_scale=0.05, lite=False
            )
            in_dim = n_num * 12 + n_cat
            self.head = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.SiLU(),
                nn.Dropout(0.35),
                nn.Linear(256, 1),
            )
            self.use_skip = use_skip
            if use_skip:
                self.skip = nn.Linear(n_num + n_cat, 1)

        def forward(self, xn, xc):
            h = torch.cat([self.emb(xn).flatten(1), xc], dim=1)
            out = self.head(h).squeeze(-1)
            if self.use_skip:
                out = out + self.skip(torch.cat([xn, xc], dim=1)).squeeze(-1)
            return out

    use_skip = mode in ("swa_skip", "distill")
    use_swa = mode in ("swa_skip", "distill")
    model = PLRNet(use_skip=use_skip)

    # Training arrays
    if mode == "distill" and p_te_soft is not None:
        xn_train = np.vstack([Xq_tr[in_tr], Xq_te]).astype(np.float32)
        xc_train = np.vstack([Xc_tr[in_tr], Xc_te]).astype(np.float32)
        y_train = np.concatenate([y_tr[in_tr].astype(np.float32), p_te_soft.astype(np.float32)])
        w_train = np.concatenate(
            [np.ones(len(in_tr), dtype=np.float32), np.full(len(p_te_soft), distill_w, dtype=np.float32)]
        )
    else:
        xn_train = np.array(Xq_tr[in_tr], dtype=np.float32, copy=True)
        xc_train = np.array(Xc_tr[in_tr], dtype=np.float32, copy=True)
        y_train = y_tr[in_tr].astype(np.float32)
        w_train = np.ones(len(in_tr), dtype=np.float32)

    xn_t = torch.from_numpy(xn_train)
    xc_t = torch.from_numpy(xc_train)
    y_t = torch.from_numpy(y_train)
    w_t = torch.from_numpy(w_train)

    xn_iv = torch.from_numpy(np.array(Xq_tr[in_va], dtype=np.float32, copy=True))
    xc_iv = torch.from_numpy(np.array(Xc_tr[in_va], dtype=np.float32, copy=True))
    y_iv = y_tr[in_va]

    epochs = 20 if use_swa else 18
    bs = 512
    n_tot = len(y_train)
    steps_per_ep = (n_tot + bs - 1) // bs

    if use_swa:
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=2e-5)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=epochs, steps_per_epoch=steps_per_ep)

    loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    best_ll, best_state = 999.0, None
    swa_states = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tot)
        for i in range(0, n_tot, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            z = model(xn_t[idx], xc_t[idx])
            loss = (loss_fn(z, y_t[idx]) * w_t[idx]).mean()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            piv = torch.sigmoid(model(xn_iv, xc_iv)).numpy()
            cur = log_loss(y_iv, np.clip(piv, 1e-6, 1.0 - 1e-6))
            if cur < best_ll:
                best_ll = cur
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if use_swa and ep >= epochs - 5:
                swa_states.append((cur, {k: v.clone() for k, v in model.state_dict().items()}))

    # Pick SWA average of last 5 epochs only if it beats or matches best single epoch on in_va
    if use_swa and len(swa_states) > 0:
        avg_state = {
            k: torch.stack([st[k].float() for _, st in swa_states], dim=0).mean(dim=0)
            for k in swa_states[0][1]
        }
        model.load_state_dict(avg_state)
        model.eval()
        with torch.no_grad():
            piv_swa = torch.sigmoid(model(xn_iv, xc_iv)).numpy()
            swa_ll = log_loss(y_iv, np.clip(piv_swa, 1e-6, 1.0 - 1e-6))
        if swa_ll > best_ll + 1e-4:
            model.load_state_dict(best_state)
    else:
        model.load_state_dict(best_state)

    model.eval()
    vn_t = torch.from_numpy(np.array(Xq_va, dtype=np.float32, copy=True))
    vc_t = torch.from_numpy(np.array(Xc_va, dtype=np.float32, copy=True))
    tn_t = torch.from_numpy(np.array(Xq_te, dtype=np.float32, copy=True))
    tc_t = torch.from_numpy(np.array(Xc_te, dtype=np.float32, copy=True))
    with torch.no_grad():
        p_va = torch.sigmoid(model(vn_t, vc_t)).numpy()
        p_te = torch.sigmoid(model(tn_t, tc_t)).numpy()
    return logit(np.clip(p_va, 1e-6, 1.0 - 1e-6)), logit(np.clip(p_te, 1e-6, 1.0 - 1e-6))


def eval_rep0_stack(cand_list, base_names, Z_base0, Z_base0_t, y, seg_tr, seg_te, rep0_splits, v8_o0):
    print("\n--- REPEAT 0 STACK EVALUATION (SegSlope(0.005, 0.015) -> MonoCubic(5e-4) -> PriorShift(0.15)) ---", flush=True)
    results = []
    for label, Z0_o, Z0_t in [("4m_10s_rep0", Z_base0, Z_base0_t)] + cand_list:
        Z_o3 = np.repeat(Z0_o[None, ...], 1, axis=0)
        Z_t3 = np.repeat(Z0_t[None, ...], 1, axis=0)
        so_sl, st_sl, info = eval_segslope_15fold(Z_o3, Z_t3, y, seg_tr, seg_te, [rep0_splits], lam=0.005, lam_slope=0.015)
        co = np.zeros_like(so_sl)
        for _, (tr_i, va_i) in enumerate(rep0_splits):
            pmc = fit_monocubic_calibrator(so_sl[0, tr_i], y[tr_i], lam=5e-4)
            co[0, va_i] = apply_monocubic(so_sl[0, va_i], pmc)
        cso, _, _ = apply_prior_shift_15fold(co, np.zeros((1, len(seg_te))), y, [rep0_splits])
        p_c = expit(cso[0])
        sc = score(y, p_c)
        ll = log_loss(y, p_c)
        auc = roc_auc_score(y, p_c)
        d_vs_v8 = sc - score(y, expit(v8_o0))
        d_vs_base = sc - (results[0][1] if results else sc)
        results.append((label, sc))
        print(
            f"  {label:32s} | LL={ll:.5f} AUC={auc:.5f} Score={sc:.5f} | d_v8={d_vs_v8:+.6f} d_base={d_vs_base:+.6f} | w={np.round(info['mean_w'], 3)}",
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

    teacher_oof = np.zeros(len(tr))
    teacher_te = np.zeros(len(te))
    plr_ctrl_oof = np.zeros(len(tr))
    plr_ctrl_te = np.zeros(len(te))
    plr_swa_oof = np.zeros(len(tr))
    plr_swa_te = np.zeros(len(te))
    plr_dis_oof = np.zeros(len(tr))
    plr_dis_te = np.zeros(len(te))
    lin_dis_oof = np.zeros(len(tr))
    lin_dis_te = np.zeros(len(te))

    with ProcessPoolExecutor(max_workers=5) as pool:
        for fold, (tr_idx, va_idx) in enumerate(rep0_splits):
            ft0 = time.time()
            y_tr, y_va = y[tr_idx], y[va_idx]
            X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
            ranked = fold_rankings[(0, fold)]
            num_ranked = [c for c in ranked if c not in cat_cols]
            sel400 = ranked[:400] + [c for c in cat_cols if c not in ranked[:400]]
            cols30 = num_ranked[:30]
            cols35 = num_ranked[:35]

            # OHE & QuantileTransformer for PLR models (unsupervised Train+Test features allowed)
            ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
            ohe_tr_arr = ohe.fit_transform(X_tr[cat_cols]).astype(np.float32)
            ohe_va_arr = ohe.transform(X_va[cat_cols]).astype(np.float32)
            ohe_te_arr = ohe.transform(X_te[cat_cols]).astype(np.float32)
            ohe_cols = list(ohe.get_feature_names_out(cat_cols))

            qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=rseed + fold)
            qt.fit(pd.concat([X_tr[cols35], X_te[cols35]], ignore_index=True))
            Xq_tr = qt.transform(X_tr[cols35]).astype(np.float32)
            Xq_va = qt.transform(X_va[cols35]).astype(np.float32)
            Xq_te = qt.transform(X_te[cols35]).astype(np.float32)

            zcols = [c for c in X_tr.columns if c.endswith("_rec3_zero") or c.endswith("_past3_zero")]
            Xc_tr = np.hstack([ohe_tr_arr, X_tr[zcols].values.astype(np.float32)])
            Xc_va = np.hstack([ohe_va_arr, X_va[zcols].values.astype(np.float32)])
            Xc_te = np.hstack([ohe_te_arr, X_te[zcols].values.astype(np.float32)])

            # 1) Fold-clean Teacher trained ONLY inside tr_idx (uses internal 90/10 inner_val -> 0 va_idx leakage)
            sss_t = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=rseed + fold * 31)
            in_tr, in_va = next(sss_t.split(X_tr, y_tr))

            lo, hi = X_tr.iloc[in_tr][cols30].quantile(0.005), X_tr.iloc[in_tr][cols30].quantile(0.995)
            ohe_tr_df = pd.DataFrame(ohe_tr_arr, columns=ohe_cols, index=X_tr.index)
            ohe_va_df = pd.DataFrame(ohe_va_arr, columns=ohe_cols, index=X_va.index)
            ohe_te_df = pd.DataFrame(ohe_te_arr, columns=ohe_cols, index=X_te.index)
            Xtr_l = pd.concat([X_tr[cols30].clip(lo, hi, axis=1), ohe_tr_df], axis=1)
            Xva_l = pd.concat([X_va[cols30].clip(lo, hi, axis=1), ohe_va_df], axis=1)
            Xte_l = pd.concat([X_te[cols30].clip(lo, hi, axis=1), ohe_te_df], axis=1)

            t_va_list, t_te_list = [], []
            for sd in range(3):
                # Teacher LGB2
                mg = lgb.LGBMClassifier(
                    n_estimators=8000, learning_rate=0.03, num_leaves=2, max_depth=1,
                    subsample_for_bin=50000, colsample_bytree=0.5, subsample=0.8, subsample_freq=1,
                    min_child_samples=50, reg_alpha=0.5, reg_lambda=3.0,
                    random_state=rseed + fold * 100 + sd, n_jobs=-1, verbose=-1,
                )
                mg.fit(
                    X_tr.iloc[in_tr][sel400], y_tr[in_tr],
                    eval_set=[(X_tr.iloc[in_va][sel400], y_tr[in_va])],
                    callbacks=[lgb.early_stopping(200, verbose=False)],
                )
                t_va_list.append(probs_to_logits(mg.predict_proba(X_va[sel400])[:, 1]))
                t_te_list.append(probs_to_logits(mg.predict_proba(X_te[sel400])[:, 1]))

                # Teacher XGB1
                mx = xgb.XGBClassifier(
                    n_estimators=8000, learning_rate=0.03, max_depth=1, min_child_weight=25,
                    subsample=0.8, colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=3.0,
                    tree_method="hist", enable_categorical=True, eval_metric="logloss",
                    early_stopping_rounds=200, random_state=rseed + fold * 100 + sd, n_jobs=-1,
                )
                mx.fit(
                    X_tr.iloc[in_tr][sel400], y_tr[in_tr],
                    eval_set=[(X_tr.iloc[in_va][sel400], y_tr[in_va])],
                    verbose=False,
                )
                t_va_list.append(probs_to_logits(mx.predict_proba(X_va[sel400])[:, 1]))
                t_te_list.append(probs_to_logits(mx.predict_proba(X_te[sel400])[:, 1]))

                # Teacher LinLGB
                ml = lgb.LGBMClassifier(
                    objective="binary", linear_tree=True, num_leaves=2, max_depth=1,
                    learning_rate=0.02, n_estimators=5000, min_child_samples=100, reg_lambda=10.0,
                    linear_lambda=5.0, feature_fraction_bynode=0.35, bagging_fraction=0.75, bagging_freq=1,
                    max_bin=255, random_state=rseed + fold * 100 + sd, n_jobs=-1, verbose=-1,
                )
                ml.fit(
                    Xtr_l.iloc[in_tr], y_tr[in_tr],
                    eval_set=[(Xtr_l.iloc[in_va], y_tr[in_va])],
                    callbacks=[lgb.early_stopping(150, verbose=False)],
                )
                t_va_list.append(probs_to_logits(ml.predict_proba(Xva_l)[:, 1]))
                t_te_list.append(probs_to_logits(ml.predict_proba(Xte_l)[:, 1]))

            # Add PLR Teacher (3 seeds) for balanced 4-family fold-clean teacher
            t_plr_tasks = [
                ("ctrl", rseed + fold * 1000 + sd, Xq_tr, Xc_tr, y_tr, Xq_va, Xc_va, Xq_te, Xc_te, None, 0.0)
                for sd in range(3)
            ]
            t_plr_res = list(pool.map(_train_plr_worker, t_plr_tasks))
            for pv, pt in t_plr_res:
                t_va_list.append(pv)
                t_te_list.append(pt)

            z_t_va = np.mean(t_va_list, axis=0)
            z_t_te = np.mean(t_te_list, axis=0)
            p_te_soft = np.clip(expit(z_t_te), 1e-4, 1.0 - 1e-4)
            teacher_oof[va_idx] = z_t_va
            teacher_te += z_t_te / N_SPLITS

            # 2) Student PLRs (5 seeds each)
            tasks_ctrl = [
                ("ctrl", rseed + fold * 100 + sd, Xq_tr, Xc_tr, y_tr, Xq_va, Xc_va, Xq_te, Xc_te, None, 0.0)
                for sd in range(5)
            ]
            tasks_swa = [
                ("swa_skip", rseed + fold * 100 + sd, Xq_tr, Xc_tr, y_tr, Xq_va, Xc_va, Xq_te, Xc_te, None, 0.0)
                for sd in range(5)
            ]
            tasks_dis = [
                ("distill", rseed + fold * 100 + sd, Xq_tr, Xc_tr, y_tr, Xq_va, Xc_va, Xq_te, Xc_te, p_te_soft, 0.5)
                for sd in range(5)
            ]

            res_ctrl = list(pool.map(_train_plr_worker, tasks_ctrl))
            res_swa = list(pool.map(_train_plr_worker, tasks_swa))
            res_dis = list(pool.map(_train_plr_worker, tasks_dis))

            plr_ctrl_oof[va_idx] = np.mean([r[0] for r in res_ctrl], axis=0)
            plr_ctrl_te += np.mean([r[1] for r in res_ctrl], axis=0) / N_SPLITS
            plr_swa_oof[va_idx] = np.mean([r[0] for r in res_swa], axis=0)
            plr_swa_te += np.mean([r[1] for r in res_swa], axis=0) / N_SPLITS
            plr_dis_oof[va_idx] = np.mean([r[0] for r in res_dis], axis=0)
            plr_dis_te += np.mean([r[1] for r in res_dis], axis=0) / N_SPLITS

            # 3) LinLGB_30_Distill via exact duplicated-row weighted BCE trick
            # tr_idx (inner train in_tr, weight 1.0) + Test duplicated (1 w=w_d*p, 0 w=w_d*(1-p))
            w_d = 0.40
            X_dis_df = pd.concat([Xtr_l.iloc[in_tr], Xte_l, Xte_l], ignore_index=True)
            y_dis = np.concatenate([y_tr[in_tr], np.ones(len(te), dtype=np.int32), np.zeros(len(te), dtype=np.int32)])
            w_dis = np.concatenate([np.ones(len(in_tr)), w_d * p_te_soft, w_d * (1.0 - p_te_soft)])

            va_ld_s, te_ld_s = [], []
            for sd in range(5):
                mld = lgb.LGBMClassifier(
                    objective="binary", linear_tree=True, num_leaves=2, max_depth=1,
                    learning_rate=0.02, n_estimators=5000, min_child_samples=100, reg_lambda=10.0,
                    linear_lambda=5.0, feature_fraction_bynode=0.35, bagging_fraction=0.75, bagging_freq=1,
                    max_bin=255, random_state=rseed + fold * 10 + sd, n_jobs=-1, verbose=-1,
                )
                mld.fit(
                    X_dis_df, y_dis, sample_weight=w_dis,
                    eval_set=[(Xtr_l.iloc[in_va], y_tr[in_va])],
                    callbacks=[lgb.early_stopping(150, verbose=False)],
                )
                va_ld_s.append(probs_to_logits(mld.predict_proba(Xva_l)[:, 1]))
                te_ld_s.append(probs_to_logits(mld.predict_proba(Xte_l)[:, 1]))

            lin_dis_oof[va_idx] = np.mean(va_ld_s, axis=0)
            lin_dis_te += np.mean(te_ld_s, axis=0) / N_SPLITS

            print(
                f"R0F{fold} ({time.time()-ft0:5.1f}s) | "
                f"Tch={score(y_va, expit(teacher_oof[va_idx])):.5f} | "
                f"PLR_Ctrl={score(y_va, expit(plr_ctrl_oof[va_idx])):.5f} | "
                f"PLR_SWA={score(y_va, expit(plr_swa_oof[va_idx])):.5f} | "
                f"PLR_Dis={score(y_va, expit(plr_dis_oof[va_idx])):.5f} | "
                f"Lin_Dis={score(y_va, expit(lin_dis_oof[va_idx])):.5f}",
                flush=True,
            )

    # Save Repeat 0 arrays
    for name, ao, at in [
        ("rep0_Teacher4", teacher_oof, teacher_te),
        ("rep0_PLR35_Ctrl", plr_ctrl_oof, plr_ctrl_te),
        ("rep0_PLR35_SWASkip", plr_swa_oof, plr_swa_te),
        ("rep0_PLR35_Distill", plr_dis_oof, plr_dis_te),
        ("rep0_LinLGB30_Distill", lin_dis_oof, lin_dis_te),
    ]:
        np.save(V9_CACHE / f"{name}_oof.npy", ao)
        np.save(V9_CACHE / f"{name}_te.npy", at)

    print("\n=== REPEAT 0 STANDALONE SUMMARY ===", flush=True)
    for name, ao in [
        ("Teacher4 (tr-only)", teacher_oof),
        ("PLR35_Ctrl (5s)", plr_ctrl_oof),
        ("PLR35_SWASkip (5s)", plr_swa_oof),
        ("PLR35_Distill (5s)", plr_dis_oof),
        ("LinLGB30_Distill (5s)", lin_dis_oof),
    ]:
        p = expit(ao)
        print(f"  {name:24s} | LL={log_loss(y, p):.5f} AUC={roc_auc_score(y, p):.5f} Score={score(y, p):.5f}", flush=True)

    # Compare against cached Repeat 0 base pool (4m_10s) and v8_base[0]
    v8_o0 = np.load(V9_CACHE / "v8_base_oof_logits.npy")[0]
    lin10_o0 = np.load(V5_CACHE / "p2a_LinLGB_30_10s_oof_logits.npy")[0]
    lin10_t0 = np.load(V5_CACHE / "p2a_LinLGB_30_10s_test_logits.npy")[0]
    plr10_o0 = np.load(V5_CACHE / "p2a_PLR_35_10s_oof_logits.npy")[0]
    plr10_t0 = np.load(V5_CACHE / "p2a_PLR_35_10s_test_logits.npy")[0]
    xgb1_o0 = np.load(V5_CACHE / "v3_V4_XGB1_oof_logits.npy")[0]
    xgb1_t0 = np.load(V5_CACHE / "v3_V4_XGB1_test_logits.npy")[0]
    lgb10_o0 = np.load(V5_CACHE / "p2a_V4_LGB2_10s_oof_logits.npy")[0]
    lgb10_t0 = np.load(V5_CACHE / "p2a_V4_LGB2_10s_test_logits.npy")[0]

    print(
        f"  [Ref] PLR_35_10s[0]       | LL={log_loss(y, expit(plr10_o0)):.5f} AUC={roc_auc_score(y, expit(plr10_o0)):.5f} Score={score(y, expit(plr10_o0)):.5f}",
        flush=True,
    )
    print(
        f"  [Ref] LinLGB_30_10s[0]    | LL={log_loss(y, expit(lin10_o0)):.5f} AUC={roc_auc_score(y, expit(lin10_o0)):.5f} Score={score(y, expit(lin10_o0)):.5f}",
        flush=True,
    )

    Z_base0 = np.stack([lin10_o0, plr10_o0, xgb1_o0, lgb10_o0], -1)
    Z_base0_t = np.stack([lin10_t0, plr10_t0, xgb1_t0, lgb10_t0], -1)

    cands = [
        ("+PLR35_SWASkip (5m)", np.stack([lin10_o0, plr10_o0, xgb1_o0, lgb10_o0, plr_swa_oof], -1), np.stack([lin10_t0, plr10_t0, xgb1_t0, lgb10_t0, plr_swa_te], -1)),
        ("+PLR35_Distill (5m)", np.stack([lin10_o0, plr10_o0, xgb1_o0, lgb10_o0, plr_dis_oof], -1), np.stack([lin10_t0, plr10_t0, xgb1_t0, lgb10_t0, plr_dis_te], -1)),
        ("Repl_PLR_Distill (4m)", np.stack([lin10_o0, plr_dis_oof, xgb1_o0, lgb10_o0], -1), np.stack([lin10_t0, plr_dis_te, xgb1_t0, lgb10_t0], -1)),
        ("Repl_Lin_Distill (4m)", np.stack([lin_dis_oof, plr10_o0, xgb1_o0, lgb10_o0], -1), np.stack([lin_dis_te, plr10_t0, xgb1_t0, lgb10_t0], -1)),
        ("+LinDis+PLRDis (6m)", np.stack([lin10_o0, plr10_o0, xgb1_o0, lgb10_o0, plr_dis_oof, lin_dis_oof], -1), np.stack([lin10_t0, plr10_t0, xgb1_t0, lgb10_t0, plr_dis_te, lin_dis_te], -1)),
        ("Mean_PLR_Ctrl+Dis+4m", np.stack([lin10_o0, 0.5*(plr10_o0+plr_dis_oof), xgb1_o0, lgb10_o0], -1), np.stack([lin10_t0, 0.5*(plr10_t0+plr_dis_te), xgb1_t0, lgb10_t0], -1)),
    ]
    eval_rep0_stack(cands, ["Lin", "PLR", "XGB", "LGB"], Z_base0, Z_base0_t, y, seg_tr, seg_te, rep0_splits, v8_o0)
    print(f"\nDone Step 4 in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
