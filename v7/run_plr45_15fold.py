"""Run PLR45Reg (PeriodicEmbeddings top-45 features, wd=3e-2, Dropout=0.40, 5 seeds, leak-free inner-val) across all 15 folds."""

from __future__ import annotations

import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v6"))

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from exp6_final_stack_and_subs import apply_prior_shift_15fold, eval_segslope_15fold
from features_v4 import add_fold_scale_log_ratios, build_features_v4
from stacker import eval_constrained_seg_stacker
from utils import N_SPLITS, REPEAT_SEEDS, SEED, SEG_MAP, get_cv_splits, paired_comparison, score, set_global_determinism


def _train_plr45_seed(args):
    import numpy as np
    import torch
    import torch.nn as nn
    from rtdl_num_embeddings import PeriodicEmbeddings
    from scipy.special import logit
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedShuffleSplit

    torch.set_num_threads(4)
    sd, Xq_tr, Xc_tr, y_tr, Xq_va, Xc_va, Xq_te, Xc_te = args
    torch.manual_seed(sd)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=sd)
    in_tr, in_va = next(sss.split(Xq_tr, y_tr))

    n_num, n_cat = Xq_tr.shape[1], Xc_tr.shape[1]
    emb = PeriodicEmbeddings(n_num, d_embedding=12, n_frequencies=32, frequency_init_scale=0.05, lite=False)
    head = nn.Sequential(nn.Linear(n_num * 12 + n_cat, 256), nn.SiLU(), nn.Dropout(0.40), nn.Linear(256, 1))
    model = nn.Module()
    model.emb = emb
    model.head = head

    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=3e-2)
    epochs = 18
    bs = 512
    n_in = len(in_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=epochs, steps_per_epoch=(n_in + bs - 1) // bs)
    loss_fn = nn.BCEWithLogitsLoss()

    xn_in = torch.from_numpy(np.array(Xq_tr[in_tr], copy=True))
    xc_in = torch.from_numpy(np.array(Xc_tr[in_tr], copy=True))
    y_in = torch.from_numpy(y_tr[in_tr].astype(np.float32))
    xn_iv = torch.from_numpy(np.array(Xq_tr[in_va], copy=True))
    xc_iv = torch.from_numpy(np.array(Xc_tr[in_va], copy=True))
    y_iv = y_tr[in_va]

    best_ll, best_state = 999.0, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_in)
        for i in range(0, n_in, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            z = model.head(torch.cat([model.emb(xn_in[idx]).flatten(1), xc_in[idx]], dim=1)).squeeze(-1)
            loss_fn(z, y_in[idx]).backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            piv = torch.sigmoid(model.head(torch.cat([model.emb(xn_iv).flatten(1), xc_iv], dim=1)).squeeze(-1)).numpy()
            cur = log_loss(y_iv, piv)
            if cur < best_ll:
                best_ll, best_state = cur, {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    vn_t, vc_t = torch.from_numpy(np.array(Xq_va, copy=True)), torch.from_numpy(np.array(Xc_va, copy=True))
    tn_t, tc_t = torch.from_numpy(np.array(Xq_te, copy=True)), torch.from_numpy(np.array(Xc_te, copy=True))
    with torch.no_grad():
        p_va = torch.sigmoid(model.head(torch.cat([model.emb(vn_t).flatten(1), vc_t], dim=1)).squeeze(-1)).numpy()
        p_te = torch.sigmoid(model.head(torch.cat([model.emb(tn_t).flatten(1), tc_t], dim=1)).squeeze(-1)).numpy()
    return logit(np.clip(p_va, 1e-6, 1.0 - 1e-6)), logit(np.clip(p_te, 1e-6, 1.0 - 1e-6))


def main():
    set_global_determinism(SEED)
    ROOT = Path(__file__).resolve().parent.parent
    V5_CACHE = ROOT / "v5" / "cache"
    V7_CACHE = ROOT / "v7" / "cache"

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

    plr45_oof = np.zeros((3, len(tr)))
    plr45_te = np.zeros((3, len(te)))

    with ProcessPoolExecutor(max_workers=5) as pool:
        for rep, rseed in enumerate(REPEAT_SEEDS):
            for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
                ft0 = time.time()
                y_tr, y_va = y[tr_idx], y[va_idx]
                X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
                ranked_num = [c for c in fold_rankings[(rep, fold)] if c not in cat_cols]
                cols45 = ranked_num[:45]

                ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
                ohe_tr = ohe.fit_transform(X_tr[cat_cols]).astype(np.float32)
                ohe_va = ohe.transform(X_va[cat_cols]).astype(np.float32)
                ohe_te = ohe.transform(X_te[cat_cols]).astype(np.float32)

                qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=rseed + fold)
                qt.fit(pd.concat([X_tr[cols45], X_te[cols45]], ignore_index=True))
                Xq_tr = qt.transform(X_tr[cols45]).astype(np.float32)
                Xq_va = qt.transform(X_va[cols45]).astype(np.float32)
                Xq_te = qt.transform(X_te[cols45]).astype(np.float32)

                zcols = [c for c in X_tr.columns if c.endswith("_rec3_zero") or c.endswith("_past3_zero")]
                Xc_tr = np.hstack([ohe_tr, X_tr[zcols].values.astype(np.float32)])
                Xc_va = np.hstack([ohe_va, X_va[zcols].values.astype(np.float32)])
                Xc_te = np.hstack([ohe_te, X_te[zcols].values.astype(np.float32)])

                tasks = [(rseed + fold * 100 + sd, Xq_tr, Xc_tr, y_tr, Xq_va, Xc_va, Xq_te, Xc_te) for sd in range(5)]
                res_list = list(pool.map(_train_plr45_seed, tasks))
                plr45_oof[rep, va_idx] = np.mean([r[0] for r in res_list], axis=0)
                plr45_te[rep] += np.mean([r[1] for r in res_list], axis=0) / N_SPLITS
                p_va = expit(plr45_oof[rep, va_idx])
                print(
                    f"R{rep}F{fold} ({time.time()-ft0:4.1f}s) | PLR45_5s LL={log_loss(y_va, p_va):.5f} Score={score(y_va, p_va):.5f}",
                    flush=True,
                )

    np.save(V7_CACHE / "PLR45_5s_oof_logits.npy", plr45_oof)
    np.save(V7_CACHE / "PLR45_5s_test_logits.npy", plr45_te)

    bag_p = expit(plr45_oof.mean(axis=0))
    print(f"\n=== STANDALONE PLR45_5s (bagged): LL={log_loss(y, bag_p):.5f} AUC={roc_auc_score(y, bag_p):.5f} Score={score(y, bag_p):.5f} ===", flush=True)

    v3_names = ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]
    Z_v3_o = np.stack([np.load(V5_CACHE / f"v3_{m}_oof_logits.npy") for m in v3_names], -1)
    Z_v3_t = np.stack([np.load(V5_CACHE / f"v3_{m}_test_logits.npy") for m in v3_names], -1)

    # Compare vs v6_best (SegSlope005 + PriorShift on v3_4)
    s_v6, st_v6, _ = eval_segslope_15fold(Z_v3_o, Z_v3_t, y, seg_tr, seg_te, splits, lam=0.005, lam_slope=0.005)
    v6_o, _, _ = apply_prior_shift_15fold(s_v6, st_v6, y, splits)

    Z_plus_o = np.concatenate([Z_v3_o, plr45_oof[..., None]], -1)
    Z_plus_t = np.concatenate([Z_v3_t, plr45_te[..., None]], -1)
    s_new, st_new, info_new = eval_segslope_15fold(Z_plus_o, Z_plus_t, y, seg_tr, seg_te, splits, lam=0.005, lam_slope=0.005)
    v7_o, v7_t, c_te = apply_prior_shift_15fold(s_new, st_new, y, splits)

    r_vs_v6 = paired_comparison(expit(v7_o), expit(v6_o), y, splits, "v7(v3+PLR45)", "v6_best")
    print(
        f"  v7(v3+PLR45) SegSlope005+Shift: bag_LL={r_vs_v6['bag_ll']:.5f} AUC={r_vs_v6['bag_auc']:.5f} Score={r_vs_v6['bag_score']:.5f}",
        flush=True,
    )
    print(
        f"  vs v6_best -> delta={r_vs_v6['delta']:+.6f} ± {r_vs_v6['se']:.6f} (t={r_vs_v6['t_stat']:+.2f}), pos_rep={r_vs_v6['pos_repeats']}/3 | PASS={r_vs_v6['passed']}",
        flush=True,
    )
    print(f"  Weights: {dict(zip(v3_names + ['PLR45_5s'], np.round(info_new['mean_w'], 4)))}", flush=True)


if __name__ == "__main__":
    main()
