"""Step 3b: Neural Network Feature Selection (L1 + V8) & PL+PLE Hybrid Net on Repeat 0."""

from __future__ import annotations

import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from fe_v8 import add_fold_v8_features, build_features_v8_base
from stacker import eval_constrained_seg_stacker
from utils import N_SPLITS, REPEAT_SEEDS, SEED, SEG_MAP, get_cv_splits, score, set_global_determinism


def _train_neural_worker(args):
    import numpy as np
    import torch
    import torch.nn as nn
    from rtdl_num_embeddings import PeriodicEmbeddings, PiecewiseLinearEncoding, compute_bins
    from scipy.special import logit
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedShuffleSplit

    torch.set_num_threads(6)
    kind, sd, Xq_tr, Xc_tr, y_tr, Xq_va, Xc_va, Xq_te, Xc_te = args
    torch.manual_seed(sd)

    n_num, n_cat = Xq_tr.shape[1], Xc_tr.shape[1]

    if kind in ("v8_35_iv", "l1sel_45_iv", "v8_35_full16"):
        emb = PeriodicEmbeddings(n_num, d_embedding=12, n_frequencies=32, frequency_init_scale=0.05, lite=False)
        head = nn.Sequential(nn.Linear(n_num * 12 + n_cat, 256), nn.SiLU(), nn.Dropout(0.35 if "35" in kind else 0.40), nn.Linear(256, 1))
        model = nn.Module()
        model.emb = emb
        model.head = head
        model.forward_fn = lambda xq, xc: model.head(torch.cat([model.emb(xq).flatten(1), xc], dim=1)).squeeze(-1)
        wd = 2e-2 if "35" in kind else 3e-2
    else:
        # PL + PLE Hybrid on top 35 features (PLE on top 25 non-binary cols)
        ple_cols = min(25, n_num)
        bins = compute_bins(torch.from_numpy(np.array(Xq_tr[:, :ple_cols], copy=True)), n_bins=16)
        ple = PiecewiseLinearEncoding(bins)
        ple_dim = int(ple.get_output_shape()[0])
        emb = PeriodicEmbeddings(n_num, d_embedding=8, n_frequencies=24, frequency_init_scale=0.05, lite=False)
        in_dim = n_num * 8 + ple_dim + n_cat
        head = nn.Sequential(nn.Linear(in_dim, 256), nn.SiLU(), nn.Dropout(0.40), nn.Linear(256, 1))
        model = nn.Module()
        model.ple = ple
        model.emb = emb
        model.head = head
        model.forward_fn = lambda xq, xc: model.head(
            torch.cat([model.emb(xq).flatten(1), model.ple(xq[:, :ple_cols]), xc], dim=1)
        ).squeeze(-1)
        wd = 2.5e-2

    bs = 512
    loss_fn = nn.BCEWithLogitsLoss()

    if kind == "v8_35_full16":
        # Train on 100% of tr_idx with fixed 16-epoch OneCycle + SWA/EMA over last 4 epochs (zero va_idx leak!)
        epochs = 16
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=epochs, steps_per_epoch=(len(Xq_tr) + bs - 1) // bs)
        xn_in = torch.from_numpy(np.array(Xq_tr, copy=True))
        xc_in = torch.from_numpy(np.array(Xc_tr, copy=True))
        y_in = torch.from_numpy(y_tr.astype(np.float32))
        swa = None
        swa_n = 0
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(Xq_tr))
            for i in range(0, len(Xq_tr), bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                loss_fn(model.forward_fn(xn_in[idx], xc_in[idx]), y_in[idx]).backward()
                opt.step()
                sched.step()
            if ep >= 12:
                cur = {k: v.clone() for k, v in model.state_dict().items()}
                swa = cur if swa is None else {k: swa[k] + cur[k] for k in swa}
                swa_n += 1
        for k in swa:
            swa[k] /= float(swa_n)
        model.load_state_dict(swa)
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=sd)
        in_tr, in_va = next(sss.split(Xq_tr, y_tr))
        epochs = 18
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=epochs, steps_per_epoch=(len(in_tr) + bs - 1) // bs)
        xn_in = torch.from_numpy(np.array(Xq_tr[in_tr], copy=True))
        xc_in = torch.from_numpy(np.array(Xc_tr[in_tr], copy=True))
        y_in = torch.from_numpy(y_tr[in_tr].astype(np.float32))
        xn_iv = torch.from_numpy(np.array(Xq_tr[in_va], copy=True))
        xc_iv = torch.from_numpy(np.array(Xc_tr[in_va], copy=True))
        y_iv = y_tr[in_va]
        best_ll, best_state = 999.0, None
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(in_tr))
            for i in range(0, len(in_tr), bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                loss_fn(model.forward_fn(xn_in[idx], xc_in[idx]), y_in[idx]).backward()
                opt.step()
                sched.step()
            model.eval()
            with torch.no_grad():
                cur = log_loss(y_iv, torch.sigmoid(model.forward_fn(xn_iv, xc_iv)).numpy())
                if cur < best_ll:
                    best_ll, best_state = cur, {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)

    model.eval()
    vn_t, vc_t = torch.from_numpy(np.array(Xq_va, copy=True)), torch.from_numpy(np.array(Xc_va, copy=True))
    tn_t, tc_t = torch.from_numpy(np.array(Xq_te, copy=True)), torch.from_numpy(np.array(Xc_te, copy=True))
    with torch.no_grad():
        p_va = torch.sigmoid(model.forward_fn(vn_t, vc_t)).numpy()
        p_te = torch.sigmoid(model.forward_fn(tn_t, tc_t)).numpy()
    return logit(np.clip(p_va, 1e-6, 1.0 - 1e-6)), logit(np.clip(p_te, 1e-6, 1.0 - 1e-6))


def main():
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
    with open(V5_CACHE / "v4_fold_rankings.pkl", "rb") as f:
        v4_rankings = pickle.load(f)

    X_v8 = build_features_v8_base(tr[raw_cols])
    X_te_v8 = build_features_v8_base(te[raw_cols])
    cat_cols = X_v8.select_dtypes(include=["object", "string"]).columns.tolist()
    for c in cat_cols:
        X_v8[c] = X_v8[c].astype("category")
        X_te_v8[c] = pd.Categorical(X_te_v8[c], categories=X_v8[c].cat.categories)

    names = ["PLR_V4_35_full16", "PLR_V8_45_iv", "PLR_L1Sel_45_iv", "PL_PLE_V4_35_iv"]
    oofs = {m: np.zeros(len(tr)) for m in names}
    tes = {m: np.zeros(len(te)) for m in names}

    rseed = REPEAT_SEEDS[0]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for fold, (tr_idx, va_idx) in enumerate(splits[0]):
            ft0 = time.time()
            y_tr, y_va = y[tr_idx], y[va_idx]
            X_tr, X_va, X_te = add_fold_v8_features(X_v8.iloc[tr_idx], X_v8.iloc[va_idx], X_te_v8)
            ranked_v8 = rep0_rankings[fold]["combined"]
            ranked_v4 = [c for c in v4_rankings[(0, fold)] if c not in cat_cols]
            union_cols = list(dict.fromkeys(ranked_v4[:50] + ranked_v8[:150]))
            cols35_v4 = ranked_v4[:35]
            cols35_ple = [c for c in cols35_v4 if X_tr[c].nunique() > 5]

            ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
            ohe_tr = ohe.fit_transform(X_tr[cat_cols]).astype(np.float32)
            ohe_va = ohe.transform(X_va[cat_cols]).astype(np.float32)
            ohe_te = ohe.transform(X_te[cat_cols]).astype(np.float32)

            qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=rseed + fold)
            tr_u = np.nan_to_num(X_tr[union_cols].values, nan=0.0, posinf=0.0, neginf=0.0)
            va_u = np.nan_to_num(X_va[union_cols].values, nan=0.0, posinf=0.0, neginf=0.0)
            te_u = np.nan_to_num(X_te[union_cols].values, nan=0.0, posinf=0.0, neginf=0.0)
            qt.fit(np.vstack([tr_u, te_u]))
            Xq_tr = pd.DataFrame(qt.transform(tr_u).astype(np.float32), columns=union_cols)
            Xq_va = pd.DataFrame(qt.transform(va_u).astype(np.float32), columns=union_cols)
            Xq_te = pd.DataFrame(qt.transform(te_u).astype(np.float32), columns=union_cols)

            # L1 feature selector on V8 Quantile top 150
            cols150 = ranked_v8[:150]
            lr_l1 = LogisticRegression(C=0.05, l1_ratio=1.0, solver="liblinear", max_iter=500, random_state=rseed + fold)
            lr_l1.fit(Xq_tr[cols150].values, y_tr)
            l1_order = np.argsort(np.abs(lr_l1.coef_[0]))[::-1][:45]
            cols45_l1 = [cols150[i] for i in l1_order]

            zcols = [c for c in X_tr.columns if c.endswith("_rec3_zero") or c.endswith("_past3_zero")]
            Xc_tr = np.hstack([ohe_tr, X_tr[zcols].values.astype(np.float32)])
            Xc_va = np.hstack([ohe_va, X_va[zcols].values.astype(np.float32)])
            Xc_te = np.hstack([ohe_te, X_te[zcols].values.astype(np.float32)])

            configs = [
                ("PLR_V4_35_full16", "v8_35_full16", cols35_v4),
                ("PLR_V8_45_iv", "v8_35_iv", ranked_v8[:45]),
                ("PLR_L1Sel_45_iv", "l1sel_45_iv", cols45_l1),
                ("PL_PLE_V4_35_iv", "pl_ple_35", cols35_ple),
            ]
            for nm, kind, clist in configs:
                tasks = [
                    (kind, rseed + fold * 100 + sd, Xq_tr[clist].values, Xc_tr, y_tr, Xq_va[clist].values, Xc_va, Xq_te[clist].values, Xc_te)
                    for sd in range(3)
                ]
                res_list = list(pool.map(_train_neural_worker, tasks))
                oofs[nm][va_idx] = np.mean([r[0] for r in res_list], axis=0)
                tes[nm] += np.mean([r[1] for r in res_list], axis=0) / N_SPLITS

            print(
                f"R0F{fold} ({time.time()-ft0:4.1f}s) | V4_full16={score(y_va, expit(oofs['PLR_V4_35_full16'][va_idx])):.5f} | V8_45={score(y_va, expit(oofs['PLR_V8_45_iv'][va_idx])):.5f} | L1_45={score(y_va, expit(oofs['PLR_L1Sel_45_iv'][va_idx])):.5f} | PL_PLE={score(y_va, expit(oofs['PL_PLE_V4_35_iv'][va_idx])):.5f}",
                flush=True,
            )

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
    so_b, _, _ = eval_constrained_seg_stacker(Z10_r0_o, Z10_r0_t, y, seg_tr, seg_te, [splits[0]], lam=0.005)
    sc_b = score(y, expit(so_b[0]))
    plr10_r0 = score(y, expit(np.load(V5_CACHE / "p2a_PLR_35_10s_oof_logits.npy")[0]))
    print(f"\n=== REPEAT 0 NEURAL SUMMARY (PLR35_10s={plr10_r0:.5f} | Stack={sc_b:.5f}) ===", flush=True)
    for nm in names:
        so_p, _, ip = eval_constrained_seg_stacker(
            np.concatenate([Z10_r0_o, oofs[nm][None, ..., None]], -1),
            np.concatenate([Z10_r0_t, tes[nm][None, ..., None]], -1),
            y, seg_tr, seg_te, [splits[0]], lam=0.005
        )
        sc_p = score(y, expit(so_p[0]))
        print(
            f"  {nm:18s}: LL={log_loss(y, expit(oofs[nm])):.5f} Sc={score(y, expit(oofs[nm])):.5f} | Stack={sc_p:.5f} (d={sc_p-sc_b:+.6f}) w={np.round(ip['mean_w'], 4)}",
            flush=True,
        )
        np.save(V8_CACHE / f"rep0_{nm}_oof.npy", oofs[nm])
        np.save(V8_CACHE / f"rep0_{nm}_te.npy", tes[nm])


if __name__ == "__main__":
    main()
