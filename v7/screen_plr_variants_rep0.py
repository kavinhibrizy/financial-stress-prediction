"""Screen 3 clean PLR neural variants on Repeat 0 (5 folds, 3 seeds each, leak-free inner-val):
1. PLR35_MultiSigma (16 freqs sigma=0.03 + 16 freqs sigma=0.12 -> d=12, same 256 MLP)
2. PLR35_NormEMA    (LayerNorm + Dropout(0.15) on embeddings -> 256 SiLU Drop(0.35) + EMA 0.995)
3. PLR45_Reg        (Top 45 features, wd=3e-2, Dropout(0.40))
"""

from __future__ import annotations

import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import log_loss
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from features_v4 import add_fold_scale_log_ratios, build_features_v4
from stacker import eval_constrained_seg_stacker
from utils import N_SPLITS, REPEAT_SEEDS, SEED, SEG_MAP, get_cv_splits, score, set_global_determinism


def _train_variant_seed(args):
    import numpy as np
    import torch
    import torch.nn as nn
    from rtdl_num_embeddings import PeriodicEmbeddings
    from scipy.special import logit
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedShuffleSplit

    torch.set_num_threads(6)
    kind, sd, Xq_tr, Xc_tr, y_tr, Xq_va, Xc_va, Xq_te, Xc_te = args
    torch.manual_seed(sd)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=sd)
    in_tr, in_va = next(sss.split(Xq_tr, y_tr))

    n_num, n_cat = Xq_tr.shape[1], Xc_tr.shape[1]

    class MultiSigmaPLR(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1 = PeriodicEmbeddings(n_num, d_embedding=6, n_frequencies=16, frequency_init_scale=0.03, lite=False)
            self.e2 = PeriodicEmbeddings(n_num, d_embedding=6, n_frequencies=16, frequency_init_scale=0.12, lite=False)
            self.head = nn.Sequential(nn.Linear(n_num * 12 + n_cat, 256), nn.SiLU(), nn.Dropout(0.35), nn.Linear(256, 1))

        def forward(self, xq, xc):
            z = torch.cat([self.e1(xq).flatten(1), self.e2(xq).flatten(1), xc], dim=1)
            return self.head(z).squeeze(-1)

    class NormEMAPLR(nn.Module):
        def __init__(self, drop_in=0.15, drop_h=0.35):
            super().__init__()
            self.emb = PeriodicEmbeddings(n_num, d_embedding=12, n_frequencies=32, frequency_init_scale=0.05, lite=False)
            d_in = n_num * 12 + n_cat
            self.head = nn.Sequential(
                nn.LayerNorm(d_in),
                nn.Dropout(drop_in),
                nn.Linear(d_in, 256),
                nn.SiLU(),
                nn.Dropout(drop_h),
                nn.Linear(256, 1),
            )

        def forward(self, xq, xc):
            return self.head(torch.cat([self.emb(xq).flatten(1), xc], dim=1)).squeeze(-1)

    class BaseRegPLR(nn.Module):
        def __init__(self, drop_h=0.40):
            super().__init__()
            self.emb = PeriodicEmbeddings(n_num, d_embedding=12, n_frequencies=32, frequency_init_scale=0.05, lite=False)
            self.head = nn.Sequential(nn.Linear(n_num * 12 + n_cat, 256), nn.SiLU(), nn.Dropout(drop_h), nn.Linear(256, 1))

        def forward(self, xq, xc):
            return self.head(torch.cat([self.emb(xq).flatten(1), xc], dim=1)).squeeze(-1)

    if kind == "multisigma":
        model, wd, use_ema, epochs = MultiSigmaPLR(), 2e-2, False, 18
    elif kind == "normema":
        model, wd, use_ema, epochs = NormEMAPLR(), 2e-2, True, 20
    else:
        model, wd, use_ema, epochs = BaseRegPLR(0.40), 3e-2, False, 18

    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=wd)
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

    ema = {k: v.clone() for k, v in model.state_dict().items()} if use_ema else None
    best_ll, best_state = 999.0, None

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_in)
        for i in range(0, n_in, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            loss_fn(model(xn_in[idx], xc_in[idx]), y_in[idx]).backward()
            opt.step()
            sched.step()
            if use_ema:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        ema[k].mul_(0.995).add_(v, alpha=0.005)
        if use_ema and ep >= 5:
            bak = {k: v.clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema)
        model.eval()
        with torch.no_grad():
            cur = log_loss(y_iv, torch.sigmoid(model(xn_iv, xc_iv)).numpy())
            if cur < best_ll:
                best_ll, best_state = cur, {k: v.clone() for k, v in model.state_dict().items()}
        if use_ema and ep >= 5:
            model.load_state_dict(bak)

    model.load_state_dict(best_state)
    model.eval()
    vn_t, vc_t = torch.from_numpy(np.array(Xq_va, copy=True)), torch.from_numpy(np.array(Xc_va, copy=True))
    tn_t, tc_t = torch.from_numpy(np.array(Xq_te, copy=True)), torch.from_numpy(np.array(Xc_te, copy=True))
    with torch.no_grad():
        p_va = torch.sigmoid(model(vn_t, vc_t)).numpy()
        p_te = torch.sigmoid(model(tn_t, tc_t)).numpy()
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

    v3_names = ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]
    Z_v3_oof = np.stack([np.load(V5_CACHE / f"v3_{m}_oof_logits.npy")[0:1] for m in v3_names], -1)
    Z_v3_te = np.stack([np.load(V5_CACHE / f"v3_{m}_test_logits.npy")[0:1] for m in v3_names], -1)
    plr35_oof = np.load(V5_CACHE / "v3_PLR_35_oof_logits.npy")[0]

    oofs = {k: np.zeros(len(tr)) for k in ["MultiSigma35", "NormEMA35", "PLR45Reg"]}
    tes = {k: np.zeros(len(te)) for k in ["MultiSigma35", "NormEMA35", "PLR45Reg"]}

    rseed = REPEAT_SEEDS[0]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for fold, (tr_idx, va_idx) in enumerate(splits[0]):
            ft0 = time.time()
            y_tr, y_va = y[tr_idx], y[va_idx]
            X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
            ranked_num = [c for c in fold_rankings[(0, fold)] if c not in cat_cols]
            cols45 = ranked_num[:45]

            ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
            ohe_tr = ohe.fit_transform(X_tr[cat_cols]).astype(np.float32)
            ohe_va = ohe.transform(X_va[cat_cols]).astype(np.float32)
            ohe_te = ohe.transform(X_te[cat_cols]).astype(np.float32)

            qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=rseed + fold)
            qt.fit(pd.concat([X_tr[cols45], X_te[cols45]], ignore_index=True))
            Xq45_tr = qt.transform(X_tr[cols45]).astype(np.float32)
            Xq45_va = qt.transform(X_va[cols45]).astype(np.float32)
            Xq45_te = qt.transform(X_te[cols45]).astype(np.float32)

            zcols = [c for c in X_tr.columns if c.endswith("_rec3_zero") or c.endswith("_past3_zero")]
            Xc_tr = np.hstack([ohe_tr, X_tr[zcols].values.astype(np.float32)])
            Xc_va = np.hstack([ohe_va, X_va[zcols].values.astype(np.float32)])
            Xc_te = np.hstack([ohe_te, X_te[zcols].values.astype(np.float32)])

            for name, kind, ncol in [("MultiSigma35", "multisigma", 35), ("NormEMA35", "normema", 35), ("PLR45Reg", "plr45", 45)]:
                tasks = [
                    (kind, rseed + fold * 100 + sd, Xq45_tr[:, :ncol], Xc_tr, y_tr, Xq45_va[:, :ncol], Xc_va, Xq45_te[:, :ncol], Xc_te)
                    for sd in range(3)
                ]
                res_list = list(pool.map(_train_variant_seed, tasks))
                oofs[name][va_idx] = np.mean([r[0] for r in res_list], axis=0)
                tes[name] += np.mean([r[1] for r in res_list], axis=0) / N_SPLITS

            print(
                f"R0F{fold} ({time.time()-ft0:4.1f}s) | MultiSig={score(y_va, expit(oofs['MultiSigma35'][va_idx])):.5f} | NormEMA={score(y_va, expit(oofs['NormEMA35'][va_idx])):.5f} | PLR45={score(y_va, expit(oofs['PLR45Reg'][va_idx])):.5f} | PLR35={score(y_va, expit(plr35_oof[va_idx])):.5f}",
                flush=True,
            )

    so_b, _, _ = eval_constrained_seg_stacker(Z_v3_oof, Z_v3_te, y, seg_tr, seg_te, [splits[0]], lam=0.005)
    sc_b = score(y, expit(so_b[0]))
    print(f"\n=== REPEAT 0 SUMMARY (PLR35={score(y, expit(plr35_oof)):.5f} | Stack v3={sc_b:.5f}) ===", flush=True)
    for name in ["MultiSigma35", "NormEMA35", "PLR45Reg"]:
        so_p, _, ip = eval_constrained_seg_stacker(
            np.concatenate([Z_v3_oof, oofs[name][None, ..., None]], -1),
            np.concatenate([Z_v3_te, tes[name][None, ..., None]], -1),
            y, seg_tr, seg_te, [splits[0]], lam=0.005,
        )
        sc_p = score(y, expit(so_p[0]))
        print(
            f"  {name:14s}: standalone={score(y, expit(oofs[name])):.5f} | Stack={sc_p:.5f} (d={sc_p-sc_b:+.6f}) | w={np.round(ip['mean_w'], 4)}",
            flush=True,
        )
        np.save(V7_CACHE / f"{name}_rep0_oof.npy", oofs[name])
        np.save(V7_CACHE / f"{name}_rep0_te.npy", tes[name])


if __name__ == "__main__":
    main()
