"""Screen two refined Deep Learning architectures on Repeat 0 (5 folds):
1. ResGated_PLR_60 (PeriodicEmbeddings 60 + 2 ResSwiGLU blocks + linear skip + EMA)
2. PLR_Plus_40 (PeriodicEmbeddings 40 d=16 + explicit additive GAM skip + bottleneck MLP + fixed 18-ep Cosine/EMA on 100% tr_idx)
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from features_v4 import add_fold_scale_log_ratios, build_features_v4
from stacker import eval_constrained_seg_stacker
from utils import N_SPLITS, REPEAT_SEEDS, SEED, SEG_MAP, get_cv_splits, paired_comparison, score, set_global_determinism


def _train_dl_worker(args):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from rtdl_num_embeddings import PeriodicEmbeddings
    from scipy.special import logit
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedShuffleSplit

    torch.set_num_threads(6)
    kind, sd, Xq_tr, Xc_tr, y_tr, Xq_va, Xc_va, Xq_te, Xc_te = args
    torch.manual_seed(sd)

    class ResSwiGLUBlock(nn.Module):
        def __init__(self, d: int, drop: float = 0.35) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d)
            self.w1 = nn.Linear(d, d)
            self.w2 = nn.Linear(d, d)
            self.w3 = nn.Linear(d, d)
            self.drop = nn.Dropout(drop)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            return x + self.drop(self.w3(F.silu(self.w1(h)) * self.w2(h)))

    class ResGatedPLRNet(nn.Module):
        def __init__(self, n_num: int, n_cat: int, d_hid: int = 256) -> None:
            super().__init__()
            self.emb = PeriodicEmbeddings(n_num, d_embedding=12, n_frequencies=32, frequency_init_scale=0.05, lite=False)
            d_in = n_num * 12 + n_cat
            self.stem = nn.Sequential(nn.Linear(d_in, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(0.30))
            self.blk1 = ResSwiGLUBlock(d_hid, drop=0.35)
            self.blk2 = ResSwiGLUBlock(d_hid, drop=0.35)
            self.head = nn.Linear(d_hid, 1)
            self.skip = nn.Linear(d_in, 1)

        def forward(self, xq: torch.Tensor, xc: torch.Tensor) -> torch.Tensor:
            z = torch.cat([self.emb(xq).flatten(1), xc], dim=1)
            h = self.blk2(self.blk1(self.stem(z)))
            return (self.head(h) + self.skip(z)).squeeze(-1)

    class PLRPlusNet(nn.Module):
        def __init__(self, n_num: int, n_cat: int) -> None:
            super().__init__()
            self.emb = PeriodicEmbeddings(n_num, d_embedding=16, n_frequencies=32, frequency_init_scale=0.05, lite=False)
            self.gam_w = nn.Parameter(torch.randn(n_num, 16) * (16 ** -0.5))
            self.gam_b = nn.Parameter(torch.zeros(1))
            self.cat_lin = nn.Linear(n_cat, 1, bias=False)
            d_in = n_num * 16 + n_cat
            self.mlp = nn.Sequential(
                nn.Dropout(0.35),
                nn.Linear(d_in, 256),
                nn.SiLU(),
                nn.Dropout(0.35),
                nn.Linear(256, 1),
            )

        def forward(self, xq: torch.Tensor, xc: torch.Tensor) -> torch.Tensor:
            e = self.emb(xq)
            gam = torch.einsum("bfd,fd->bf", e, self.gam_w).sum(dim=1) + self.gam_b + self.cat_lin(xc).squeeze(-1)
            return gam + self.mlp(torch.cat([e.flatten(1), xc], dim=1)).squeeze(-1)

    n_num, n_cat = Xq_tr.shape[1], Xc_tr.shape[1]
    loss_fn = nn.BCEWithLogitsLoss()
    bs = 512

    if kind == "resgated":
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=sd)
        in_tr, in_va = next(sss.split(Xq_tr, y_tr))
        model = ResGatedPLRNet(n_num, n_cat, 256)
        epochs = 20
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=epochs, steps_per_epoch=(len(in_tr) + bs - 1) // bs)
        qn_in = torch.from_numpy(np.array(Xq_tr[in_tr], copy=True))
        cn_in = torch.from_numpy(np.array(Xc_tr[in_tr], copy=True))
        y_in = torch.from_numpy(y_tr[in_tr].astype(np.float32))
        qn_iv = torch.from_numpy(np.array(Xq_tr[in_va], copy=True))
        cn_iv = torch.from_numpy(np.array(Xc_tr[in_va], copy=True))
        y_iv = y_tr[in_va]
        ema = {k: v.clone() for k, v in model.state_dict().items()}
        best_ll, best_state = 999.0, None
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(in_tr))
            for i in range(0, len(in_tr), bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                loss_fn(model(qn_in[idx], cn_in[idx]), y_in[idx]).backward()
                opt.step()
                sched.step()
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        ema[k].mul_(0.995).add_(v, alpha=0.005)
            if ep >= 5:
                bak = {k: v.clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema)
            model.eval()
            with torch.no_grad():
                p_iv = torch.sigmoid(model(qn_iv, cn_iv)).numpy()
                cur = log_loss(y_iv, p_iv)
                if cur < best_ll:
                    best_ll, best_state = cur, {k: v.clone() for k, v in model.state_dict().items()}
            if ep >= 5:
                model.load_state_dict(bak)
        model.load_state_dict(best_state)
    else:
        # PLR_Plus_40 trained on 100% of tr_idx with fixed 17-epoch OneCycle + SWA over final 4 epochs (zero va_idx leak!)
        model = PLRPlusNet(n_num, n_cat)
        epochs = 17
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=epochs, steps_per_epoch=(len(Xq_tr) + bs - 1) // bs)
        qn_in = torch.from_numpy(np.array(Xq_tr, copy=True))
        cn_in = torch.from_numpy(np.array(Xc_tr, copy=True))
        y_in = torch.from_numpy(y_tr.astype(np.float32))
        swa_state = None
        swa_n = 0
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(Xq_tr))
            for i in range(0, len(Xq_tr), bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                loss_fn(model(qn_in[idx], cn_in[idx]), y_in[idx]).backward()
                opt.step()
                sched.step()
            if ep >= epochs - 4:
                cur_s = {k: v.clone() for k, v in model.state_dict().items()}
                if swa_state is None:
                    swa_state = cur_s
                else:
                    for k in swa_state:
                        swa_state[k] += cur_s[k]
                swa_n += 1
        for k in swa_state:
            swa_state[k] /= float(swa_n)
        model.load_state_dict(swa_state)

    model.eval()
    qn_va = torch.from_numpy(np.array(Xq_va, copy=True))
    cn_va = torch.from_numpy(np.array(Xc_va, copy=True))
    qn_te = torch.from_numpy(np.array(Xq_te, copy=True))
    cn_te = torch.from_numpy(np.array(Xc_te, copy=True))
    with torch.no_grad():
        p_va = torch.sigmoid(model(qn_va, cn_va)).numpy()
        p_te = torch.sigmoid(model(qn_te, cn_te)).numpy()
    return logit(np.clip(p_va, 1e-6, 1.0 - 1e-6)), logit(np.clip(p_te, 1e-6, 1.0 - 1e-6))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-repeats", action="store_true")
    args = parser.parse_args()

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
    Z_v3_oof = np.stack([np.load(V5_CACHE / f"v3_{m}_oof_logits.npy") for m in v3_names], -1)
    Z_v3_te = np.stack([np.load(V5_CACHE / f"v3_{m}_test_logits.npy") for m in v3_names], -1)
    plr35_oof = np.load(V5_CACHE / "v3_PLR_35_oof_logits.npy")

    res_oof = np.zeros((3, len(tr)))
    res_te = np.zeros((3, len(te)))
    plus_oof = np.zeros((3, len(tr)))
    plus_te = np.zeros((3, len(te)))

    n_reps = 3 if args.all_repeats else 1
    with ProcessPoolExecutor(max_workers=3) as pool:
        for rep in range(n_reps):
            rseed = REPEAT_SEEDS[rep]
            for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
                ft0 = time.time()
                y_tr, y_va = y[tr_idx], y[va_idx]
                X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
                ranked_num = [c for c in fold_rankings[(rep, fold)] if c not in cat_cols]
                cols60 = ranked_num[:60]

                ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
                ohe_tr = ohe.fit_transform(X_tr[cat_cols]).astype(np.float32)
                ohe_va = ohe.transform(X_va[cat_cols]).astype(np.float32)
                ohe_te = ohe.transform(X_te[cat_cols]).astype(np.float32)

                qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=rseed + fold)
                qt.fit(pd.concat([X_tr[cols60], X_te[cols60]], ignore_index=True))
                Xq60_tr = qt.transform(X_tr[cols60]).astype(np.float32)
                Xq60_va = qt.transform(X_va[cols60]).astype(np.float32)
                Xq60_te = qt.transform(X_te[cols60]).astype(np.float32)

                zcols = [c for c in X_tr.columns if c.endswith("_rec3_zero") or c.endswith("_past3_zero")]
                Xc_tr = np.hstack([ohe_tr, X_tr[zcols].values.astype(np.float32)])
                Xc_va = np.hstack([ohe_va, X_va[zcols].values.astype(np.float32)])
                Xc_te = np.hstack([ohe_te, X_te[zcols].values.astype(np.float32)])

                t_res = [("resgated", rseed + fold * 100 + sd, Xq60_tr, Xc_tr, y_tr, Xq60_va, Xc_va, Xq60_te, Xc_te) for sd in range(3)]
                t_plus = [("plrplus", rseed + fold * 100 + sd, Xq60_tr[:, :40], Xc_tr, y_tr, Xq60_va[:, :40], Xc_va, Xq60_te[:, :40], Xc_te) for sd in range(3)]

                r1 = list(pool.map(_train_dl_worker, t_res))
                r2 = list(pool.map(_train_dl_worker, t_plus))
                res_oof[rep, va_idx] = np.mean([x[0] for x in r1], axis=0)
                res_te[rep] += np.mean([x[1] for x in r1], axis=0) / N_SPLITS
                plus_oof[rep, va_idx] = np.mean([x[0] for x in r2], axis=0)
                plus_te[rep] += np.mean([x[1] for x in r2], axis=0) / N_SPLITS

                print(
                    f"R{rep}F{fold} ({time.time()-ft0:4.1f}s) | ResGated60={score(y_va, expit(res_oof[rep, va_idx])):.5f} | PLRPlus40={score(y_va, expit(plus_oof[rep, va_idx])):.5f} | PLR35={score(y_va, expit(plr35_oof[rep, va_idx])):.5f}",
                    flush=True,
                )

            so_base, _, _ = eval_constrained_seg_stacker(Z_v3_oof[rep:rep+1], Z_v3_te[rep:rep+1], y, seg_tr, seg_te, [splits[rep]], lam=0.005)
            sc_b = score(y, expit(so_base[0]))
            for mname, arr_o, arr_t in [("ResGated60", res_oof[rep], res_te[rep]), ("PLRPlus40", plus_oof[rep], plus_te[rep])]:
                so_p, _, ip = eval_constrained_seg_stacker(
                    np.concatenate([Z_v3_oof[rep:rep+1], arr_o[None, ..., None]], -1),
                    np.concatenate([Z_v3_te[rep:rep+1], arr_t[None, ..., None]], -1),
                    y, seg_tr, seg_te, [splits[rep]], lam=0.005,
                )
                sc_p = score(y, expit(so_p[0]))
                print(
                    f"  Rep{rep} {mname:10s} standalone={score(y, expit(arr_o)):.5f} | Stack v3={sc_b:.5f} -> {sc_p:.5f} (d={sc_p-sc_b:+.6f}) w={np.round(ip['mean_w'], 4)}",
                    flush=True,
                )

    if args.all_repeats:
        np.save(V7_CACHE / "resgated60_oof.npy", res_oof)
        np.save(V7_CACHE / "resgated60_te.npy", res_te)
        np.save(V7_CACHE / "plrplus40_oof.npy", plus_oof)
        np.save(V7_CACHE / "plrplus40_te.npy", plus_te)
    else:
        np.save(V7_CACHE / "resgated60_rep0_oof.npy", res_oof[0])
        np.save(V7_CACHE / "resgated60_rep0_te.npy", res_te[0])
        np.save(V7_CACHE / "plrplus40_rep0_oof.npy", plus_oof[0])
        np.save(V7_CACHE / "plrplus40_rep0_te.npy", plus_te[0])


if __name__ == "__main__":
    main()
