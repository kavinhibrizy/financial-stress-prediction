"""Phase 2d: TabM (BatchEnsemble k=32 with PiecewiseLinearEmbeddings version='B') on PLR_35 inputs.

Supports `--benchmark` to time Repeat 0 Fold 0 before launching all 15 folds.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from features_v4 import add_fold_scale_log_ratios, build_features_v4
from utils import (
    N_SPLITS,
    REPEAT_SEEDS,
    SEED,
    get_cv_splits,
    paired_comparison,
    score,
    set_global_determinism,
)


def _train_tabm_seed(args):
    import numpy as np
    import torch
    import torch.nn as nn
    from scipy.special import logit
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedShuffleSplit
    from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins

    torch.set_num_threads(args_threads := args[-1])
    sd, Xq_tr, Xc_tr, y_tr, Xq_va, Xc_va, Xq_te, Xc_te, k_ens, max_epochs, d_hid, batch_size, lr_max, _ = args
    torch.manual_seed(sd)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=sd)
    in_tr, in_va = next(sss.split(Xq_tr, y_tr))

    x_tr_t = torch.from_numpy(Xq_tr[in_tr])
    bins = compute_bins(x_tr_t, n_bins=32)

    class BatchEnsembleLinear(nn.Module):
        def __init__(self, in_features: int, out_features: int, k: int) -> None:
            super().__init__()
            self.linear = nn.Linear(in_features, out_features, bias=False)
            self.r = nn.Parameter(torch.empty(1, k, in_features))
            self.s = nn.Parameter(torch.empty(1, k, out_features))
            self.bias = nn.Parameter(torch.zeros(1, k, out_features))
            with torch.no_grad():
                self.r.copy_(torch.randint(0, 2, self.r.shape).float() * 2.0 - 1.0)
                self.s.copy_(torch.randint(0, 2, self.s.shape).float() * 2.0 - 1.0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, k, in_features)
            return self.linear(x * self.r) * self.s + self.bias

    class TabMNet(nn.Module):
        def __init__(self, bins_list, xc_dim: int, k: int, d_emb: int = 8, d_hid: int = 192) -> None:
            super().__init__()
            self.k = k
            self.emb = PiecewiseLinearEmbeddings(bins_list, d_embedding=d_emb, activation=False, version="B")
            in_dim = len(bins_list) * d_emb + xc_dim
            self.in_norm = nn.LayerNorm(in_dim)
            self.l1 = BatchEnsembleLinear(in_dim, d_hid, k)
            self.l2 = BatchEnsembleLinear(d_hid, d_hid, k)
            self.act = nn.SiLU()
            self.drop = nn.Dropout(0.25)
            self.head_w = nn.Parameter(torch.empty(k, d_hid))
            self.head_b = nn.Parameter(torch.zeros(k))
            nn.init.normal_(self.head_w, std=d_hid ** -0.5)

        def forward(self, xq: torch.Tensor, xc: torch.Tensor) -> torch.Tensor:
            e = self.emb(xq).flatten(1)
            x = self.in_norm(torch.cat([e, xc], dim=1))
            h = x.unsqueeze(1).expand(-1, self.k, -1)
            h = self.drop(self.act(self.l1(h)))
            h = self.drop(self.act(self.l2(h)))
            return torch.einsum("bkh,kh->bk", h, self.head_w) + self.head_b

    model = TabMNet(bins, Xc_tr.shape[1], k=k_ens, d_hid=d_hid)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max / 2.0, weight_decay=5e-3)
    n_in = len(in_tr)
    steps_per_epoch = (n_in + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr_max, epochs=max_epochs, steps_per_epoch=steps_per_epoch
    )
    loss_fn = nn.BCEWithLogitsLoss()

    xq_in = x_tr_t
    xc_in = torch.from_numpy(Xc_tr[in_tr])
    y_in = torch.from_numpy(y_tr[in_tr].astype(np.float32))

    xq_iv = torch.from_numpy(Xq_tr[in_va])
    xc_iv = torch.from_numpy(Xc_tr[in_va])
    y_iv = y_tr[in_va]

    xq_va_t, xc_va_t = torch.from_numpy(Xq_va), torch.from_numpy(Xc_va)
    xq_te_t, xc_te_t = torch.from_numpy(Xq_te), torch.from_numpy(Xc_te)

    best_ll = 999.0
    best_ep = 0
    best_state = None
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(n_in)
        for i in range(0, n_in, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            logits_bk = model(xq_in[idx], xc_in[idx])
            loss_fn(logits_bk, y_in[idx].unsqueeze(1).expand(-1, k_ens)).backward()
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            p_iv = torch.sigmoid(model(xq_iv, xc_iv)).mean(dim=1).numpy()
            cur_ll = log_loss(y_iv, p_iv)
            if cur_ll < best_ll:
                best_ll = cur_ll
                best_ep = ep + 1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        # Batched eval to avoid large (N, 32, 192) peak RAM
        def _pred_mean_prob(xqn, xcn):
            out = []
            for j in range(0, len(xqn), 2048):
                out.append(torch.sigmoid(model(xqn[j : j + 2048], xcn[j : j + 2048])).mean(dim=1).numpy())
            return np.concatenate(out)

        p_va = _pred_mean_prob(xq_va_t, xc_va_t)
        p_te = _pred_mean_prob(xq_te_t, xc_te_t)

    return (
        logit(np.clip(p_va, 1e-6, 1.0 - 1e-6)),
        logit(np.clip(p_te, 1e-6, 1.0 - 1e-6)),
        best_ll,
        best_ep,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--k-ens", type=int, default=32)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--d-hid", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr-max", type=float, default=3e-3)
    args = parser.parse_args()

    set_global_determinism(SEED)
    ROOT = Path(__file__).resolve().parent.parent
    V5_DIR = Path(__file__).resolve().parent
    CACHE_DIR = V5_DIR / "cache"

    tr = pd.read_csv(ROOT / "Train.csv")
    te = pd.read_csv(ROOT / "Test.csv")
    TARGET = "liquidity_stress_next_30d"
    ID_COL = "ID"
    raw_cols = [c for c in tr.columns if c not in [ID_COL, TARGET]]
    y = tr[TARGET].values
    splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

    with open(CACHE_DIR / "v4_fold_rankings.pkl", "rb") as f:
        fold_rankings = pickle.load(f)

    X_v4 = build_features_v4(tr[raw_cols])
    X_te_v4 = build_features_v4(te[raw_cols])
    cat_cols = X_v4.select_dtypes(include=["object", "string"]).columns.tolist()
    for c in cat_cols:
        X_v4[c] = X_v4[c].astype("category")
        X_te_v4[c] = pd.Categorical(X_te_v4[c], categories=X_v4[c].cat.categories)

    print(
        f"TabM config: k={args.k_ens}, seeds={args.seeds}, epochs={args.epochs}, d_hid={args.d_hid}, bs={args.batch_size}, lr_max={args.lr_max}",
        flush=True,
    )

    tabm_oof = np.zeros((len(REPEAT_SEEDS), len(tr)))
    tabm_te = np.zeros((len(REPEAT_SEEDS), len(te)))

    threads = 10 if args.seeds == 1 else 2
    workers = min(4, args.seeds)
    pool = ProcessPoolExecutor(max_workers=workers) if args.seeds > 1 else None
    try:
        for rep, rseed in enumerate(REPEAT_SEEDS):
            for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
                ft0 = time.time()
                y_tr, y_va = y[tr_idx], y[va_idx]
                X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
                ranked = fold_rankings[(rep, fold)]
                cand35 = [c for c in ranked if c not in cat_cols][:35]
                cols35 = [c for c in cand35 if X_tr[c].nunique() > 5]

                ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
                ohe_tr = ohe.fit_transform(X_tr[cat_cols]).astype(np.float32)
                ohe_va = ohe.transform(X_va[cat_cols]).astype(np.float32)
                ohe_te = ohe.transform(X_te[cat_cols]).astype(np.float32)

                qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=rseed + fold)
                qt.fit(pd.concat([X_tr[cols35], X_te[cols35]], ignore_index=True))
                Xq_tr = qt.transform(X_tr[cols35]).astype(np.float32)
                Xq_va = qt.transform(X_va[cols35]).astype(np.float32)
                Xq_te = qt.transform(X_te[cols35]).astype(np.float32)

                zcols = [c for c in X_tr.columns if c.endswith("_rec3_zero") or c.endswith("_past3_zero")]
                Xc_tr = np.hstack([ohe_tr, X_tr[zcols].values.astype(np.float32)])
                Xc_va = np.hstack([ohe_va, X_va[zcols].values.astype(np.float32)])
                Xc_te = np.hstack([ohe_te, X_te[zcols].values.astype(np.float32)])

                tasks = [
                    (
                        rseed + fold * 100 + sd,
                        Xq_tr,
                        Xc_tr,
                        y_tr,
                        Xq_va,
                        Xc_va,
                        Xq_te,
                        Xc_te,
                        args.k_ens,
                        args.epochs,
                        args.d_hid,
                        args.batch_size,
                        args.lr_max,
                        threads,
                    )
                    for sd in range(args.seeds)
                ]
                res_list = [_train_tabm_seed(tasks[0])] if pool is None else list(pool.map(_train_tabm_seed, tasks))
                va_seeds = [r[0] for r in res_list]
                te_seeds = [r[1] for r in res_list]
                in_lls = [r[2] for r in res_list]
                best_eps = [r[3] for r in res_list]

                fold_oof_l = np.mean(va_seeds, axis=0)
                tabm_oof[rep, va_idx] = fold_oof_l
                tabm_te[rep] += np.mean(te_seeds, axis=0) / N_SPLITS
                p_va = expit(fold_oof_l)
                print(
                    f"R{rep}F{fold} ({time.time()-ft0:4.1f}s) | TabM_k{args.k_ens} LL={log_loss(y_va, p_va):.5f} Score={score(y_va, p_va):.5f} | innerLL={np.mean(in_lls):.5f} eps={best_eps}",
                    flush=True,
                )
                if args.benchmark:
                    return
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    np.save(CACHE_DIR / "p2d_TabM_oof_logits.npy", tabm_oof)
    np.save(CACHE_DIR / "p2d_TabM_test_logits.npy", tabm_te)

    bag_p = expit(tabm_oof.mean(axis=0))
    standalone_ll = log_loss(y, bag_p)
    standalone_auc = roc_auc_score(y, bag_p)
    standalone_sc = score(y, bag_p)
    print(f"\n=== STANDALONE TabM k={args.k_ens} (bagged 3 repeats) ===", flush=True)
    print(f"  LL={standalone_ll:.5f} | AUC={standalone_auc:.5f} | Score={standalone_sc:.5f}", flush=True)

    plr35_oof = np.load(CACHE_DIR / "v3_PLR_35_oof_logits.npy")
    res_vs_plr = paired_comparison(expit(tabm_oof), expit(plr35_oof), y, splits, "TabM", "PLR_35")
    print(
        f"  vs PLR_35 -> delta={res_vs_plr['delta']:+.6f} ± {res_vs_plr['se']:.6f} (t={res_vs_plr['t_stat']:+.2f}), pos_rep={res_vs_plr['pos_repeats']}/3",
        flush=True,
    )

    from stacker import eval_equal_weight_logit, eval_constrained_seg_stacker
    from utils import SEG_MAP
    seg_tr = tr["segment"].map(SEG_MAP).values
    seg_te = te["segment"].map(SEG_MAP).values
    base_names = ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]
    Z_base_oof = np.stack([np.load(CACHE_DIR / f"v3_{m}_oof_logits.npy") for m in base_names], axis=-1)
    Z_base_te = np.stack([np.load(CACHE_DIR / f"v3_{m}_test_logits.npy") for m in base_names], axis=-1)
    Z_plus_oof = np.concatenate([Z_base_oof, tabm_oof[..., None]], axis=-1)
    Z_plus_te = np.concatenate([Z_base_te, tabm_te[..., None]], axis=-1)
    eq_base_oof, _, _ = eval_equal_weight_logit(Z_base_oof, Z_base_te, y, splits)
    eq_plus_oof, _, _ = eval_equal_weight_logit(Z_plus_oof, Z_plus_te, y, splits)
    seg_base_oof = np.load(CACHE_DIR / "v3_segstack_oof_logits.npy")
    seg_plus_oof, _, info_seg = eval_constrained_seg_stacker(Z_plus_oof, Z_plus_te, y, seg_tr, seg_te, splits, lam=0.005)
    res_eq = paired_comparison(expit(eq_plus_oof), expit(eq_base_oof), y, splits, "Eq+TabM", "EqBase")
    res_seg = paired_comparison(expit(seg_plus_oof), expit(seg_base_oof), y, splits, "Seg+TabM", "SegBase")
    print(f"  Stack EqualWeight -> delta={res_eq['delta']:+.6f} ± {res_eq['se']:.6f} (t={res_eq['t_stat']:+.2f}), pos_rep={res_eq['pos_repeats']}/3, bag_Score={res_eq['bag_score']:.5f} (bag_delta={res_eq['bag_delta']:+.6f}) | PASS={res_eq['passed']}", flush=True)
    print(f"  Stack SegStack    -> delta={res_seg['delta']:+.6f} ± {res_seg['se']:.6f} (t={res_seg['t_stat']:+.2f}), pos_rep={res_seg['pos_repeats']}/3, bag_Score={res_seg['bag_score']:.5f} (bag_delta={res_seg['bag_delta']:+.6f}) | PASS={res_seg['passed']}", flush=True)
    print(f"  TabM SegStack weights: {np.round(info_seg['mean_w'], 4)}", flush=True)


if __name__ == "__main__":
    main()
