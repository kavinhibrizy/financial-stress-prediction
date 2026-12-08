"""Run SeqTab_BiGRU_PLR40 across Repeat 0 (5 folds) first; auto-continue to Repeats 1-2 if Repeat 0 improves the stack."""

from __future__ import annotations

import argparse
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

from exp5_interactions_and_sweep import apply_segstack_slopes, fit_segstack_with_slopes
from features_v4 import CHANNELS, MONTHS_OLD_TO_NEW, add_fold_scale_log_ratios, build_features_v4
from stacker import eval_constrained_seg_stacker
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

COUNTER_COL = {
    "paybill": "companies",
    "merchantpay": "merchants",
    "transfer_from_bank": "banks",
    "mm_send": "recipients",
    "received": "senders",
    "deposit": "agents",
    "withdraw": "agents",
}


def build_raw_seq_tensor(df_raw: pd.DataFrame) -> np.ndarray:
    feats = []
    for ch, _ in CHANNELS:
        for stat in ["volume", "total_value", "highest_amount", COUNTER_COL[ch]]:
            arr = np.stack([df_raw[f"{m}_{ch}_{stat}"].to_numpy(dtype=np.float32) for m in MONTHS_OLD_TO_NEW], axis=1)
            feats.append(np.log1p(np.maximum(arr, 0.0)))
        vol = np.stack([df_raw[f"{m}_{ch}_volume"].to_numpy(dtype=np.float32) for m in MONTHS_OLD_TO_NEW], axis=1)
        feats.append((vol > 0).astype(np.float32))
    bal = np.stack([df_raw[f"{m}_daily_avg_bal"].to_numpy(dtype=np.float32) for m in MONTHS_OLD_TO_NEW], axis=1)
    feats.append(np.log1p(np.maximum(bal, 0.0)))
    return np.stack(feats, axis=-1).astype(np.float32)


def _train_seqtab_seed(args):
    import numpy as np
    import torch
    import torch.nn as nn
    from rtdl_num_embeddings import PeriodicEmbeddings
    from scipy.special import logit
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedShuffleSplit

    torch.set_num_threads(6)
    sd, seq_tr, Xq_tr, Xc_tr, y_tr, seq_va, Xq_va, Xc_va, seq_te, Xq_te, Xc_te, epochs = args
    torch.manual_seed(sd)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=sd)
    in_tr, in_va = next(sss.split(Xq_tr, y_tr))

    class SeqTabBiGRUPLR(nn.Module):
        def __init__(self, seq_dim: int, n_num: int, n_cat: int) -> None:
            super().__init__()
            self.seq_in = nn.Sequential(nn.Linear(seq_dim, 64), nn.LayerNorm(64), nn.GELU())
            self.gru = nn.GRU(64, 48, num_layers=1, batch_first=True, bidirectional=True)
            self.attn_q = nn.Linear(96, 1)
            self.emb = PeriodicEmbeddings(n_num, d_embedding=12, n_frequencies=32, frequency_init_scale=0.05, lite=False)
            tab_in = n_num * 12 + n_cat
            self.tab_proj = nn.Sequential(nn.Linear(tab_in, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(0.35))
            self.fuse = nn.Sequential(
                nn.LayerNorm(96 + 192),
                nn.Dropout(0.30),
                nn.Linear(96 + 192, 128),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(128, 1),
            )
            self.tab_skip = nn.Linear(tab_in, 1)

        def forward(self, seq: torch.Tensor, xq: torch.Tensor, xc: torch.Tensor) -> torch.Tensor:
            s_h, _ = self.gru(self.seq_in(seq))
            w = torch.softmax(self.attn_q(s_h), dim=1)
            s_pool = (w * s_h).sum(dim=1)
            t_raw = torch.cat([self.emb(xq).flatten(1), xc], dim=1)
            t_h = self.tab_proj(t_raw)
            return (self.fuse(torch.cat([s_pool, t_h], dim=1)) + self.tab_skip(t_raw)).squeeze(-1)

    model = SeqTabBiGRUPLR(seq_tr.shape[2], Xq_tr.shape[1], Xc_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-2)
    n_in = len(in_tr)
    bs = 512
    steps_per_ep = (n_in + bs - 1) // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=epochs, steps_per_epoch=steps_per_ep)
    loss_fn = nn.BCEWithLogitsLoss()

    s_in = torch.from_numpy(np.array(seq_tr[in_tr], copy=True))
    q_in = torch.from_numpy(np.array(Xq_tr[in_tr], copy=True))
    c_in = torch.from_numpy(np.array(Xc_tr[in_tr], copy=True))
    y_in = torch.from_numpy(y_tr[in_tr].astype(np.float32))

    s_iv = torch.from_numpy(np.array(seq_tr[in_va], copy=True))
    q_iv = torch.from_numpy(np.array(Xq_tr[in_va], copy=True))
    c_iv = torch.from_numpy(np.array(Xc_tr[in_va], copy=True))
    y_iv = y_tr[in_va]

    s_va = torch.from_numpy(np.array(seq_va, copy=True))
    q_va = torch.from_numpy(np.array(Xq_va, copy=True))
    c_va = torch.from_numpy(np.array(Xc_va, copy=True))

    s_te = torch.from_numpy(np.array(seq_te, copy=True))
    q_te = torch.from_numpy(np.array(Xq_te, copy=True))
    c_te = torch.from_numpy(np.array(Xc_te, copy=True))

    ema_state = {k: v.clone() for k, v in model.state_dict().items()}
    best_ll = 999.0
    best_ep = 0
    best_state = None

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_in)
        for i in range(0, n_in, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            z = model(s_in[idx], q_in[idx], c_in[idx])
            loss_fn(z, y_in[idx]).backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema_state[k].mul_(0.995).add_(v, alpha=0.005)

        if ep >= 5:
            backup = {k: v.clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state)
        model.eval()
        with torch.no_grad():
            p_iv = []
            for j in range(0, len(y_iv), 2048):
                p_iv.append(torch.sigmoid(model(s_iv[j : j + 2048], q_iv[j : j + 2048], c_iv[j : j + 2048])).numpy())
            cur = log_loss(y_iv, np.concatenate(p_iv))
            if cur < best_ll:
                best_ll = cur
                best_ep = ep + 1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep >= 5:
            model.load_state_dict(backup)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        def _pred(st, qt, ct):
            out = []
            for j in range(0, len(st), 2048):
                out.append(torch.sigmoid(model(st[j : j + 2048], qt[j : j + 2048], ct[j : j + 2048])).numpy())
            return np.concatenate(out)

        p_va = _pred(s_va, q_va, c_va)
        p_te = _pred(s_te, q_te, c_te)

    return logit(np.clip(p_va, 1e-6, 1.0 - 1e-6)), logit(np.clip(p_te, 1e-6, 1.0 - 1e-6)), best_ll, best_ep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--force-all", action="store_true")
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

    seq_tr_all = build_raw_seq_tensor(tr)
    seq_te_all = build_raw_seq_tensor(te)
    cont_idx = [i for i in range(36) if i not in [4, 9, 14, 19, 24, 29, 34]]

    v3_names = ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]
    Z_v3_oof = np.stack([np.load(V5_CACHE / f"v3_{m}_oof_logits.npy") for m in v3_names], -1)
    Z_v3_te = np.stack([np.load(V5_CACHE / f"v3_{m}_test_logits.npy") for m in v3_names], -1)
    plr35_oof = np.load(V5_CACHE / "v3_PLR_35_oof_logits.npy")

    seq_oof = np.zeros((3, len(tr)))
    seq_te = np.zeros((3, len(te)))

    with ProcessPoolExecutor(max_workers=min(3, args.seeds)) as pool:
        for rep, rseed in enumerate(REPEAT_SEEDS):
            for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
                ft0 = time.time()
                y_tr, y_va = y[tr_idx], y[va_idx]
                X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
                ranked_num = [c for c in fold_rankings[(rep, fold)] if c not in cat_cols]
                cols40 = ranked_num[:40]

                ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
                ohe_tr = ohe.fit_transform(X_tr[cat_cols]).astype(np.float32)
                ohe_va = ohe.transform(X_va[cat_cols]).astype(np.float32)
                ohe_te = ohe.transform(X_te[cat_cols]).astype(np.float32)

                qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=rseed + fold)
                qt.fit(pd.concat([X_tr[cols40], X_te[cols40]], ignore_index=True))
                Xq_tr = qt.transform(X_tr[cols40]).astype(np.float32)
                Xq_va = qt.transform(X_va[cols40]).astype(np.float32)
                Xq_te = qt.transform(X_te[cols40]).astype(np.float32)

                zcols = [c for c in X_tr.columns if c.endswith("_rec3_zero") or c.endswith("_past3_zero")]
                Xc_tr = np.hstack([ohe_tr, X_tr[zcols].values.astype(np.float32)])
                Xc_va = np.hstack([ohe_va, X_va[zcols].values.astype(np.float32)])
                Xc_te = np.hstack([ohe_te, X_te[zcols].values.astype(np.float32)])

                s_tr = seq_tr_all[tr_idx].copy()
                s_va = seq_tr_all[va_idx].copy()
                s_te = seq_te_all.copy()
                mu_s = s_tr[:, :, cont_idx].mean(axis=(0, 1), keepdims=True)
                sd_s = np.maximum(s_tr[:, :, cont_idx].std(axis=(0, 1), keepdims=True), 1e-4)
                s_tr[:, :, cont_idx] = np.clip((s_tr[:, :, cont_idx] - mu_s) / sd_s, -8.0, 8.0)
                s_va[:, :, cont_idx] = np.clip((s_va[:, :, cont_idx] - mu_s) / sd_s, -8.0, 8.0)
                s_te[:, :, cont_idx] = np.clip((s_te[:, :, cont_idx] - mu_s) / sd_s, -8.0, 8.0)

                tasks = [
                    (rseed + fold * 100 + sd, s_tr, Xq_tr, Xc_tr, y_tr, s_va, Xq_va, Xc_va, s_te, Xq_te, Xc_te, args.epochs)
                    for sd in range(args.seeds)
                ]
                res_list = list(pool.map(_train_seqtab_seed, tasks))
                fold_va_l = np.mean([r[0] for r in res_list], axis=0)
                fold_te_l = np.mean([r[1] for r in res_list], axis=0)
                eps = [r[3] for r in res_list]

                seq_oof[rep, va_idx] = fold_va_l
                seq_te[rep] += fold_te_l / N_SPLITS
                p_va = expit(fold_va_l)
                print(
                    f"R{rep}F{fold} ({time.time()-ft0:4.1f}s) | SeqTab LL={log_loss(y_va, p_va):.5f} Score={score(y_va, p_va):.5f} | PLR35={score(y_va, expit(plr35_oof[rep, va_idx])):.5f} | eps={eps}",
                    flush=True,
                )

            if rep == 0:
                np.save(V7_CACHE / "seqtab_rep0_oof.npy", seq_oof[0])
                np.save(V7_CACHE / "seqtab_rep0_te.npy", seq_te[0])
                so_base, _, _ = eval_constrained_seg_stacker(Z_v3_oof[0:1], Z_v3_te[0:1], y, seg_tr, seg_te, [splits[0]], lam=0.005)
                so_plus, _, info_p = eval_constrained_seg_stacker(
                    np.concatenate([Z_v3_oof[0:1], seq_oof[0:1, ..., None]], -1),
                    np.concatenate([Z_v3_te[0:1], seq_te[0:1, ..., None]], -1),
                    y, seg_tr, seg_te, [splits[0]], lam=0.005,
                )
                sc_b = score(y, expit(so_base[0]))
                sc_p = score(y, expit(so_plus[0]))
                print(
                    f"=== Repeat 0 Stack Check: v3={sc_b:.5f} -> v3+SeqTab={sc_p:.5f} (delta={sc_p-sc_b:+.6f}) | w={np.round(info_p['mean_w'], 4)} ===",
                    flush=True,
                )
                if not args.force_all and (sc_p - sc_b) < 0.00005:
                    print("Repeat 0 stack delta < +0.00005 -> stopping early.", flush=True)
                    return

    np.save(V7_CACHE / "seqtab_oof_logits.npy", seq_oof)
    np.save(V7_CACHE / "seqtab_test_logits.npy", seq_te)

    bag_p = expit(seq_oof.mean(axis=0))
    print(f"\n=== STANDALONE SeqTab_BiGRU_PLR40 (bagged 3 repeats): LL={log_loss(y, bag_p):.5f} AUC={roc_auc_score(y, bag_p):.5f} Score={score(y, bag_p):.5f} ===", flush=True)

    so_base_3, _, _ = eval_constrained_seg_stacker(Z_v3_oof, Z_v3_te, y, seg_tr, seg_te, splits, lam=0.005)
    so_plus_3, _, info_3 = eval_constrained_seg_stacker(
        np.concatenate([Z_v3_oof, seq_oof[..., None]], -1),
        np.concatenate([Z_v3_te, seq_te[..., None]], -1),
        y, seg_tr, seg_te, splits, lam=0.005,
    )
    r_seg = paired_comparison(expit(so_plus_3), expit(so_base_3), y, splits, "v3+SeqTab", "v3")
    print(
        f"  Stack SegStack(0.005) -> delta={r_seg['delta']:+.6f} ± {r_seg['se']:.6f} (t={r_seg['t_stat']:+.2f}), pos_rep={r_seg['pos_repeats']}/3 | bag_LL={r_seg['bag_ll']:.5f} Score={r_seg['bag_score']:.5f} (bag_d={r_seg['bag_delta']:+.6f})",
        flush=True,
    )
    print(f"  Weights: {dict(zip(v3_names + ['SeqTab'], np.round(info_3['mean_w'], 4)))}", flush=True)


if __name__ == "__main__":
    main()
