"""Benchmark 4 custom PyTorch Deep Learning architectures on R0F0 (strictly leak-free inner-val early stopping):
1. PLR_35_innerval (fair baseline without va_idx epoch leakage)
2. NAM_PLR_120 (Smooth Neural Additive PLR over 120 features + top-40 interaction stream)
3. ResGated_PLR_60 (PeriodicEmbeddings + Residual SwiGLU + linear skip + weight EMA)
4. FT_Transformer_PLR (48 Periodic numeric tokens + 5 Cat tokens + [CLS] + 2-layer Self-Attention)
5. SeqTab_BiGRU_PLR (6-month log1p+active_mask BiGRU+Attn fused with PLR_40)
"""

from __future__ import annotations

import copy
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rtdl_num_embeddings import PeriodicEmbeddings
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

from features_v4 import CHANNELS, MONTHS_OLD_TO_NEW, add_fold_scale_log_ratios, build_features_v4
from utils import N_SPLITS, REPEAT_SEEDS, SEED, get_cv_splits, score, set_global_determinism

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
    """Build (N, 6, 36) tensor (oldest m6 -> newest m1): 29 log1p(x) metrics + 7 active channel flags."""
    feats = []
    for ch, _ in CHANNELS:
        for stat in ["volume", "total_value", "highest_amount", COUNTER_COL[ch]]:
            arr = np.stack([df_raw[f"{m}_{ch}_{stat}"].to_numpy(dtype=np.float32) for m in MONTHS_OLD_TO_NEW], axis=1)
            feats.append(np.log1p(np.maximum(arr, 0.0)))
        vol = np.stack([df_raw[f"{m}_{ch}_volume"].to_numpy(dtype=np.float32) for m in MONTHS_OLD_TO_NEW], axis=1)
        feats.append((vol > 0).astype(np.float32))
    bal = np.stack([df_raw[f"{m}_daily_avg_bal"].to_numpy(dtype=np.float32) for m in MONTHS_OLD_TO_NEW], axis=1)
    feats.append(np.log1p(np.maximum(bal, 0.0)))
    return np.stack(feats, axis=-1).astype(np.float32)  # (N, 6, 36)


class NAMPLRNet(nn.Module):
    def __init__(self, n_add: int, n_inter_num: int, n_cat: int) -> None:
        super().__init__()
        self.n_inter_num = n_inter_num
        self.emb = PeriodicEmbeddings(n_add, d_embedding=12, n_frequencies=24, frequency_init_scale=0.05, lite=False)
        self.gam_w = nn.Parameter(torch.randn(n_add, 12) * (12 ** -0.5))
        self.gam_b = nn.Parameter(torch.zeros(1))
        self.cat_lin = nn.Linear(n_cat, 1, bias=False)
        self.feat_drop = nn.Dropout(0.15)
        inter_in = n_inter_num * 12 + n_cat
        self.inter_mlp = nn.Sequential(
            nn.LayerNorm(inter_in),
            nn.Dropout(0.35),
            nn.Linear(inter_in, 192),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(192, 64),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.inter_mlp[-1].weight)
        nn.init.zeros_(self.inter_mlp[-1].bias)

    def forward(self, xq: torch.Tensor, xc: torch.Tensor) -> torch.Tensor:
        e = self.emb(xq)  # (B, n_add, 12)
        # Main additive logit: per-feature nonlinear projection
        e_drop = self.feat_drop(e) if self.training else e
        gam = torch.einsum("bfd,fd->bf", e_drop, self.gam_w).sum(dim=1) + self.gam_b + self.cat_lin(xc).squeeze(-1)
        inter_in = torch.cat([e[:, : self.n_inter_num, :].flatten(1), xc], dim=1)
        return gam + self.inter_mlp(inter_in).squeeze(-1)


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


class FTTransformerPLR(nn.Module):
    def __init__(self, n_num: int, cat_cards: list[int], n_zflags: int, d_tok: int = 24) -> None:
        super().__init__()
        self.num_emb = PeriodicEmbeddings(n_num, d_embedding=d_tok, n_frequencies=24, frequency_init_scale=0.05, lite=False)
        self.cat_embs = nn.ModuleList([nn.Embedding(c, d_tok) for c in cat_cards])
        self.zf_proj = nn.Linear(n_zflags, d_tok)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_tok) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_tok, nhead=4, dim_feedforward=d_tok * 2, dropout=0.20, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.norm = nn.LayerNorm(d_tok * 2)
        self.head = nn.Linear(d_tok * 2, 1)
        # Plus additive PLR skip so calibration stays razor-sharp
        self.num_skip = nn.Linear(n_num * d_tok, 1)

    def forward(self, xq: torch.Tensor, x_cat_idx: torch.Tensor, x_zf: torch.Tensor) -> torch.Tensor:
        b = xq.shape[0]
        t_num = self.num_emb(xq)  # (B, n_num, d)
        t_cats = torch.stack([emb(x_cat_idx[:, i]) for i, emb in enumerate(self.cat_embs)], dim=1)
        t_zf = self.zf_proj(x_zf).unsqueeze(1)
        cls = self.cls_tok.expand(b, -1, -1)
        tokens = torch.cat([cls, t_num, t_cats, t_zf], dim=1)
        out = self.encoder(tokens)
        rep = torch.cat([out[:, 0], out[:, 1:].mean(dim=1)], dim=1)
        return self.head(self.norm(rep)).squeeze(-1) + self.num_skip(t_num.flatten(1)).squeeze(-1)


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
        s_h, _ = self.gru(self.seq_in(seq))  # (B, 6, 96)
        w = torch.softmax(self.attn_q(s_h), dim=1)
        s_pool = (w * s_h).sum(dim=1)  # (B, 96)
        t_raw = torch.cat([self.emb(xq).flatten(1), xc], dim=1)
        t_h = self.tab_proj(t_raw)
        return (self.fuse(torch.cat([s_pool, t_h], dim=1)) + self.tab_skip(t_raw)).squeeze(-1)


def train_eval_nn(name, make_model_fn, inputs_tr, y_tr, inputs_va, y_va, epochs=22, bs=512, lr=5e-4, max_lr=1e-3, wd=2e-2, use_ema=False):
    torch.set_num_threads(10)
    t0 = time.time()
    seeds = [42, 43, 44]
    va_preds = []
    in_lls = []
    eps_list = []

    for sd in seeds:
        torch.manual_seed(sd)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=sd)
        in_tr, in_va = next(sss.split(inputs_tr[0], y_tr))
        model = make_model_fn()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        n_in = len(in_tr)
        steps_per_ep = (n_in + bs - 1) // bs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, epochs=epochs, steps_per_epoch=steps_per_ep)
        loss_fn = nn.BCEWithLogitsLoss()

        ema_state = {k: v.clone() for k, v in model.state_dict().items()} if use_ema else None
        best_ll = 999.0
        best_ep = 0
        best_state = None

        tr_tensors = [torch.from_numpy(np.array(a[in_tr], copy=True)) for a in inputs_tr]
        iv_tensors = [torch.from_numpy(np.array(a[in_va], copy=True)) for a in inputs_tr]
        va_tensors = [torch.from_numpy(np.array(a, copy=True)) for a in inputs_va]
        y_in_t = torch.from_numpy(y_tr[in_tr].astype(np.float32))
        y_iv = y_tr[in_va]

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_in)
            for i in range(0, n_in, bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                z = model(*[t[idx] for t in tr_tensors])
                loss_fn(z, y_in_t[idx]).backward()
                opt.step()
                sched.step()
                if use_ema:
                    with torch.no_grad():
                        for k, v in model.state_dict().items():
                            ema_state[k].mul_(0.995).add_(v, alpha=0.005)

            eval_model = model
            if use_ema and ep >= 5:
                backup = {k: v.clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_state)
            model.eval()
            with torch.no_grad():
                p_iv = []
                for j in range(0, len(y_iv), 2048):
                    p_iv.append(torch.sigmoid(model(*[t[j : j + 2048] for t in iv_tensors])).numpy())
                cur = log_loss(y_iv, np.concatenate(p_iv))
                if cur < best_ll:
                    best_ll = cur
                    best_ep = ep + 1
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if use_ema and ep >= 5:
                model.load_state_dict(backup)

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            p_va = []
            for j in range(0, len(y_va), 2048):
                p_va.append(torch.sigmoid(model(*[t[j : j + 2048] for t in va_tensors])).numpy())
            p_va = np.concatenate(p_va)
        va_preds.append(logit(np.clip(p_va, 1e-6, 1.0 - 1e-6)))
        in_lls.append(best_ll)
        eps_list.append(best_ep)

    bag_va_l = np.mean(va_preds, axis=0)
    p_va_bag = expit(bag_va_l)
    ll = log_loss(y_va, p_va_bag)
    auc = roc_auc_score(y_va, p_va_bag)
    sc = score(y_va, p_va_bag)
    print(f"{name:22s} ({time.time()-t0:5.1f}s) | LL={ll:.5f} AUC={auc:.5f} Score={sc:.5f} | innerLL={np.mean(in_lls):.5f} eps={eps_list}", flush=True)
    return bag_va_l, sc


def main():
    set_global_determinism(SEED)
    ROOT = Path(__file__).resolve().parent.parent
    V5_CACHE = ROOT / "v5" / "cache"

    tr = pd.read_csv(ROOT / "Train.csv")
    te = pd.read_csv(ROOT / "Test.csv")
    raw_cols = [c for c in te.columns if c != "ID"]
    y = tr["liquidity_stress_next_30d"].values
    tr_idx, va_idx = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)[0][0]
    y_tr, y_va = y[tr_idx], y[va_idx]

    with open(V5_CACHE / "v4_fold_rankings.pkl", "rb") as f:
        fold_rankings = pickle.load(f)

    X_v4 = build_features_v4(tr[raw_cols])
    X_te_v4 = build_features_v4(te[raw_cols])
    cat_cols = X_v4.select_dtypes(include=["object", "string"]).columns.tolist()

    # Ordinal codes for FT-Transformer
    cat_codes_tr = np.column_stack([pd.Categorical(X_v4[c]).codes for c in cat_cols]).astype(np.int64)
    cat_cards = [int(cat_codes_tr[:, i].max()) + 1 for i in range(len(cat_cols))]

    for c in cat_cols:
        X_v4[c] = X_v4[c].astype("category")
        X_te_v4[c] = pd.Categorical(X_te_v4[c], categories=X_v4[c].cat.categories)

    X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
    ranked_num = [c for c in fold_rankings[(0, 0)] if c not in cat_cols]
    cols120 = ranked_num[:120]

    ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    ohe_tr = ohe.fit_transform(X_tr[cat_cols]).astype(np.float32)
    ohe_va = ohe.transform(X_va[cat_cols]).astype(np.float32)

    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=42)
    qt.fit(pd.concat([X_tr[cols120], X_te[cols120]], ignore_index=True))
    Xq120_tr = qt.transform(X_tr[cols120]).astype(np.float32)
    Xq120_va = qt.transform(X_va[cols120]).astype(np.float32)

    zcols = [c for c in X_tr.columns if c.endswith("_rec3_zero") or c.endswith("_past3_zero")]
    zf_tr = X_tr[zcols].values.astype(np.float32)
    zf_va = X_va[zcols].values.astype(np.float32)
    Xc_tr = np.hstack([ohe_tr, zf_tr]).astype(np.float32)
    Xc_va = np.hstack([ohe_va, zf_va]).astype(np.float32)

    # Sequence tensor standardized on tr_idx only (continuous cols 0..35 excluding active flags!)
    seq_all = build_raw_seq_tensor(tr)
    seq_tr = seq_all[tr_idx].copy()
    seq_va = seq_all[va_idx].copy()
    cont_idx = [i for i in range(36) if i not in [4, 9, 14, 19, 24, 29, 34]]
    mu_s = seq_tr[:, :, cont_idx].mean(axis=(0, 1), keepdims=True)
    sd_s = np.maximum(seq_tr[:, :, cont_idx].std(axis=(0, 1), keepdims=True), 1e-4)
    seq_tr[:, :, cont_idx] = np.clip((seq_tr[:, :, cont_idx] - mu_s) / sd_s, -8.0, 8.0)
    seq_va[:, :, cont_idx] = np.clip((seq_va[:, :, cont_idx] - mu_s) / sd_s, -8.0, 8.0)

    def make_plr35():
        m = nn.Module()
        m.emb = PeriodicEmbeddings(35, d_embedding=12, n_frequencies=32, frequency_init_scale=0.05, lite=False)
        m.head = nn.Sequential(nn.Linear(35 * 12 + Xc_tr.shape[1], 256), nn.SiLU(), nn.Dropout(0.35), nn.Linear(256, 1))
        m.forward = lambda xq, xc: m.head(torch.cat([m.emb(xq).flatten(1), xc], dim=1)).squeeze(-1)
        return m

    class PLR35Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = PeriodicEmbeddings(35, d_embedding=12, n_frequencies=32, frequency_init_scale=0.05, lite=False)
            self.head = nn.Sequential(nn.Linear(35 * 12 + Xc_tr.shape[1], 256), nn.SiLU(), nn.Dropout(0.35), nn.Linear(256, 1))
        def forward(self, xq, xc):
            return self.head(torch.cat([self.emb(xq).flatten(1), xc], dim=1)).squeeze(-1)

    print("=== BENCHMARKING 4 DL ARCHITECTURES ON R0F0 (3 seeds, leak-free inner-val) ===", flush=True)
    r_plr35_cached = np.load(V5_CACHE / "v3_PLR_35_oof_logits.npy")[0, va_idx]
    p_c = expit(r_plr35_cached)
    print(f"Cached v3_PLR_35       (ref  ) | LL={log_loss(y_va, p_c):.5f} AUC={roc_auc_score(y_va, p_c):.5f} Score={score(y_va, p_c):.5f}", flush=True)

    l_base, _ = train_eval_nn("PLR_35_innerval", PLR35Wrap, [Xq120_tr[:, :35], Xc_tr], y_tr, [Xq120_va[:, :35], Xc_va], y_va, epochs=18, lr=5e-4, max_lr=1e-3, wd=2e-2)
    l_nam, _ = train_eval_nn("NAM_PLR_120", lambda: NAMPLRNet(120, 40, Xc_tr.shape[1]), [Xq120_tr, Xc_tr], y_tr, [Xq120_va, Xc_va], y_va, epochs=22, lr=5e-4, max_lr=1.5e-3, wd=2e-2, use_ema=True)
    l_res, _ = train_eval_nn("ResGated_PLR_60", lambda: ResGatedPLRNet(60, Xc_tr.shape[1], 256), [Xq120_tr[:, :60], Xc_tr], y_tr, [Xq120_va[:, :60], Xc_va], y_va, epochs=22, lr=5e-4, max_lr=1e-3, wd=3e-2, use_ema=True)
    l_ft, _ = train_eval_nn("FT_Transformer_48", lambda: FTTransformerPLR(48, cat_cards, zf_tr.shape[1], 24), [Xq120_tr[:, :48], cat_codes_tr[tr_idx], zf_tr], y_tr, [Xq120_va[:, :48], cat_codes_tr[va_idx], zf_va], y_va, epochs=20, lr=5e-4, max_lr=1.5e-3, wd=2e-2, use_ema=True)
    l_seq, _ = train_eval_nn("SeqTab_BiGRU_PLR40", lambda: SeqTabBiGRUPLR(36, 40, Xc_tr.shape[1]), [seq_tr, Xq120_tr[:, :40], Xc_tr], y_tr, [seq_va, Xq120_va[:, :40], Xc_va], y_va, epochs=20, lr=5e-4, max_lr=1e-3, wd=2e-2, use_ema=True)

    # Quick blend checks against cached v3_segstack on R0F0
    v3_seg_r0f0 = np.load(V5_CACHE / "v3_segstack_oof_logits.npy")[0, va_idx]
    print(f"\nR0F0 v3_SegStack baseline Score = {score(y_va, expit(v3_seg_r0f0)):.5f} (LL={log_loss(y_va, expit(v3_seg_r0f0)):.5f})", flush=True)
    for mname, lg in [("NAM_PLR_120", l_nam), ("ResGated_PLR_60", l_res), ("FT_Transformer_48", l_ft), ("SeqTab_BiGRU_PLR40", l_seq)]:
        for w_new in [0.15, 0.25]:
            blend_p = expit((1.0 - w_new) * v3_seg_r0f0 + w_new * lg)
            print(f"  + {mname:20s} (w={w_new:.2f}): Score={score(y_va, blend_p):.5f} (d={score(y_va, blend_p)-score(y_va, expit(v3_seg_r0f0)):+.5f})", flush=True)


if __name__ == "__main__":
    main()
