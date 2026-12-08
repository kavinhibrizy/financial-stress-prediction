"""V9 Step 2:
A) Unsupervised SwapNoise Denoising Autoencoder (all 70,000 Train+Test rows) -> fine-tuned MLP on Repeat 0
B) Tuned Sklearn HistGradientBoostingClassifier (different binning/Newton implementation) on Repeat 0
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v6"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v8"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from features_v4 import add_fold_scale_log_ratios, build_features_v4
from utils import N_SPLITS, REPEAT_SEEDS, SEED, SEG_MAP, get_cv_splits, score, set_global_determinism

set_global_determinism(SEED)
torch.set_num_threads(10)

ROOT = Path(__file__).resolve().parent.parent
V5_CACHE = ROOT / "v5" / "cache"
V9_CACHE = ROOT / "v9" / "cache"

tr = pd.read_csv(ROOT / "Train.csv")
te = pd.read_csv(ROOT / "Test.csv")
raw_cols = [c for c in te.columns if c != "ID"]
y = tr["liquidity_stress_next_30d"].values
n_tr = len(tr)
splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

with open(V5_CACHE / "v4_fold_rankings.pkl", "rb") as f:
    fold_rankings = pickle.load(f)

X_v4 = build_features_v4(tr[raw_cols])
X_te_v4 = build_features_v4(te[raw_cols])
cat_cols = X_v4.select_dtypes(include=["object", "string"]).columns.tolist()
for c in cat_cols:
    X_v4[c] = X_v4[c].astype("category")
    X_te_v4[c] = pd.Categorical(X_te_v4[c], categories=X_v4[c].cat.categories)

# --- PART A: Pretrain SwapNoise DAE once on ALL 70k Train+Test features (zero labels!) ---
print("=== PART A: PRETRAINING SWAP-NOISE DAE ON ALL 70,000 ROWS ===", flush=True)
t0 = time.time()
cols60 = [c for c in fold_rankings[(0, 0)] if c not in cat_cols][:60]
X_all_unsup, _ = add_fold_scale_log_ratios(pd.concat([X_v4, X_te_v4], ignore_index=True), X_v4.iloc[:10])
X_all_raw = X_all_unsup[cols60]
qt_dae = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=SEED)
X_all_q = qt_dae.fit_transform(X_all_raw).astype(np.float32)

ohe_all = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
O_all = ohe_all.fit_transform(pd.concat([X_v4[cat_cols], X_te_v4[cat_cols]], ignore_index=True)).astype(np.float32)
zcols = [c for c in X_v4.columns if c.endswith("_rec3_zero") or c.endswith("_past3_zero")]
Z_all = pd.concat([X_v4[zcols], X_te_v4[zcols]], ignore_index=True).values.astype(np.float32)
D_all = np.hstack([X_all_q, O_all, Z_all]).astype(np.float32)
d_in = D_all.shape[1]

class SwapDAE(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.e1 = nn.Sequential(nn.Linear(dim, 256), nn.SiLU())
        self.e2 = nn.Sequential(nn.Linear(256, 128), nn.SiLU())
        self.dec = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, dim))

    def encode(self, x):
        h1 = self.e1(x)
        h2 = self.e2(h1)
        return h1, h2

    def forward(self, x):
        _, h2 = self.encode(x)
        return self.dec(h2)

torch.manual_seed(SEED)
dae = SwapDAE(d_in)
opt_d = torch.optim.AdamW(dae.parameters(), lr=1e-3, weight_decay=1e-4)
D_t = torch.from_numpy(D_all)
bs = 512
for ep in range(18):
    dae.train()
    perm = torch.randperm(len(D_t))
    tot_l = 0.0
    n_b = 0
    for i in range(0, len(D_t), bs):
        idx = perm[i : i + bs]
        xb = D_t[idx]
        # SwapNoise p=0.15 per entry from random batch row
        mask = (torch.rand_like(xb) < 0.15)
        r_idx = torch.randint(0, len(D_t), (len(idx), d_in))
        x_corr = torch.where(mask, D_t[r_idx, torch.arange(d_in)], xb)
        opt_d.zero_grad()
        loss = nn.functional.mse_loss(dae(x_corr), xb)
        loss.backward()
        opt_d.step()
        tot_l += float(loss.item()); n_b += 1
    if (ep + 1) in (1, 9, 18):
        print(f"  DAE epoch {ep+1:2d}: recon_mse={tot_l/n_b:.5f} ({time.time()-t0:.1f}s)", flush=True)

dae.eval()
with torch.no_grad():
    h1_all, h2_all = dae.encode(D_t)
    H_all = torch.cat([h1_all, h2_all], dim=1).numpy()  # (70000, 384)
H_tr_all = H_all[:n_tr]
H_te_all = H_all[n_tr:]

# Evaluate DAE-MLP & Sklearn HistGradientBoosting across Repeat 0 (5 folds)
dae_oof = np.zeros(n_tr); dae_te = np.zeros(len(te))
hgbc_oof = np.zeros(n_tr); hgbc_te = np.zeros(len(te))

for fold, (tr_idx, va_idx) in enumerate(splits[0]):
    ft0 = time.time()
    y_tr, y_va = y[tr_idx], y[va_idx]

    # 1. DAE-MLP (3 seeds, leak-free inner-val)
    va_preds, te_preds = [], []
    for sd in [42, 43, 44]:
        torch.manual_seed(sd + fold * 10)
        sss = StratifiedShuffleSplit(1, test_size=0.10, random_state=sd)
        in_tr, in_va = next(sss.split(H_tr_all[tr_idx], y_tr))
        mlp = nn.Sequential(
            nn.LayerNorm(H_tr_all.shape[1]),
            nn.Dropout(0.35),
            nn.Linear(H_tr_all.shape[1], 128),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(128, 1),
        )
        opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=20, steps_per_epoch=(len(in_tr)+511)//512)
        lf = nn.BCEWithLogitsLoss()
        hi_t = torch.from_numpy(H_tr_all[tr_idx][in_tr])
        yi_t = torch.from_numpy(y_tr[in_tr].astype(np.float32))
        hv_t = torch.from_numpy(H_tr_all[tr_idx][in_va])
        bll, bst = 999.0, None
        for ep in range(20):
            mlp.train(); pm = torch.randperm(len(in_tr))
            for i in range(0, len(in_tr), 512):
                ix = pm[i:i+512]; opt.zero_grad(); lf(mlp(hi_t[ix]).squeeze(-1), yi_t[ix]).backward(); opt.step(); sched.step()
            mlp.eval()
            with torch.no_grad():
                ll = log_loss(y_tr[in_va], torch.sigmoid(mlp(hv_t).squeeze(-1)).numpy())
                if ll < bll: bll, bst = ll, {k: v.clone() for k, v in mlp.state_dict().items()}
        mlp.load_state_dict(bst); mlp.eval()
        with torch.no_grad():
            va_preds.append(logit(np.clip(torch.sigmoid(mlp(torch.from_numpy(H_tr_all[va_idx])).squeeze(-1)).numpy(), 1e-6, 1-1e-6)))
            te_preds.append(logit(np.clip(torch.sigmoid(mlp(torch.from_numpy(H_te_all)).squeeze(-1)).numpy(), 1e-6, 1-1e-6)))
    dae_oof[va_idx] = np.mean(va_preds, axis=0)
    dae_te += np.mean(te_preds, axis=0) / N_SPLITS

    # 2. Sklearn HistGradientBoostingClassifier on top 400 V4 cols
    X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
    ranked = fold_rankings[(0, fold)]
    sel400 = ranked[:400] + [c for c in cat_cols if c not in ranked[:400]]
    hgbc = HistGradientBoostingClassifier(
        max_iter=2000, learning_rate=0.03, max_leaf_nodes=3, max_depth=2,
        min_samples_leaf=150, l2_regularization=20.0, max_features=0.4,
        categorical_features="from_dtype", early_stopping=True, n_iter_no_change=100,
        validation_fraction=0.10, random_state=42 + fold
    )
    hgbc.fit(X_tr[sel400], y_tr)
    hgbc_oof[va_idx] = logit(np.clip(hgbc.predict_proba(X_va[sel400])[:, 1], 1e-6, 1-1e-6))
    hgbc_te += logit(np.clip(hgbc.predict_proba(X_te[sel400])[:, 1], 1e-6, 1-1e-6)) / N_SPLITS

    print(
        f"R0F{fold} ({time.time()-ft0:4.1f}s) | SwapDAE={score(y_va, expit(dae_oof[va_idx])):.5f} | HGBC={score(y_va, expit(hgbc_oof[va_idx])):.5f}",
        flush=True,
    )

print(f"\nRepeat 0 SwapDAE_MLP: LL={log_loss(y, expit(dae_oof)):.5f} AUC={roc_auc_score(y, expit(dae_oof)):.5f} Score={score(y, expit(dae_oof)):.5f}")
print(f"Repeat 0 HGBC_d2    : LL={log_loss(y, expit(hgbc_oof)):.5f} AUC={roc_auc_score(y, expit(hgbc_oof)):.5f} Score={score(y, expit(hgbc_oof)):.5f}")
np.save(V9_CACHE / "rep0_SwapDAE_oof.npy", dae_oof); np.save(V9_CACHE / "rep0_SwapDAE_te.npy", dae_te)
np.save(V9_CACHE / "rep0_HGBC_oof.npy", hgbc_oof); np.save(V9_CACHE / "rep0_HGBC_te.npy", hgbc_te)
