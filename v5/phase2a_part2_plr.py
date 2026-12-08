"""Phase 2a (Part 2): Expand PLR_35 (3 -> 10 seeds) across all 15 folds using persistent ProcessPoolExecutor."""

from __future__ import annotations

import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.preprocessing import QuantileTransformer, OneHotEncoder
from sklearn.metrics import log_loss

from utils import SEED, REPEAT_SEEDS, N_SPLITS, set_global_determinism, score, get_cv_splits, probs_to_logits, paired_comparison
from features_v4 import build_features_v4, add_fold_scale_log_ratios

def _train_plr_seed(args):
    import numpy as np
    import torch
    import torch.nn as nn
    from scipy.special import logit
    from sklearn.metrics import log_loss
    from rtdl_num_embeddings import PeriodicEmbeddings

    torch.set_num_threads(2)
    sd, Xq_tr, Xc_tr, y_tr, Xq_va, Xc_va, y_va, Xq_te, Xc_te = args
    torch.manual_seed(sd)
    n_num, n_cat = Xq_tr.shape[1], Xc_tr.shape[1]
    emb = PeriodicEmbeddings(n_num, d_embedding=12, n_frequencies=32, frequency_init_scale=0.05, lite=False)
    head = nn.Sequential(nn.Linear(n_num * 12 + n_cat, 256), nn.SiLU(), nn.Dropout(0.35), nn.Linear(256, 1))
    model = nn.Module()
    model.emb = emb
    model.head = head

    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-2)
    epochs = 18
    n_tr = len(Xq_tr)
    steps_per_epoch = (n_tr + 511) // 512
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=epochs, steps_per_epoch=steps_per_epoch)
    loss_fn = nn.BCEWithLogitsLoss()

    xn_t = torch.from_numpy(Xq_tr)
    xc_t = torch.from_numpy(Xc_tr)
    y_t = torch.from_numpy(y_tr.astype(np.float32))
    vn_t, vc_t = torch.from_numpy(Xq_va), torch.from_numpy(Xc_va)
    tn_t, tc_t = torch.from_numpy(Xq_te), torch.from_numpy(Xc_te)

    best_ll = 999.0
    best_va, best_te = None, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, 512):
            idx = perm[i:i + 512]
            opt.zero_grad()
            z = model.head(torch.cat([model.emb(xn_t[idx]).flatten(1), xc_t[idx]], dim=1)).squeeze(-1)
            loss_fn(z, y_t[idx]).backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model.head(torch.cat([model.emb(vn_t).flatten(1), vc_t], dim=1)).squeeze(-1)).numpy()
            cur = log_loss(y_va, pv)
            if cur < best_ll:
                best_ll = cur
                best_va = pv
                best_te = torch.sigmoid(model.head(torch.cat([model.emb(tn_t).flatten(1), tc_t], dim=1)).squeeze(-1)).numpy()

    return (
        logit(np.clip(best_va, 1e-6, 1.0 - 1e-6)),
        logit(np.clip(best_te, 1e-6, 1.0 - 1e-6)),
    )


if __name__ == "__main__":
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

    plr3_oof = np.zeros((3, len(tr)))
    plr10_oof = np.zeros((3, len(tr)))
    plr3_te = np.zeros((3, len(te)))
    plr10_te = np.zeros((3, len(te)))

    with ProcessPoolExecutor(max_workers=6) as pool:
        for rep, rseed in enumerate(REPEAT_SEEDS):
            for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
                ft0 = time.time()
                y_tr, y_va = y[tr_idx], y[va_idx]
                X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
                ranked = fold_rankings[(rep, fold)]
                cols35 = [c for c in ranked if c not in cat_cols][:35]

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

                tasks = [(rseed + fold * 10 + sd, Xq_tr, Xc_tr, y_tr, Xq_va, Xc_va, y_va, Xq_te, Xc_te) for sd in range(10)]
                res_list = list(pool.map(_train_plr_seed, tasks))
                va_seeds = [r[0] for r in res_list]
                te_seeds = [r[1] for r in res_list]

                plr3_oof[rep, va_idx] = np.mean(va_seeds[:3], axis=0)
                plr10_oof[rep, va_idx] = np.mean(va_seeds, axis=0)
                plr3_te[rep] += np.mean(te_seeds[:3], axis=0) / N_SPLITS
                plr10_te[rep] += np.mean(te_seeds, axis=0) / N_SPLITS

                print(
                    f"R{rep}F{fold} ({time.time()-ft0:4.1f}s) | PLR3={score(y_va, expit(plr3_oof[rep, va_idx])):.5f} | PLR10={score(y_va, expit(plr10_oof[rep, va_idx])):.5f}",
                    flush=True
                )

    np.save(CACHE_DIR / "p2a_PLR_35_3s_oof_logits.npy", plr3_oof)
    np.save(CACHE_DIR / "p2a_PLR_35_10s_oof_logits.npy", plr10_oof)
    np.save(CACHE_DIR / "p2a_PLR_35_3s_test_logits.npy", plr3_te)
    np.save(CACHE_DIR / "p2a_PLR_35_10s_test_logits.npy", plr10_te)

    res = paired_comparison(expit(plr10_oof), expit(plr3_oof), y, splits, "PLR_35_10s", "PLR_35_3s")
    print("\n=== PAIRED 15-FOLD RESULTS: PLR_35 (10s vs 3s) ===", flush=True)
    print(f"  delta={res['delta']:+.6f} ± {res['se']:.6f} (t={res['t_stat']:+.2f}), pos_rep={res['pos_repeats']}/3, bag_LL={res['bag_ll']:.5f}, bag_AUC={res['bag_auc']:.5f}, bag_Score={res['bag_score']:.5f} (bag_delta={res['bag_delta']:+.6f}) | PASS={res['passed']}", flush=True)
