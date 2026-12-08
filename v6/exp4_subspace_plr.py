"""Experiment 4: Random-subspace PLR bag (top 12 forced + 23 random from ranks 13-100, 6 nets x 1 seed).

Screens Repeat 0 (5 folds) first; proceeds to Repeats 1-2 only if Repeat 0 mean delta vs PLR_35 >= +0.0002.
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


def _train_plr_seed(args):
    import numpy as np
    import torch
    import torch.nn as nn
    from scipy.special import logit
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedShuffleSplit
    from rtdl_num_embeddings import PeriodicEmbeddings

    torch.set_num_threads(2)
    sd, Xq_tr, Xc_tr, y_tr, Xq_va, Xc_va, Xq_te, Xc_te = args
    torch.manual_seed(sd)

    # Inner-val split inside X_tr so va_idx never selects epoch
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=sd)
    in_tr, in_va = next(sss.split(Xq_tr, y_tr))

    n_num, n_cat = Xq_tr.shape[1], Xc_tr.shape[1]
    emb = PeriodicEmbeddings(n_num, d_embedding=12, n_frequencies=32, frequency_init_scale=0.05, lite=False)
    head = nn.Sequential(nn.Linear(n_num * 12 + n_cat, 256), nn.SiLU(), nn.Dropout(0.35), nn.Linear(256, 1))
    model = nn.Module()
    model.emb = emb
    model.head = head

    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-2)
    epochs = 18
    n_in = len(in_tr)
    steps_per_epoch = (n_in + 511) // 512
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=epochs, steps_per_epoch=steps_per_epoch)
    loss_fn = nn.BCEWithLogitsLoss()

    xn_in = torch.from_numpy(Xq_tr[in_tr])
    xc_in = torch.from_numpy(Xc_tr[in_tr])
    y_in = torch.from_numpy(y_tr[in_tr].astype(np.float32))
    xn_iv = torch.from_numpy(Xq_tr[in_va])
    xc_iv = torch.from_numpy(Xc_tr[in_va])
    y_iv = y_tr[in_va]
    vn_t, vc_t = torch.from_numpy(Xq_va), torch.from_numpy(Xc_va)
    tn_t, tc_t = torch.from_numpy(Xq_te), torch.from_numpy(Xc_te)

    best_ll = 999.0
    best_state = None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_in)
        for i in range(0, n_in, 512):
            idx = perm[i : i + 512]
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
                best_ll = cur
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_va = torch.sigmoid(model.head(torch.cat([model.emb(vn_t).flatten(1), vc_t], dim=1)).squeeze(-1)).numpy()
        p_te = torch.sigmoid(model.head(torch.cat([model.emb(tn_t).flatten(1), tc_t], dim=1)).squeeze(-1)).numpy()

    return (
        logit(np.clip(p_va, 1e-6, 1.0 - 1e-6)),
        logit(np.clip(p_te, 1e-6, 1.0 - 1e-6)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-all", action="store_true", help="Run all 3 repeats even if Repeat 0 < +0.0002.")
    args = parser.parse_args()

    set_global_determinism(SEED)
    ROOT = Path(__file__).resolve().parent.parent
    V5_CACHE = ROOT / "v5" / "cache"
    V6_CACHE = ROOT / "v6" / "cache"

    tr = pd.read_csv(ROOT / "Train.csv")
    te = pd.read_csv(ROOT / "Test.csv")
    TARGET = "liquidity_stress_next_30d"
    raw_cols = [c for c in te.columns if c != "ID"]
    y = tr[TARGET].values
    splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

    with open(V5_CACHE / "v4_fold_rankings.pkl", "rb") as f:
        fold_rankings = pickle.load(f)

    X_v4 = build_features_v4(tr[raw_cols])
    X_te_v4 = build_features_v4(te[raw_cols])
    cat_cols = X_v4.select_dtypes(include=["object", "string"]).columns.tolist()
    for c in cat_cols:
        X_v4[c] = X_v4[c].astype("category")
        X_te_v4[c] = pd.Categorical(X_te_v4[c], categories=X_v4[c].cat.categories)

    plr35_oof = np.load(V5_CACHE / "v3_PLR_35_oof_logits.npy")
    sub_oof = np.zeros((3, len(tr)))
    sub_te = np.zeros((3, len(te)))

    with ProcessPoolExecutor(max_workers=6) as pool:
        for rep, rseed in enumerate(REPEAT_SEEDS):
            rep_deltas = []
            for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
                ft0 = time.time()
                y_tr, y_va = y[tr_idx], y[va_idx]
                X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
                ranked_num = [c for c in fold_rankings[(rep, fold)] if c not in cat_cols]
                top100 = ranked_num[:100]
                forced12 = top100[:12]
                pool88 = top100[12:100]

                ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
                ohe_tr = ohe.fit_transform(X_tr[cat_cols]).astype(np.float32)
                ohe_va = ohe.transform(X_va[cat_cols]).astype(np.float32)
                ohe_te = ohe.transform(X_te[cat_cols]).astype(np.float32)

                qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=rseed + fold)
                qt.fit(pd.concat([X_tr[top100], X_te[top100]], ignore_index=True))
                Xq100_tr = pd.DataFrame(qt.transform(X_tr[top100]).astype(np.float32), columns=top100)
                Xq100_va = pd.DataFrame(qt.transform(X_va[top100]).astype(np.float32), columns=top100)
                Xq100_te = pd.DataFrame(qt.transform(X_te[top100]).astype(np.float32), columns=top100)

                zcols = [c for c in X_tr.columns if c.endswith("_rec3_zero") or c.endswith("_past3_zero")]
                Xc_tr = np.hstack([ohe_tr, X_tr[zcols].values.astype(np.float32)])
                Xc_va = np.hstack([ohe_va, X_va[zcols].values.astype(np.float32)])
                Xc_te = np.hstack([ohe_te, X_te[zcols].values.astype(np.float32)])

                rng = np.random.default_rng(rseed * 1000 + fold)
                tasks = []
                for net_i in range(6):
                    chosen23 = rng.choice(pool88, size=23, replace=False).tolist()
                    cols_net = forced12 + chosen23
                    tasks.append((
                        rseed + fold * 100 + net_i,
                        Xq100_tr[cols_net].values,
                        Xc_tr,
                        y_tr,
                        Xq100_va[cols_net].values,
                        Xc_va,
                        Xq100_te[cols_net].values,
                        Xc_te,
                    ))

                res_list = list(pool.map(_train_plr_seed, tasks))
                fold_va_l = np.mean([r[0] for r in res_list], axis=0)
                fold_te_l = np.mean([r[1] for r in res_list], axis=0)

                sub_oof[rep, va_idx] = fold_va_l
                sub_te[rep] += fold_te_l / N_SPLITS

                sc_new = score(y_va, expit(fold_va_l))
                sc_ref = score(y_va, expit(plr35_oof[rep, va_idx]))
                rep_deltas.append(sc_new - sc_ref)
                print(
                    f"R{rep}F{fold} ({time.time()-ft0:4.1f}s) | SubPLR6={sc_new:.5f} vs PLR35={sc_ref:.5f} (d={sc_new-sc_ref:+.5f})",
                    flush=True,
                )

            rep_sc_new = score(y, expit(sub_oof[rep]))
            rep_sc_ref = score(y, expit(plr35_oof[rep]))
            rep_mean_d = float(np.mean(rep_deltas))
            print(
                f"=== Repeat {rep} Summary: SubPLR6={rep_sc_new:.5f} vs PLR35={rep_sc_ref:.5f} | fold_mean_d={rep_mean_d:+.6f} ===",
                flush=True,
            )
            if rep == 0:
                np.save(V6_CACHE / "exp4_SubspacePLR_rep0_oof.npy", sub_oof[0])
                np.save(V6_CACHE / "exp4_SubspacePLR_rep0_test.npy", sub_te[0])
                # Also test Repeat 0 stack impact on v3_4
                from stacker import eval_constrained_seg_stacker
                v3_names = ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]
                Z_rep0_o = np.stack([np.load(V5_CACHE / f"v3_{m}_oof_logits.npy")[0:1] for m in v3_names], -1)
                Z_rep0_t = np.stack([np.load(V5_CACHE / f"v3_{m}_test_logits.npy")[0:1] for m in v3_names], -1)
                seg_tr = tr["segment"].map(SEG_MAP).values
                seg_te = te["segment"].map(SEG_MAP).values
                so_base, _, _ = eval_constrained_seg_stacker(Z_rep0_o, Z_rep0_t, y, seg_tr, seg_te, [splits[0]], lam=0.005)
                so_plus, _, info_p = eval_constrained_seg_stacker(
                    np.concatenate([Z_rep0_o, sub_oof[0:1, ..., None]], -1),
                    np.concatenate([Z_rep0_t, sub_te[0:1, ..., None]], -1),
                    y, seg_tr, seg_te, [splits[0]], lam=0.005,
                )
                print(
                    f"  Repeat 0 Stack Check: v3={score(y, expit(so_base[0])):.5f} -> v3+SubPLR6={score(y, expit(so_plus[0])):.5f} (w={np.round(info_p['mean_w'], 4)})",
                    flush=True,
                )
                if not args.force_all and rep_mean_d < 0.0002 and (score(y, expit(so_plus[0])) - score(y, expit(so_base[0]))) < 0.0002:
                    print("Stopping early after Repeat 0 per < +0.0002 screen rule.", flush=True)
                    return

    np.save(V6_CACHE / "exp4_SubspacePLR_oof_logits.npy", sub_oof)
    np.save(V6_CACHE / "exp4_SubspacePLR_test_logits.npy", sub_te)
    comp = paired_comparison(expit(sub_oof), expit(plr35_oof), y, splits, "SubspacePLR_6x1", "PLR_35")
    print(f"\n=== EXP 4 15-FOLD PAIRED vs PLR_35: delta={comp['delta']:+.6f} ± {comp['se']:.6f} (t={comp['t_stat']:+.2f}), pos_rep={comp['pos_repeats']}/3 | PASS={comp['passed']} ===", flush=True)


if __name__ == "__main__":
    main()
