"""Phase 2c: Temporal-filter PLR network on (B, C, 6) channel trajectories.

Supports `--benchmark` to time Repeat 0 Fold 0 (5 seeds, up to 40 epochs)
before launching the full 15-fold run.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import expit, logit
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils import (
    N_SPLITS,
    REPEAT_SEEDS,
    SEED,
    get_cv_splits,
    paired_comparison,
    score,
    set_global_determinism,
)

MONTHS_OLD_TO_NEW = ["m6", "m5", "m4", "m3", "m2", "m1"]
CHANNELS = [
    "paybill",
    "merchantpay",
    "transfer_from_bank",
    "mm_send",
    "received",
    "deposit",
    "withdraw",
]
COUNTER_COL = {
    "paybill": "companies",
    "merchantpay": "merchants",
    "transfer_from_bank": "banks",
    "mm_send": "recipients",
    "received": "senders",
    "deposit": "agents",
    "withdraw": "agents",
}
INFLOW_CH = ["transfer_from_bank", "received", "deposit"]
OUTFLOW_CH = ["paybill", "merchantpay", "mm_send", "withdraw"]


def signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def build_temporal_candidates(df_raw: pd.DataFrame) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Construct (N, M, 6) raw monthly series tensor (m6..m1) and static numeric cols."""
    n = len(df_raw)
    series_list = []
    names = []

    def stack6(cols: list[str]) -> np.ndarray:
        return np.stack([df_raw[c].to_numpy(dtype=np.float32) for c in cols], axis=-1)

    raw_val = {}
    raw_vol = {}
    for ch in CHANNELS:
        for stat in ["volume", "total_value", "highest_amount", COUNTER_COL[ch]]:
            arr = stack6([f"{m}_{ch}_{stat}" for m in MONTHS_OLD_TO_NEW])
            series_list.append(arr)
            names.append(f"{ch}_{stat}")
            if stat == "total_value":
                raw_val[ch] = arr
            elif stat == "volume":
                raw_vol[ch] = arr

    bal = stack6([f"{m}_daily_avg_bal" for m in MONTHS_OLD_TO_NEW])
    series_list.append(bal)
    names.append("daily_avg_bal")

    inflow_val = sum(raw_val[c] for c in INFLOW_CH)
    inflow_vol = sum(raw_vol[c] for c in INFLOW_CH)
    outflow_val = sum(raw_val[c] for c in OUTFLOW_CH)
    outflow_vol = sum(raw_vol[c] for c in OUTFLOW_CH)
    essential_val = raw_val["paybill"] + raw_val["merchantpay"]
    essential_vol = raw_vol["paybill"] + raw_vol["merchantpay"]
    active_ch = sum((raw_vol[c] > 0).astype(np.float32) for c in CHANNELS)
    arpu = np.maximum(df_raw["arpu"].to_numpy(dtype=np.float32)[:, None], 1.0)

    derived = [
        ("inflow_val", inflow_val),
        ("inflow_vol", inflow_vol),
        ("outflow_val", outflow_val),
        ("outflow_vol", outflow_vol),
        ("net_flow_val", inflow_val - outflow_val),
        ("net_flow_vol", inflow_vol - outflow_vol),
        ("total_val", inflow_val + outflow_val),
        ("total_vol", inflow_vol + outflow_vol),
        ("essential_val", essential_val),
        ("essential_vol", essential_vol),
        ("active_channels", active_ch),
        ("p2p_net_val", raw_val["received"] - raw_val["mm_send"]),
        ("cash_net_val", raw_val["deposit"] - raw_val["withdraw"]),
        ("bal_to_outflow", bal / (outflow_val + 1.0)),
        ("bal_to_inflow", bal / (inflow_val + 1.0)),
        ("outflow_to_inflow", outflow_val / (inflow_val + 1.0)),
        ("withdraw_share_outflow", raw_val["withdraw"] / (outflow_val + 1.0)),
        ("paybill_share_outflow", raw_val["paybill"] / (outflow_val + 1.0)),
        ("received_share_inflow", raw_val["received"] / (inflow_val + 1.0)),
        ("deposit_share_inflow", raw_val["deposit"] / (inflow_val + 1.0)),
        ("bal_to_arpu", bal / arpu),
        ("outflow_to_arpu", outflow_val / arpu),
        ("inflow_to_arpu", inflow_val / arpu),
    ]
    for nm, arr in derived:
        series_list.append(arr.astype(np.float32))
        names.append(nm)

    for ch in CHANNELS:
        hi = stack6([f"{m}_{ch}_highest_amount" for m in MONTHS_OLD_TO_NEW])
        vol = raw_vol[ch]
        val = raw_val[ch]
        avg_tkt = np.where(vol > 0, val / np.maximum(vol, 1.0), 0.0).astype(np.float32)
        hi_share = np.where(val > 0, hi / np.maximum(val, 1.0), 0.0).astype(np.float32)
        series_list.append(avg_tkt)
        names.append(f"{ch}_avg_ticket")
        series_list.append(hi_share)
        names.append(f"{ch}_hi_share")

    tensor = np.stack(series_list, axis=1).astype(np.float32)  # (N, M, 6)
    static_num = np.column_stack(
        [
            signed_log1p(df_raw["arpu"].to_numpy(dtype=np.float32)),
            df_raw["age"].to_numpy(dtype=np.float32),
            df_raw["x_90_d_activity_rate"].to_numpy(dtype=np.float32),
        ]
    ).astype(np.float32)
    return tensor, names, static_num


def select_and_normalize_channels(
    raw_tr: np.ndarray,
    raw_va: np.ndarray,
    raw_te: np.ndarray,
    y_tr: np.ndarray,
    cand_names: list[str],
    top_c: int,
    seed_val: int,
):
    """Screen candidate monthly series inside tr_idx and standardize pooled over 6 months."""
    m = raw_tr.shape[1]
    log_tr = signed_log1p(raw_tr)
    # 4 cheap temporal summaries per candidate channel for in-fold gain screening
    summ = np.concatenate(
        [
            log_tr[:, :, 3:6].mean(axis=2),  # rec3
            log_tr[:, :, 0:3].mean(axis=2),  # past3
            log_tr[:, :, 5],  # m1
            log_tr[:, :, 5] - log_tr[:, :, 0],  # m1 - m6
        ],
        axis=1,
    )
    sc = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=3,
        max_depth=2,
        colsample_bytree=0.5,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=50,
        reg_lambda=5.0,
        random_state=seed_val,
        n_jobs=-1,
        verbose=-1,
    )
    sc.fit(summ, y_tr)
    imp = sc.booster_.feature_importance(importance_type="gain").reshape(4, m).sum(axis=0)
    top_idx = np.argsort(imp)[::-1][:top_c]
    sel_names = [cand_names[i] for i in top_idx]

    def norm_slice(arr_sub: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        z = (signed_log1p(arr_sub[:, top_idx, :]) - mean) / std
        return np.clip(z, -10.0, 10.0).astype(np.float32)

    sub_tr_log = signed_log1p(raw_tr[:, top_idx, :])
    mean = sub_tr_log.mean(axis=(0, 2), keepdims=True)
    std = np.maximum(sub_tr_log.std(axis=(0, 2), keepdims=True), 1e-4)

    T_tr = norm_slice(raw_tr, mean, std)
    T_va = norm_slice(raw_va, mean, std)
    T_te = norm_slice(raw_te, mean, std)

    # Zero flags (rec3 all-zero and past3 all-zero) on selected channels, keeping non-constant flags
    r_tr = raw_tr[:, top_idx, :]
    r_va = raw_va[:, top_idx, :]
    r_te = raw_te[:, top_idx, :]
    zf_tr = np.hstack(
        [
            (np.abs(r_tr[:, :, 3:6]).sum(axis=2) == 0).astype(np.float32),
            (np.abs(r_tr[:, :, 0:3]).sum(axis=2) == 0).astype(np.float32),
        ]
    )
    zf_va = np.hstack(
        [
            (np.abs(r_va[:, :, 3:6]).sum(axis=2) == 0).astype(np.float32),
            (np.abs(r_va[:, :, 0:3]).sum(axis=2) == 0).astype(np.float32),
        ]
    )
    zf_te = np.hstack(
        [
            (np.abs(r_te[:, :, 3:6]).sum(axis=2) == 0).astype(np.float32),
            (np.abs(r_te[:, :, 0:3]).sum(axis=2) == 0).astype(np.float32),
        ]
    )
    keep = (zf_tr.std(axis=0) > 1e-3)
    return T_tr, T_va, T_te, zf_tr[:, keep], zf_va[:, keep], zf_te[:, keep], sel_names


def _train_temporal_plr_seed(args):
    import numpy as np
    import torch
    import torch.nn as nn
    from scipy.special import logit
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedShuffleSplit
    from rtdl_num_embeddings import PeriodicEmbeddings

    torch.set_num_threads(2)
    sd, T_tr, Xc_tr, y_tr, T_va, Xc_va, T_te, Xc_te, max_epochs = args
    torch.manual_seed(sd)
    rng = np.random.default_rng(sd)

    # Inner-validation split strictly inside X_tr so outer va_idx never leaks early stopping
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=sd)
    in_tr, in_va = next(sss.split(T_tr, y_tr))

    n_ch = T_tr.shape[1]
    n_filt = 3
    n_xc = Xc_tr.shape[1]
    d_emb = 6

    class TemporalPLRNet(nn.Module):
        def __init__(self, c: int, f: int, xc_dim: int) -> None:
            super().__init__()
            self.conv = nn.Conv1d(c, c * f, kernel_size=6, groups=c, bias=True)
            with torch.no_grad():
                w_init = torch.zeros(c * f, 1, 6)
                for ch_i in range(c):
                    # m6..m1 order: past3=[0,1,2], rec3=[3,4,5], m1=[5]
                    w_init[ch_i * f + 0, 0, 3:6] = 1.0 / 3.0
                    w_init[ch_i * f + 1, 0, 0:3] = 1.0 / 3.0
                    w_init[ch_i * f + 2, 0, 5] = 1.0
                noise = torch.from_numpy(rng.normal(0.0, 0.05, size=w_init.shape).astype(np.float32))
                self.conv.weight.copy_(w_init + noise)
                self.conv.bias.zero_()

            self.emb = PeriodicEmbeddings(
                n_features=c * f,
                d_embedding=d_emb,
                n_frequencies=16,
                frequency_init_scale=0.1,
                activation=True,
                lite=False,
            )
            in_dim = c * f * d_emb + xc_dim
            self.head = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Dropout(0.35),
                nn.Linear(in_dim, 256),
                nn.SiLU(),
                nn.Dropout(0.35),
                nn.Linear(256, 1),
            )

        def forward(self, t_seq: torch.Tensor, xc: torch.Tensor) -> torch.Tensor:
            filt = self.conv(t_seq).squeeze(-1)  # (B, C*F)
            emb_flat = self.emb(filt).flatten(1)  # (B, C*F*d)
            return self.head(torch.cat([emb_flat, xc], dim=1)).squeeze(-1)

    model = TemporalPLRNet(n_ch, n_filt, n_xc)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    n_in = len(in_tr)
    steps_per_epoch = (n_in + 511) // 512
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2e-3, epochs=max_epochs, steps_per_epoch=steps_per_epoch
    )
    loss_fn = nn.BCEWithLogitsLoss()

    t_in = torch.from_numpy(T_tr[in_tr])
    xc_in = torch.from_numpy(Xc_tr[in_tr])
    y_in = torch.from_numpy(y_tr[in_tr].astype(np.float32))

    t_ival = torch.from_numpy(T_tr[in_va])
    xc_ival = torch.from_numpy(Xc_tr[in_va])
    y_ival = y_tr[in_va]

    t_va_t = torch.from_numpy(T_va)
    xc_va_t = torch.from_numpy(Xc_va)
    t_te_t = torch.from_numpy(T_te)
    xc_te_t = torch.from_numpy(Xc_te)

    best_ll = 999.0
    best_ep = 0
    best_state = None
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(n_in)
        for i in range(0, n_in, 512):
            idx = perm[i : i + 512]
            opt.zero_grad()
            logits = model(t_in[idx], xc_in[idx])
            loss_fn(logits, y_in[idx]).backward()
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            p_ival = torch.sigmoid(model(t_ival, xc_ival)).numpy()
            cur_ll = log_loss(y_ival, p_ival)
            if cur_ll < best_ll:
                best_ll = cur_ll
                best_ep = ep + 1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_va = torch.sigmoid(model(t_va_t, xc_va_t)).numpy()
        p_te = torch.sigmoid(model(t_te_t, xc_te_t)).numpy()

    return (
        logit(np.clip(p_va, 1e-6, 1.0 - 1e-6)),
        logit(np.clip(p_te, 1e-6, 1.0 - 1e-6)),
        best_ll,
        best_ep,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true", help="Run only R0F0 to check wall-clock timing.")
    parser.add_argument("--top-c", type=int, default=50, help="Number of temporal channels C in [45, 60].")
    parser.add_argument("--seeds", type=int, default=5, help="Seeds per fold.")
    parser.add_argument("--epochs", type=int, default=40, help="Max epochs per seed.")
    args = parser.parse_args()

    set_global_determinism(SEED)
    ROOT = Path(__file__).resolve().parent.parent
    V5_DIR = Path(__file__).resolve().parent
    CACHE_DIR = V5_DIR / "cache"

    tr = pd.read_csv(ROOT / "Train.csv")
    te = pd.read_csv(ROOT / "Test.csv")
    TARGET = "liquidity_stress_next_30d"
    y = tr[TARGET].values
    splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

    t0 = time.time()
    raw_tr_all, cand_names, snum_tr = build_temporal_candidates(tr)
    raw_te_all, _, snum_te = build_temporal_candidates(te)
    cat_cols = ["segment", "gender", "region", "smartphone", "earning_pattern"]
    print(f"Built {len(cand_names)} temporal candidate series in {time.time()-t0:.1f}s (C={args.top_c}, seeds={args.seeds}, epochs={args.epochs})", flush=True)

    tplr_oof = np.zeros((len(REPEAT_SEEDS), len(tr)))
    tplr_te = np.zeros((len(REPEAT_SEEDS), len(te)))

    workers = min(5, args.seeds)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rep, rseed in enumerate(REPEAT_SEEDS):
            for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
                ft0 = time.time()
                y_tr, y_va = y[tr_idx], y[va_idx]

                T_tr, T_va, T_te, zf_tr, zf_va, zf_te, sel_names = select_and_normalize_channels(
                    raw_tr_all[tr_idx],
                    raw_tr_all[va_idx],
                    raw_te_all,
                    y_tr,
                    cand_names,
                    top_c=args.top_c,
                    seed_val=rseed + fold,
                )

                ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
                ohe_tr = ohe.fit_transform(tr.iloc[tr_idx][cat_cols]).astype(np.float32)
                ohe_va = ohe.transform(tr.iloc[va_idx][cat_cols]).astype(np.float32)
                ohe_te = ohe.transform(te[cat_cols]).astype(np.float32)

                scaler = StandardScaler()
                sc_tr = scaler.fit_transform(snum_tr[tr_idx]).astype(np.float32)
                sc_va = scaler.transform(snum_tr[va_idx]).astype(np.float32)
                sc_te = scaler.transform(snum_te).astype(np.float32)

                Xc_tr = np.hstack([zf_tr, ohe_tr, sc_tr]).astype(np.float32)
                Xc_va = np.hstack([zf_va, ohe_va, sc_va]).astype(np.float32)
                Xc_te = np.hstack([zf_te, ohe_te, sc_te]).astype(np.float32)

                tasks = [
                    (rseed + fold * 100 + sd, T_tr, Xc_tr, y_tr, T_va, Xc_va, T_te, Xc_te, args.epochs)
                    for sd in range(args.seeds)
                ]
                res_list = list(pool.map(_train_temporal_plr_seed, tasks))
                va_seeds = [r[0] for r in res_list]
                te_seeds = [r[1] for r in res_list]
                in_lls = [r[2] for r in res_list]
                best_eps = [r[3] for r in res_list]

                fold_oof_l = np.mean(va_seeds, axis=0)
                tplr_oof[rep, va_idx] = fold_oof_l
                tplr_te[rep] += np.mean(te_seeds, axis=0) / N_SPLITS

                p_va = expit(fold_oof_l)
                print(
                    f"R{rep}F{fold} ({time.time()-ft0:4.1f}s) | TemporalPLR LL={log_loss(y_va, p_va):.5f} Score={score(y_va, p_va):.5f} | innerLL={np.mean(in_lls):.5f} eps={best_eps}",
                    flush=True,
                )
                if args.benchmark:
                    return

    np.save(CACHE_DIR / "p2c_TemporalPLR_oof_logits.npy", tplr_oof)
    np.save(CACHE_DIR / "p2c_TemporalPLR_test_logits.npy", tplr_te)

    # Standalone metrics
    bag_p = expit(tplr_oof.mean(axis=0))
    from sklearn.metrics import roc_auc_score
    standalone_ll = log_loss(y, bag_p)
    standalone_auc = roc_auc_score(y, bag_p)
    standalone_sc = score(y, bag_p)
    print(f"\n=== STANDALONE TemporalPLR (bagged 3 repeats) ===", flush=True)
    print(f"  LL={standalone_ll:.5f} | AUC={standalone_auc:.5f} | Score={standalone_sc:.5f} | LL<=0.2325={standalone_ll <= 0.2325}", flush=True)

    # Paired comparison against PLR_35 and stack addition check
    plr35_oof = np.load(CACHE_DIR / "v3_PLR_35_oof_logits.npy")
    res_vs_plr = paired_comparison(expit(tplr_oof), expit(plr35_oof), y, splits, "TemporalPLR", "PLR_35")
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
    Z_plus_oof = np.concatenate([Z_base_oof, tplr_oof[..., None]], axis=-1)
    Z_plus_te = np.concatenate([Z_base_te, tplr_te[..., None]], axis=-1)
    eq_base_oof, _, _ = eval_equal_weight_logit(Z_base_oof, Z_base_te, y, splits)
    eq_plus_oof, _, _ = eval_equal_weight_logit(Z_plus_oof, Z_plus_te, y, splits)
    seg_base_oof = np.load(CACHE_DIR / "v3_segstack_oof_logits.npy")
    seg_plus_oof, _, info_seg = eval_constrained_seg_stacker(Z_plus_oof, Z_plus_te, y, seg_tr, seg_te, splits, lam=0.005)
    res_eq = paired_comparison(expit(eq_plus_oof), expit(eq_base_oof), y, splits, "Eq+TemporalPLR", "EqBase")
    res_seg = paired_comparison(expit(seg_plus_oof), expit(seg_base_oof), y, splits, "Seg+TemporalPLR", "SegBase")
    print(f"  Stack EqualWeight -> delta={res_eq['delta']:+.6f} ± {res_eq['se']:.6f} (t={res_eq['t_stat']:+.2f}), pos_rep={res_eq['pos_repeats']}/3, bag_Score={res_eq['bag_score']:.5f} (bag_delta={res_eq['bag_delta']:+.6f}) | PASS={res_eq['passed']}", flush=True)
    print(f"  Stack SegStack    -> delta={res_seg['delta']:+.6f} ± {res_seg['se']:.6f} (t={res_seg['t_stat']:+.2f}), pos_rep={res_seg['pos_repeats']}/3, bag_Score={res_seg['bag_score']:.5f} (bag_delta={res_seg['bag_delta']:+.6f}) | PASS={res_seg['passed']}", flush=True)
    print(f"  TemporalPLR SegStack weights: {np.round(info_seg['mean_w'], 4)}", flush=True)


if __name__ == "__main__":
    main()
