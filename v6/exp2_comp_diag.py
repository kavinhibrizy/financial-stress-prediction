"""Experiment 2 Diagnostic: Latent-intensity 4-stat composites vs single-stat rel_change univariate AUC."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from features_v4 import CHANNELS, INFLOW_CH, OUTFLOW_CH, rel_change
from utils import SEED, set_global_determinism

set_global_determinism(SEED)

ROOT = Path(__file__).resolve().parent.parent
V6_DIR = ROOT / "v6"

t0 = time.time()
tr = pd.read_csv(ROOT / "Train.csv")
te = pd.read_csv(ROOT / "Test.csv")
y = tr["liquidity_stress_next_30d"].values
n_tr = len(tr)
raw_cols = [c for c in te.columns if c != "ID"]

al = pd.concat([tr[raw_cols], te[raw_cols]], ignore_index=True)

comp_cols = {}
print("=== EXPERIMENT 2 DIAGNOSTIC: COMPOSITE DIFF vs BEST SINGLE-STAT REL_CHANGE AUC ===", flush=True)
diff_wins = 0
rec3_wins = 0

ch_comps_m = {ch: {} for ch, _ in CHANNELS}

for ch, cp_name in CHANNELS:
    stats4 = ["volume", "total_value", "highest_amount", cp_name]
    ref_mu, ref_sd = {}, {}
    for st in stats4:
        pooled = np.log1p(np.concatenate([al[f"m{k}_{ch}_{st}"].values for k in range(1, 7)]))
        ref_mu[st] = float(pooled.mean())
        ref_sd[st] = max(float(pooled.std()), 1e-6)

    for k in range(1, 7):
        ck = sum((np.log1p(al[f"m{k}_{ch}_{st}"].values) - ref_mu[st]) / ref_sd[st] for st in stats4) / 4.0
        comp_cols[f"c_{ch}_{k}"] = ck
        ch_comps_m[ch][k] = ck

    c_rec3 = (ch_comps_m[ch][1] + ch_comps_m[ch][2] + ch_comps_m[ch][3]) / 3.0
    c_past3 = (ch_comps_m[ch][4] + ch_comps_m[ch][5] + ch_comps_m[ch][6]) / 3.0
    c_diff = c_rec3 - c_past3
    comp_cols[f"c_{ch}_rec3"] = c_rec3
    comp_cols[f"c_{ch}_past3"] = c_past3
    comp_cols[f"c_{ch}_diff"] = c_diff

    # Incoherence residual log1p(val) - log1p(vol) - log1p(hi)
    inc_k = {}
    for k in range(1, 7):
        inc_k[k] = (
            np.log1p(al[f"m{k}_{ch}_total_value"].values)
            - np.log1p(al[f"m{k}_{ch}_volume"].values)
            - np.log1p(al[f"m{k}_{ch}_highest_amount"].values)
        )
    comp_cols[f"c_{ch}_inc_m1"] = inc_k[1]
    comp_cols[f"c_{ch}_inc_rec3"] = (inc_k[1] + inc_k[2] + inc_k[3]) / 3.0
    comp_cols[f"c_{ch}_inc_past3"] = (inc_k[4] + inc_k[5] + inc_k[6]) / 3.0
    comp_cols[f"c_{ch}_inc_diff"] = comp_cols[f"c_{ch}_inc_rec3"] - comp_cols[f"c_{ch}_inc_past3"]

    # Univariate AUC on train rows vs best single-stat rel_change & rec3_mean
    def _dir_auc(x):
        a = roc_auc_score(y, x[:n_tr])
        return max(a, 1.0 - a)

    comp_diff_auc = _dir_auc(c_diff)
    comp_rec3_auc = _dir_auc(c_rec3)
    best_single_rc = 0.0
    best_single_rc_name = ""
    best_single_rec3 = 0.0
    best_single_rec3_name = ""
    for st in stats4:
        r3 = np.mean([al[f"m{k}_{ch}_{st}"].values for k in (1, 2, 3)], axis=0)
        p3 = np.mean([al[f"m{k}_{ch}_{st}"].values for k in (4, 5, 6)], axis=0)
        eps = 10.0 if st in ("total_value", "highest_amount") else 0.5
        rc = rel_change(r3, p3, eps=eps)
        a_rc = _dir_auc(rc)
        a_r3 = _dir_auc(r3)
        if a_rc > best_single_rc:
            best_single_rc, best_single_rc_name = a_rc, st
        if a_r3 > best_single_rec3:
            best_single_rec3, best_single_rec3_name = a_r3, st

    w_diff = comp_diff_auc > best_single_rc
    w_rec3 = comp_rec3_auc > best_single_rec3
    diff_wins += int(w_diff)
    rec3_wins += int(w_rec3)
    print(
        f"  {ch:20s} | c_diff AUC={comp_diff_auc:.5f} vs best_rc({best_single_rc_name:14s})={best_single_rc:.5f} ({comp_diff_auc-best_single_rc:+.5f}, win={w_diff}) | c_rec3={comp_rec3_auc:.5f} vs best_r3={best_single_rec3:.5f} ({comp_rec3_auc-best_single_rec3:+.5f})",
        flush=True,
    )

# Also build inflow and outflow composite averages
for grp_name, grp_chs in [("inflow", INFLOW_CH), ("outflow", OUTFLOW_CH)]:
    for suf in ["rec3", "past3", "diff"]:
        comp_cols[f"c_{grp_name}_{suf}"] = sum(comp_cols[f"c_{ch}_{suf}"] for ch in grp_chs) / len(grp_chs)

comp_df = pd.DataFrame(comp_cols)
comp_df.iloc[:n_tr].to_pickle(V6_DIR / "cache" / "exp2_comp_tr.pkl")
comp_df.iloc[n_tr:].reset_index(drop=True).to_pickle(V6_DIR / "cache" / "exp2_comp_te.pkl")

print(f"\nSummary: composite c_diff beat best single-stat rel_change in {diff_wins}/7 channels; c_rec3 won in {rec3_wins}/7 channels ({time.time()-t0:.1f}s).", flush=True)
