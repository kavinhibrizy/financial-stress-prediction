"""Experiment 1 Diagnostic: Customer-context (7-snapshot set) ICC, residual Spearman screen, and residual depth-1 booster."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import log_loss

from features_v4 import build_features_v4
from utils import N_SPLITS, REPEAT_SEEDS, SEED, get_cv_splits, paired_comparison, score, set_global_determinism

set_global_determinism(SEED)

ROOT = Path(__file__).resolve().parent.parent
V5_CACHE = ROOT / "v5" / "cache"
V6_DIR = ROOT / "v6"

t0 = time.time()
tr = pd.read_csv(ROOT / "Train.csv")
te = pd.read_csv(ROOT / "Test.csv")
y = tr["liquidity_stress_next_30d"].values
n_tr = len(tr)
splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

static_cols = ["arpu", "age", "gender", "region", "smartphone", "segment", "earning_pattern", "x_90_d_activity_rate"]
raw_cols = [c for c in te.columns if c != "ID"]

al = pd.concat([tr[raw_cols], te[raw_cols]], ignore_index=True)
al["cust"] = al.groupby(static_cols, sort=False).ngroup()
assert al["cust"].nunique() == 10000, f"Expected 10000 customers, got {al['cust'].nunique()}"
assert (al.groupby("cust").size() == 7).all(), "Expected exactly 7 rows per customer"

fv4 = build_features_v4(al[raw_cols])

def signed_log1p(a: np.ndarray) -> np.ndarray:
    return np.sign(a) * np.log1p(np.abs(a))

K_df = pd.DataFrame(
    {
        "log_inflow_rec3": np.log1p(np.maximum(fv4["inflow_rec3_mean"].values, 0.0)),
        "log_outflow_rec3": np.log1p(np.maximum(fv4["outflow_rec3_mean"].values, 0.0)),
        "log_bal_rec3": np.log1p(np.maximum(fv4["bal_rec3_mean"].values, 0.0)),
        "log_bal_m1": np.log1p(np.maximum(al["m1_daily_avg_bal"].values, 0.0)),
        "slog_net_rec3": signed_log1p(fv4["net_flow_rec3_mean"].values),
        "log_runway_rec3": np.log1p(np.maximum(fv4["runway_rec3"].values, 0.0)),
        "slog_burn_rec3": signed_log1p(fv4["burn_rate_rec3"].values),
        "log_outshock_rec3": np.log1p(np.maximum(fv4["outflow_shock_rec3_to_bal"].values, 0.0)),
        "log_disc_rec3": np.log1p(np.maximum(fv4["discretionary_spend_rec3_mean"].values, 0.0)),
        "log_withdraw_rec3": np.log1p(np.maximum(fv4["withdraw_val_rec3_mean"].values, 0.0)),
        "log_deposit_rec3": np.log1p(np.maximum(fv4["deposit_val_rec3_mean"].values, 0.0)),
        "log_received_rec3": np.log1p(np.maximum(fv4["received_val_rec3_mean"].values, 0.0)),
        "log_bal_mean6": np.log1p(np.maximum(fv4["bal_mean6"].values, 0.0)),
        "log_inflow_mean6": np.log1p(np.maximum(fv4["tot_inflow_6m"].values / 6.0, 0.0)),
        "log_outflow_mean6": np.log1p(np.maximum(fv4["tot_outflow_6m"].values / 6.0, 0.0)),
    },
    index=al.index,
)
K = list(K_df.columns)
K_df["cust"] = al["cust"].values

# Step 1: ICC across all 70,000 rows (7 rows per customer)
g = K_df.groupby("cust")[K]
g_mean = g.transform("mean")
print("=== STEP 1: INTER-CLASS CORRELATION (ICC) ACROSS 10,000 CUSTOMERS x 7 ROWS ===", flush=True)
iccs = {}
for c in K:
    icc = 1.0 - float((K_df[c] - g_mean[c]).var()) / float(K_df[c].var())
    iccs[c] = icc
    print(f"  {c:22s}: ICC = {icc:.4f}", flush=True)

# Leave-self-out statistics (baseline, deviation, z-score)
n_c = g.transform("count")  # all 7
s_c = g.transform("sum")
ss_c = (K_df[K] ** 2).groupby(K_df["cust"]).transform("sum")
loo_mean = (s_c - K_df[K]) / (n_c - 1)
loo_var = ((ss_c - K_df[K] ** 2) / (n_c - 1) - loo_mean ** 2).clip(lower=1e-9)
dev = K_df[K] - loo_mean
z_sc = dev / np.sqrt(loo_var + 1e-3)

CF = pd.concat(
    [loo_mean.add_prefix("cb_"), dev.add_prefix("cd_"), z_sc.add_prefix("cz_")],
    axis=1,
)
CF_tr = CF.iloc[:n_tr].reset_index(drop=True)
CF_te = CF.iloc[n_tr:].reset_index(drop=True)

# Save candidate customer features for quick reuse if diagnostic passes
CF_tr.to_pickle(V6_DIR / "cache" / "exp1_cf_tr.pkl")
CF_te.to_pickle(V6_DIR / "cache" / "exp1_cf_te.pkl")

# Step 2: Residual screen against v3 bagged OOF residuals
v3_oof_logits = np.load(V5_CACHE / "v3_segstack_oof_logits.npy")  # (3, 40000)
oof_bag_p = expit(v3_oof_logits.mean(axis=0))
resid = y - oof_bag_p
hvc_mask = (tr["segment"].values == "HVC")

print("\n=== STEP 2: RESIDUAL SPEARMAN SCREEN (y - v3_oof vs Customer Features) ===", flush=True)
hits = []
for col in CF_tr.columns:
    rho, pval = spearmanr(resid, CF_tr[col].values)
    rho_hvc, p_hvc = spearmanr(resid[hvc_mask], CF_tr[col].values[hvc_mask])
    hits.append((abs(rho), rho, pval, rho_hvc, p_hvc, col))
hits.sort(reverse=True)
n_clear = sum(1 for a, *_ in hits if a > 0.015)
print(f"  Columns with |rho| > 0.015: {n_clear}/{len(hits)}", flush=True)
for _, rho, pval, rho_hvc, p_hvc, col in hits[:20]:
    print(f"    {col:28s}: rho={rho:+.5f} (p={pval:.2e}) | HVC rho={rho_hvc:+.5f} (p={p_hvc:.2e})", flush=True)

# Step 3: Residual depth-1 LightGBM booster with init_score = v3_oof_logits[rep]
print("\n=== STEP 3: RESIDUAL DEPTH-1 LIGHTGBM BOOSTER (CF-only + init_score=v3) ===", flush=True)
new_oof_logits = np.zeros_like(v3_oof_logits)
best_iters = []
for rep, rseed in enumerate(REPEAT_SEEDS):
    base_l = v3_oof_logits[rep]
    for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
        m = lgb.LGBMClassifier(
            max_depth=1,
            num_leaves=2,
            learning_rate=0.02,
            n_estimators=2000,
            min_child_samples=100,
            reg_lambda=10.0,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            random_state=rseed + fold,
            n_jobs=-1,
            verbose=-1,
        )
        m.fit(
            CF_tr.iloc[tr_idx],
            y[tr_idx],
            init_score=base_l[tr_idx],
            eval_set=[(CF_tr.iloc[va_idx], y[va_idx])],
            eval_init_score=[base_l[va_idx]],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        best_iters.append(m.best_iteration_)
        margin = m.predict(CF_tr.iloc[va_idx], raw_score=True)
        new_oof_logits[rep, va_idx] = base_l[va_idx] + margin

base_bag_ll = log_loss(y, expit(v3_oof_logits.mean(axis=0)))
new_bag_ll = log_loss(y, expit(new_oof_logits.mean(axis=0)))
dll = base_bag_ll - new_bag_ll  # positive = LL improved
comp = paired_comparison(expit(new_oof_logits), expit(v3_oof_logits), y, splits, "v3+CustRes", "v3")
print(f"  Avg best_iteration: {np.mean(best_iters):.1f} (iters: {best_iters})", flush=True)
print(f"  Bagged LL: {base_bag_ll:.6f} -> {new_bag_ll:.6f} (delta LL improvement = {dll:+.6f})", flush=True)
print(
    f"  Paired Score: delta={comp['delta']:+.6f} ± {comp['se']:.6f} (t={comp['t_stat']:+.2f}), pos_rep={comp['pos_repeats']}/3, bag_Score={comp['bag_score']:.5f} (bag_delta={comp['bag_delta']:+.6f})",
    flush=True,
)
print(f"  Elapsed: {time.time()-t0:.1f}s", flush=True)
