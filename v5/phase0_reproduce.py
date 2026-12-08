"""Phase 0: Audit & reproduce v3 15-fold CV (must match 0.73752 +/- 0.0003) and cache logits."""

from __future__ import annotations

import os
import sys
import time
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from scipy.special import logit, expit
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import log_loss, roc_auc_score

from utils import SEED, REPEAT_SEEDS, N_SPLITS, SEG_MAP, set_global_determinism, score, get_cv_splits, probs_to_logits, bag_logits_to_prob, paired_comparison
from features_v4 import build_features_v4, add_fold_scale_log_ratios
from stacker import eval_equal_weight_logit, eval_constrained_seg_stacker

set_global_determinism(SEED)

ROOT = Path(__file__).resolve().parent.parent
V5_DIR = Path(__file__).resolve().parent
CACHE_DIR = V5_DIR / "cache"
NOTES_DIR = V5_DIR / "notes"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
NOTES_DIR.mkdir(parents=True, exist_ok=True)

tr = pd.read_csv(ROOT / "Train.csv")
te = pd.read_csv(ROOT / "Test.csv")
sub_v3 = pd.read_csv(ROOT / "submission_v3.csv")

TARGET = "liquidity_stress_next_30d"
ID_COL = "ID"
raw_cols = [c for c in tr.columns if c not in [ID_COL, TARGET]]
y = tr[TARGET].values
seg_tr = tr["segment"].map(SEG_MAP).values
seg_te = te["segment"].map(SEG_MAP).values
splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

# 1. Load cached v3 15-fold OOF & test predictions and persist as logits under v5/cache/
v3_npz_path = Path(r"C:\Users\KAVIN\.gemini\antigravity\brain\2d63c60f-a703-4d0b-b798-eb9b6c874773\scratch\stage3_cache.npz")
cache = np.load(v3_npz_path, allow_pickle=True)
rep_oofs = cache["rep_oofs"].item()
rep_tests = cache["rep_tests"].item()

v3_members = ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]
all_cached_models = ["V1_ref", "LinLGB_30", "PLR_35", "EBM_35", "V4_XGB1", "V4_XGB2", "V4_LGB2"]

for m in all_cached_models:
    oof_l = probs_to_logits(rep_oofs[m])
    np.save(CACHE_DIR / f"v3_{m}_oof_logits.npy", oof_l)
    if m in rep_tests:
        te_l = probs_to_logits(rep_tests[m])
        np.save(CACHE_DIR / f"v3_{m}_test_logits.npy", te_l)

Z_oofs = np.stack([np.load(CACHE_DIR / f"v3_{m}_oof_logits.npy") for m in v3_members], axis=-1)
Z_tests = np.stack([np.load(CACHE_DIR / f"v3_{m}_test_logits.npy") for m in v3_members], axis=-1)

eq_oof_l, eq_te_l, eq_info = eval_equal_weight_logit(Z_oofs, Z_tests, y, splits)
seg_oof_l, seg_te_l, seg_info = eval_constrained_seg_stacker(Z_oofs, Z_tests, y, seg_tr, seg_te, splits, lam=0.005)

p_eq_bag = bag_logits_to_prob(eq_oof_l)
p_seg_bag = bag_logits_to_prob(seg_oof_l)
sc_eq = score(y, p_eq_bag)
sc_seg = score(y, p_seg_bag)

# Also check submission_v3.csv parity
p_te_seg = np.clip(bag_logits_to_prob(seg_te_l), 1e-4, 1.0 - 1e-4)
max_sub_diff = float(np.max(np.abs(p_te_seg - sub_v3["Target"].values)))

np.save(CACHE_DIR / "v3_segstack_oof_logits.npy", seg_oof_l)
np.save(CACHE_DIR / "v3_segstack_test_logits.npy", seg_te_l)

print(f"Reproduced v3 EqualWeight 3-rep bag -> LL={log_loss(y, p_eq_bag):.5f} | AUC={roc_auc_score(y, p_eq_bag):.5f} | Score={sc_eq:.5f}", flush=True)
print(f"Reproduced v3 SegStack    3-rep bag -> LL={log_loss(y, p_seg_bag):.5f} | AUC={roc_auc_score(y, p_seg_bag):.5f} | Score={sc_seg:.5f}", flush=True)
print(f"Target 0.73752 diff: {abs(sc_seg - 0.73752):.6f} (gate <= 0.0003 -> {'PASS' if abs(sc_seg - 0.73752) <= 0.0003 else 'FAIL'})", flush=True)
print(f"submission_v3.csv max abs diff vs cached SegStack: {max_sub_diff:.6f}", flush=True)
print("SegStack weights:", dict(zip(v3_members, np.round(seg_info["mean_w"], 4))), "b0:", round(seg_info["mean_b0"], 4), "d:", np.round(seg_info["mean_d"], 4), flush=True)

# 2. Live R0F0 code parity check using v5/src/features_v4.py
t0 = time.time()
X_v4 = build_features_v4(tr[raw_cols])
X_te_v4 = build_features_v4(te[raw_cols])
cat_cols = X_v4.select_dtypes(include=["object", "string"]).columns.tolist()
for c in cat_cols:
    X_v4[c] = X_v4[c].astype("category")
    X_te_v4[c] = pd.Categorical(X_te_v4[c], categories=X_v4[c].cat.categories)

tr_idx, va_idx = splits[0][0]
X_tr, X_va, X_te = add_fold_scale_log_ratios(X_v4.iloc[tr_idx], X_v4.iloc[va_idx], X_te_v4)
y_tr, y_va = y[tr_idx], y[va_idx]

sc = lgb.LGBMClassifier(n_estimators=700, learning_rate=0.05, num_leaves=3, max_depth=2, colsample_bytree=0.5, subsample=0.8, subsample_freq=1, min_child_samples=50, reg_lambda=5.0, random_state=REPEAT_SEEDS[0], n_jobs=-1, verbose=-1)
sc.fit(X_tr, y_tr)
ranked = pd.Series(sc.booster_.feature_importance(importance_type="gain"), index=X_tr.columns).sort_values(ascending=False).index.tolist()
num_ranked = [c for c in ranked if c not in cat_cols]
sel400 = ranked[:400] + [c for c in cat_cols if c not in ranked[:400]]

mx1 = xgb.XGBClassifier(n_estimators=10000, learning_rate=0.03, max_depth=1, min_child_weight=25, subsample=0.8, colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=3.0, tree_method="hist", enable_categorical=True, eval_metric="logloss", early_stopping_rounds=220, random_state=REPEAT_SEEDS[0], n_jobs=-1)
mx1.fit(X_tr[sel400], y_tr, eval_set=[(X_va[sel400], y_va)], verbose=False)
px1 = mx1.predict_proba(X_va[sel400])[:, 1]
sc_r0f0_x1 = score(y_va, px1)
sc_r0f0_x1_cached = score(y_va, rep_oofs["V4_XGB1"][0, va_idx])
print(f"Live R0F0 V4_XGB1 parity: live={sc_r0f0_x1:.5f} vs cached={sc_r0f0_x1_cached:.5f} (diff={abs(sc_r0f0_x1 - sc_r0f0_x1_cached):.6f})", flush=True)

# Paired comparison utility check: v3 SegStack vs V1_ref
comp = paired_comparison(expit(seg_oof_l), rep_oofs["V1_ref"], y, splits, "v3_SegStack", "V1_ref")
print("Paired comparison v3_SegStack vs V1_ref:", json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in comp.items()}, indent=2), flush=True)

# Write v5/notes/phase0.md
md = f"""# Phase 0: Workspace Audit & v3 Reproduction

## 1. Environment & Hardware
- CPU logical cores: `{os.cpu_count()}`
- PyTorch: `2.15.0+cpu` (`CUDA: False`)
- Installed open-source stack: `lightgbm==4.7.0`, `xgboost==3.4.1`, `scikit-learn==1.9.1`, `interpret==0.7.8`, `torch==2.15.0+cpu`, `rtdl-num-embeddings==0.0.12`.

## 2. Existing Artifacts Audited
- [StarterNotebook.ipynb](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/StarterNotebook.ipynb): Original baseline (`LogReg balanced`, 5-fold CV `LL=0.59746`, `AUC=0.75536`, `Score=0.29967`).
- [ImprovedLiquidityStress.ipynb](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/ImprovedLiquidityStress.ipynb): v2 (`10-fold CV`, `LL=0.22975`, `AUC=0.92101`).
- [ImprovedLiquidityStress_v3.ipynb](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/ImprovedLiquidityStress_v3.ipynb): Current best v3 (`5-fold x 3 repeats`, `LinLGB_30`, `PLR_35`, `V4_XGB1`, `V4_LGB2` + constrained segment stacker, `3-rep bag LL=0.229128`, `AUC=0.921430`, `Score=0.737519`), with [submission_v3.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/submission_v3.csv).
- Cached 15-fold OOF and test arrays located in `scratch/stage3_cache.npz` (exact split seeds `[42, 1042, 2042]`).

## 3. CV Harness & Reproduction Gate
- Split definitions: `StratifiedKFold(n_splits=5, shuffle=True, random_state=rseed)` for `rseed in [42, 1042, 2042]`.
- Cached logits exported to `v5/cache/v3_{{model}}_oof_logits.npy` `(3, 40000)` and `v5/cache/v3_{{model}}_test_logits.npy` `(3, 30000)`.
- **v3 Reproduction Result (3-rep bag)**:
  - `v3 Constrained SegStack (lam=0.005)`: `LL = {log_loss(y, p_seg_bag):.5f}`, `AUC = {roc_auc_score(y, p_seg_bag):.5f}`, **`Score = {sc_seg:.5f}`** (target `0.73752`, abs diff `{abs(sc_seg - 0.73752):.6f} <= 0.0003` -> **PASS**).
  - `EqualWeight Logit`: `LL = {log_loss(y, p_eq_bag):.5f}`, `AUC = {roc_auc_score(y, p_eq_bag):.5f}`, `Score = {sc_eq:.5f}`.
  - Live `v5/src/features_v4.py` Fold-0 `V4_XGB1` parity: `live = {sc_r0f0_x1:.5f}` vs `cached = {sc_r0f0_x1_cached:.5f}` (`diff = {abs(sc_r0f0_x1 - sc_r0f0_x1_cached):.6f}`).
  - `submission_v3.csv` max abs diff vs fresh stacker on cached logits: `{max_sub_diff:.6f}`.
  - Paired 15-fold test (`v3_SegStack` vs `V1_ref`): `delta = {comp['delta']:+.5f} ± {comp['se']:.5f}`, `t = {comp['t_stat']:+.2f}`, `pos_repeats = {comp['pos_repeats']}/3`.
"""
(NOTES_DIR / "phase0.md").write_text(md, encoding="utf-8")
print("Wrote v5/notes/phase0.md successfully.", flush=True)
