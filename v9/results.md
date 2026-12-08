# V9 Financial Stress Experiment Ledger

## Starting Baseline (`v8`) & Reality Check
- **Reference Baseline (`v8/sub_1_v8_best.csv`)**: `4m_v3` (`LinLGB_30`, `PLR_35`, `V4_XGB1`, `V4_LGB2`) + `SegSlope(0.005) -> MonoCubic(5e-4) -> PriorShift(0.15)`
  - 15-fold (3 repeats x 5 folds) bagged CV: `LL = 0.22861`, `AUC = 0.92143`, **`Score = 0.73804`**
  - Zindi Public LB: **`0.741428348`**
- **Time-Series Leak Forensics (`v9/diag_deep.py`)**: Across 10,000 customers x 7 snapshots (42 row pairs x 25 lags), only 22 non-zero 2-month integer volume matches and 982 1% balance matches occurred — **no overlapping time-series leak** exists.
- **Target Assessment (`0.744` target)**: Reaching `0.744` (`+0.0026` Public LB / `+0.006` CV over `0.73804`) is **not realistically achievable** on this dataset without an external leak because the signal is near the Bayes/Bernoulli noise ceiling. Every gain below is verified strictly against `v8` on 15-fold CV without tuning on Public LB.

---

## Verified Final Submissions (`v9/`)

| Submission | Pool & Pipeline | Bagged LL | Bagged AUC | Bagged Score | Mean Rep Score | Paired vs `v8` (`d ± SE`, `t`, repeats) | Mean Test Prob / Corr vs `v8` |
|---|---|---|---|---|---|---|---|
| [sub_1_v9_best.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v9/sub_1_v9_best.csv) | `Repl_Dis10s \| lw0.003_ls0.015_lc0.0005` (`LinLGB_10s`, `PLR35_PureDis_10s`, `V4_XGB1`, `V4_LGB2_10s`) | **0.22852** | 0.92147 | **0.73814** | **0.73777** | **`+0.000101 ± 0.000041`** (`t=+2.48`, `3/3`) | `0.150000` (`r=0.999947`) |
| [sub_2_v9_avgplr.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v9/sub_2_v9_avgplr.csv) | `AvgPLR_4m \| lw0.003_ls0.015_lc0.0005` (`LinLGB_10s`, `0.5*(PLR_35_10s + PLR35_PureDis_10s)`, `V4_XGB1`, `V4_LGB2_10s`) | 0.22854 | 0.92148 | 0.73813 | 0.73775 | `+0.000086 ± 0.000034` (`t=+2.53`, `3/3`) | `0.150000` (`r=0.999965`) |
| [sub_3_v9_5m.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v9/sub_3_v9_5m.csv) | `5m_10s+Dis10s \| lw0.005_ls0.025_lc0.0005` (`4m_10s + PLR35_PureDis_10s`) | 0.22856 | **0.92150** | 0.73812 | 0.73774 | `+0.000080 ± 0.000048` (`t=+1.68`, `3/3`) | `0.150000` (`r=0.999910`) |

All 3 CSVs passed integrity validation: shape `(30000, 2)`, columns `['ID', 'Target']`, exact ID match with `SampleSubmission.csv`, finite probabilities in `[0.000902, 0.9999]`, mean `0.150000`.

### Per-Segment Improvement (`sub_1_v9_best` vs `v8_base`, OOF Bagged)
- `HVC (n=3,736)`: `LL 0.32329 -> 0.32312`, `Score 0.62400 -> 0.62416` (`+0.000158`)
- `LVC (n=15,732)`: `LL 0.24234 -> 0.24222`, `Score 0.72472 -> 0.72488` (`+0.000158`)
- `MVC (n=20,532)`: `LL 0.20085 -> 0.20082`, `Score 0.76821 -> 0.76825` (`+0.000034`)

---

## Key Experiments & Decisions

### 1. Accepted: `4m_10s` Base Pool + `SegSlope` Regularization (`v9/step3_quick_checks.py`)
- Switching from `4m_v3` (`0.73804`) to `4m_10s` (`LinLGB_30_10s`, `PLR_35_10s`, `V4_XGB1`, `V4_LGB2_10s`) improved CV to `0.73807`, and increasing `lam_slope` from `0.005` to `0.015` reached `LL=0.22858`, `AUC=0.92147`, `Score=0.73809` (`+0.000043 ± 0.000026`, `t=+1.61`, `3/3` repeats vs `v8`).
- `5m_10s` (including `PLR45_5s`) dropped to `0.73803`.

### 2. Accepted Breakthrough: Fold-Clean Semi-Supervised Distillation (`PLR35_PureDis_10s`, `v9/step5_v4_model_tuning.py`, `v9/step5c_promote_plr_distill_15f.py`)
- **Design (zero `va_idx` leakage, zero test labels)**: Inside each fold `(tr_idx, va_idx)`, a 4-family Teacher (`0.22 LinLGB_30 + 0.18 V4_LGB2 + 0.20 V4_XGB1 + 0.40 PLR35_Pure_3s`, tree early stopping on a 90/10 inner split of `tr_idx`) generated soft probabilities `p_te_soft` on the 30,000 unlabeled Test rows. Student `PLR35_PureDis` (`PeriodicEmbeddings(35, d=12, n_freq=32)`, `Linear->SiLU->Dropout(0.35)->Linear`, `18`-epoch `OneCycleLR(max_lr=1e-3, wd=2e-2)`) trained jointly on `tr_idx` (weight `1.0`, hard labels) and Test (weight `0.50`, `p_te_soft`).
- **Repeat 0 ablation (`step5_v4_model_tuning.py`)**: Compared to identical `PLR35_Pure_5s` without distillation (`LL=0.22985`, `Score=0.73657`), **`PLR35_PureDis_5s`** won **5/5 folds** (`LL=0.22947`, `Score=0.73702`, `+0.00045` standalone).
- **15-fold promotion (`step5c_promote_plr_distill_15f.py`)**:
  - Teacher4 standalone (15 folds): `LL=0.22924`, `AUC=0.92143`, `Score=0.73740`.
  - `PLR_35_10s` reference (15 folds): `LL=0.22956`, `AUC=0.92118`, `Score=0.73698`.
  - **`PLR35_PureDis_10s` (15 folds)**: **`LL=0.22926`, `AUC=0.92126`, `Score=0.73731`** (paired gain vs `PLR_35_10s`: **`+0.000412 ± 0.000083`, `t=+4.97`, `3/3` repeats**).
  - Replacing `PLR_35_10s` in `4m_10s` (`lw=0.003, ls=0.015, lc=0.0005`) yielded **`v9/sub_1_v9_best.csv`** (`LL=0.22852`, `AUC=0.92147`, `Score=0.73814`, `d_v8=+0.000101 ± 0.000041`, `t=+2.48`, `3/3` repeats).

### 3. Rejected Hypotheses (Controlled CV Evidence)
| Experiment | Scope | Standalone Score | Impact vs Baseline | Reason Dropped |
|---|---|---|---|---|
| `MonoPoly5` / `MonoCubLoc` calibration | 15 folds (`step1`) | `0.73803` / `0.73798` | `-0.000011` / `-0.000051` vs `v8` | Extra cubic/local degrees of freedom overfit `MonoCubic(5e-4)` |
| Multi-scale Cosine/RBF Kernel `k-NN` | 15 folds (`step1`) | `0.64301` (`LL=0.30350`) | `0.000` weight (`+0.000000` Rep0) | Curse of dimensionality hurts calibration |
| `Free9` simplex stacker | 15 folds (`step1`) | `0.73802` (`lam_w=0`) | `-0.000042` (`t=-0.61`) vs `v8` | Weak families hurt regularized 4-model simplex |
| Unsupervised `SwapDAE_MLP` | Rep 0 (`step2`) | `0.71605` (`LL=0.24584`) | `alpha=0.000` (`+0.000000`) | Too weak vs `PeriodicEmbeddings` |
| `HistGradientBoostingClassifier d=2` | Rep 0 (`step2`) | `0.73299` (`LL=0.23269`) | `alpha=0.000` (`+0.000000`) | Inferior to regularized depth-1 `LGBM`/`XGB` |
| In-fold L2 Logistic residual on `v8` | 15 folds (`step3`) | `0.73700–0.73736` | `t=-9.36` to `-12.68` (`0/3`) | Stage-2 post-hoc feature fitting overfits |
| `PLR35_SWASkip` (Linear skip + Cosine/SWA) | Rep 0 (`step4`) | `0.73589` (`LL=0.23042`) | `-0.00042` vs `PLR35_Ctrl` (`0.73631`) | Linear skip + SWA + 90% split underperformed `OneCycle` 100% |
| `LinLGB30_Distill` (weighted duplicated Test) | Rep 0 (`step4`) | `0.73601` (`LL=0.23037`) | Neutral/below `LinLGB_10s` (`0.73628`) | Did not beat `LinLGB_30_10s` standalone |
| `PLR40_Wide_5s` (`d=16, n_freq=48`) | Rep 0 (`step5`) | `0.73646` (`LL=0.22993`) | `-0.000026` in stack | Wider embeddings overfit on 32k rows |
| `V4_XGB1_5s` / `V4_XGB1_Tuned_5s` (top 250) | Rep 0 (`step5`) | `0.73475` / `0.73286` | `-0.000028` / `-0.000110` repl | Stricter inner-val cut & `top 250` lost signal |
| `V4_LGB_Top200_5s` (`max_bin=127`) | Rep 0 (`step5`) | `0.73382` (`LL=0.23209`) | `-0.000077` in stack | `top 200` + heavy reg lost useful weak ratios |
| `CatBoost depth=1` (`top150` / `top300`) | Rep 0 (`step5b`) | `0.73375` / `0.73366` | `-0.000095` / `-0.000092` | Standalone ~0.003 below `PLR`, hurts stack |
