# Liquidity Stress Prediction Challenge — v9 Solution

[![Notebook](https://img.shields.io/badge/Notebook-ImprovedLiquidityStress__v9.ipynb-orange?logo=jupyter)](ImprovedLiquidityStress_v9.ipynb)
[![Validation](https://img.shields.io/badge/CV-15--Fold%20Repeated%20Stratified-teal)](#validation-protocol--architecture)
[![Best CV Score](https://img.shields.io/badge/v9%20CV%20Score-0.73814-brightgreen)](#verified-v9-submissions)
[![Best CV LogLoss](https://img.shields.io/badge/v9%20Bagged%20LogLoss-0.22852-blue)](#verified-v9-submissions)

End-to-end tabular ML & deep learning solution for the **Zindi Liquidity Stress Prediction Challenge**, predicting `liquidity_stress_next_30d` (whether a mobile money customer will experience liquidity stress within the next 30 days) from 6 months of transactional history (`m6` oldest → `m1` most recent).

The complete, self-contained **v9** pipeline and all interactive analysis cells are packaged in [`ImprovedLiquidityStress_v9.ipynb`](ImprovedLiquidityStress_v9.ipynb).

---

## Executive Summary

- **Dataset Structure**: `40,000` training snapshots (`15.00%` positive rate, `184` columns) and `30,000` test snapshots (`183` columns) across `10,000` shared customers (`4` train + `3` test snapshots per customer), covering 7 transaction channels (`paybill`, `merchantpay`, `transfer_from_bank`, `mm_send`, `received`, `deposit`, `withdraw`) and 6 monthly average balances.
- **Competition Metric**:
  $$\text{Score} = 0.6 \times \left(1 - \frac{\text{LogLoss}}{0.595}\right) + 0.4 \times \text{ROC\_AUC}$$
- **Strict Validation Protocol**: Fixed **5-Fold × 3-Repeat StratifiedKFold** (`REPEAT_SEEDS = [42, 1042, 2042]`, 15 paired folds). Every modeling and calibration decision is gated by paired 15-fold *t*-tests against the prior version without tuning on Public LB.
- **Final `v9` Breakthrough (`0.73814` CV)**: Upgrading the base pool to 10-seed bagging (`LinLGB_10s`, `V4_LGB2_10s`, `V4_XGB1`) and replacing the supervised `PLR_35` neural member with **fold-clean semi-supervised knowledge distillation (`PLR35_PureDis_10s`)** boosted the neural family by **`+0.000412 ± 0.000083` (`t = +4.97`, `3/3` repeats)** and pushed the calibrated 4-family ensemble to **Bagged LogLoss `0.22852`**, **Bagged AUC `0.92147`**, **Bagged Score `0.73814`** (`+0.000101 ± 0.000041`, `t = +2.48`, `3/3` repeats over `v8`).

---

## Verified v9 Submissions

All submission files in [`v9/`](v9/) passed strict integrity verification (`(30000, 2)`, exact `ID` alignment with `SampleSubmission.csv`, finite probabilities clipped in `[1e-4, 1 - 1e-4]`, aligned test mean `0.150000`):

| Rank | Submission File | Ensemble Pool & Regularization | Bagged LL | Bagged AUC | Bagged Score | Mean Rep Score | Paired vs `v8` (`d ± SE`, `t`, Repeats) | Corr vs `v8` (`MAD`) |
|---:|---|---|---:|---:|---:|---:|---|---|
| **1** | [`v9/sub_1_v9_best.csv`](v9/sub_1_v9_best.csv) | `Repl_Dis10s \| lw0.003_ls0.015_lc0.0005` (`LinLGB_10s`, `PLR35_PureDis_10s`, `V4_XGB1`, `V4_LGB2_10s`) | **0.22852** | 0.92147 | **0.73814** | **0.73777** | **`+0.000101 ± 0.000041`** (`t=+2.48`, `3/3`) | `0.999947` (`0.001287`) |
| **2** | [`v9/sub_2_v9_avgplr.csv`](v9/sub_2_v9_avgplr.csv) | `AvgPLR_4m \| lw0.003_ls0.015_lc0.0005` (`LinLGB_10s`, `0.5*(PLR_35_10s + PLR35_PureDis_10s)`, `V4_XGB1`, `V4_LGB2_10s`) | 0.22854 | 0.92148 | 0.73813 | 0.73775 | `+0.000086 ± 0.000034` (`t=+2.53`, `3/3`) | `0.999965` (`0.001057`) |
| **3** | [`v9/sub_3_v9_5m.csv`](v9/sub_3_v9_5m.csv) | `5m_10s+Dis10s \| lw0.005_ls0.025_lc0.0005` (`4m_10s + PLR35_PureDis_10s`) | 0.22856 | **0.92150** | 0.73812 | 0.73774 | `+0.000080 ± 0.000048` (`t=+1.68`, `3/3`) | `0.999910` (`0.001725`) |

---

## Visualizations & Experimental Progression (from `ImprovedLiquidityStress_v9.ipynb`)

### 1. Cross-Version Progression (`Starter → v9`) & V9 Model Ablations

![Cross-Version CV Progression and V9 Ablation Comparison](assets/v9_progression_and_ablation.png)

*Generated directly in Section 6 of [`ImprovedLiquidityStress_v9.ipynb`](ImprovedLiquidityStress_v9.ipynb).*

| Version | Key Methodology / Milestone | CV Scope | Bagged LL | Bagged AUC | Bagged Score | Public LB (Verified) |
|---|---|---|---:|---:|---:|---:|
| [`StarterNotebook.ipynb`](StarterNotebook.ipynb) | Balanced Logistic Regression on raw features | 5-Fold (Rep 0) | 0.59746 | 0.75536 | 0.29967 | — |
| [`ImprovedLiquidityStress.ipynb`](ImprovedLiquidityStress.ipynb) (`v2`) | 7-model tree/spline Logit Stack | 10-Fold | 0.22975 | 0.92101 | 0.73672 | — |
| [`ImprovedLiquidityStress_v3.ipynb`](ImprovedLiquidityStress_v3.ipynb) (`v3`) | V4 Domain Features (`1,140` cols) + `LinLGB_30` + `PLR_35` + `V4_XGB1` + `V4_LGB2` + `SegStack` | 15-Fold Bag | 0.22914 | 0.92141 | 0.73750 | — |
| [`v5/`](v5/results.md) | `0.1500` Target Prior-Shift Alignment (`c_test = -0.047767`) | 15-Fold Bag | 0.22902 | 0.92148 | 0.73764 | `0.741394549` |
| [`v6/`](v6/results.md) | Per-Segment Stacker Slopes (`SegSlope`, `lam_slope=0.005`) | 15-Fold Bag | 0.22896 | 0.92149 | 0.73771 | — |
| [`v7/`](v7/results.md) | 10-seed base + `PLR45Reg` Hybrid (`5` models) | 15-Fold Bag | 0.22892 | **0.92153** | 0.73777 | — |
| [`v8/`](v8/results.md) | Strictly Monotone Cubic S-Curve Calibration (`MonoCubic`, `lam=5e-4`) | 15-Fold Bag | 0.22861 | 0.92143 | 0.73804 | `0.741428348` |
| [`ImprovedLiquidityStress_v9.ipynb`](ImprovedLiquidityStress_v9.ipynb) (`v9`) | **`4m_10s` + Fold-Clean Semi-Supervised `PLR35_PureDis_10s` + Regularized `SegSlope` + `MonoCubic`** | 15-Fold Bag | **0.22852** | 0.92147 | **0.73814** | Pending Submit |

---

### 2. Probability Calibration & ROC Performance

![Probability Calibration Bias and ROC Curve](assets/v9_calibration_and_roc.png)

- **Why `MonoCubic` + `PLR35_PureDis_10s` Matters**: Across the 40,000 training rows, the `[0.00, 0.20)` and `[0.20, 0.70)` regimes drive over 90% of total LogLoss. Pre-`MonoCubic` models (`v3`) suffered from a systematic S-curve distortion (`+0.25%` over-prediction in `[0.00, 0.02)`, `-1.27%` under-prediction in `[0.10, 0.20)`, and `+1.44%` over-prediction in `[0.40, 0.70)`).
- **Result in `v9`**: Combining `PLR35_PureDis_10s` with `SegSlope(lw=0.003, ls=0.015)` → `MonoCubic(lc=5e-4, df/dz >= 0.20)` → `PriorShift(0.15)` virtually eliminates bias in `[0.00, 0.02)` (`-0.002%`) and `[0.40, 0.70)` (`+0.001%`), while aligning the 30,000 test predictions cleanly to `mean = 0.150000`.

---

### 3. Per-Segment Gains, Simplex Weights & 15-Fold Paired Stability

![Per-Segment Gains, Simplex Weights and 15-Fold Paired Stability](assets/v9_segment_and_ensemble.png)

- **Per-Segment Breakdown (`v9` vs `v8`, OOF Bagged)**:
  - **`HVC` (`n = 3,736`, pos rate `19.03%`)**: `LL 0.32329 → 0.32312`, `Score 0.62400 → 0.62416` (**`+0.000158`**), with softened `SegSlope` (`a = -0.0353, d = -0.0064`).
  - **`LVC` (`n = 15,732`, pos rate `17.23%`)**: `LL 0.24234 → 0.24222`, `Score 0.72472 → 0.72488` (**`+0.000158`**), `SegSlope` (`a = +0.0077, d = -0.0028`).
  - **`MVC` (`n = 20,532`, pos rate `12.56%`)**: `LL 0.20085 → 0.20082`, `Score 0.76821 → 0.76825` (**`+0.000034`**), with sharpened `SegSlope` (`a = +0.0276, d = +0.0092`).
- **Learned Simplex Weights**: Balanced across 4 genuinely diverse model families — `PLR35_PureDis_10s` (`37.4%`), `LinLGB_10s` (`26.7%`), `V4_LGB2_10s` (`18.2%`), and `V4_XGB1` (`17.7%`).
- **15-Fold Consistency**: Positive paired gain over `v8` across **all 3 repeats (`3/3`)**, winning `13/15` folds (`+0.000101 ± 0.000041`, `t = +2.48`).

---

### 4. V4 Feature Engineering, Semi-Supervised Distillation & Leakage Forensics

![Top V4 Features, Distillation Gain and Customer Audit](assets/v9_distillation_and_features.png)

- **Top V4 Features**: Driven by recent-vs-past liquidity trajectories (`bal_rec3_div_past3`, `rec3_in_out_rel`, `rec3_in_out_ratio`, `bal_rel_change`, `inflow_rel_change`, `bal_log_ratio_s`, `withdraw_surge_vs_bal_drop`), engineered strictly per row (`1,116` base cols) plus `24` fold-safe scale-normalized log-ratios (`1,140` cols total).
- **Fold-Clean Semi-Supervised Distillation**:
  - Inside each CV fold `(tr_idx, va_idx)`, a 4-family **Teacher4** (`0.22 LinLGB_30 + 0.18 V4_LGB2 + 0.20 V4_XGB1 + 0.40 PLR35_Pure_3s`, early-stopped on a 90/10 inner split of `tr_idx`) predicts soft targets `p_te_soft` on the 30,000 unlabeled `Test.csv` rows (**zero `va_idx` leakage, zero test labels**).
  - Student **`PLR35_PureDis_10s`** trains on `tr_idx` (weight `1.0`) + unlabeled `Test.csv` (`p_te_soft`, weight `0.50`), winning **`14/15` folds** and **`3/3` repeats** over `PLR_35_10s` (`0.73698 → 0.73731`, **`+0.000412 ± 0.000083`, `t = +4.97`**).
- **Leakage Forensics**: Across all `10,000` shared customers × `7` snapshots (`42` row pairs × `25` month lags = `10.5M` checks), only `22` non-zero 2-month integer volume matches occurred, and per-customer positive counts `[5260, 3629, 973, 127, 11]` match `Binomial(4, 0.15)` (`χ² = 9.43, p = 0.05128`), confirming **zero time-series leakage** and a true Bernoulli noise ceiling around `~0.2285` LogLoss.

---

## Validation Protocol & Architecture

```mermaid
flowchart LR
    A["Raw Data (184 cols)<br/>40k Train + 30k Test"] --> B["V4 Feature Engineering<br/>1,116 Base + 24 Fold Scale Log-Ratios"]
    B --> C1["LinLGB_10s<br/>Piecewise-Linear GBDT (Top 30)"]
    B --> C2["V4_XGB1<br/>Shallow XGB d=1 (Top 400)"]
    B --> C3["V4_LGB2_10s<br/>Shallow LGBM d=1 (Top 400)"]
    B --> T["Fold-Clean Teacher4<br/>(90/10 inner split of tr_idx)"]
    T -->|"Soft Test Labels (w=0.50)"| C4["PLR35_PureDis_10s<br/>PyTorch PeriodicEmbeddings (10 seeds)"]
    C1 & C2 & C3 & C4 --> D["Stage-2 SegSlope Stacker<br/>(lw=0.003, ls=0.015)"]
    D --> E["MonoCubic Calibrator<br/>(df/dz >= 0.20, lc=5e-4)"]
    E --> F["PriorShift (0.1500)<br/>-> v9/sub_1_v9_best.csv"]
```

### Rejected `v9` Hypotheses (Controlled 15-Fold & Repeat-0 Evidence)

Every alternative model family, calibration variant, and hyperparameter recipe was tested and cleanly rejected when it failed to beat `v8_base` (`0.73804`) on paired CV:

| Hypothesis / Experiment | Scope | Standalone Score | Paired / Stack Delta | Decision |
|---|---|---:|---|---|
| `MonoPoly5` / `MonoCubLoc` calibration | 15 folds | `0.73803` / `0.73798` | `-0.000011` / `-0.000051` vs `v8` | Overfit `MonoCubic(5e-4)` |
| Multi-scale Cosine/RBF Kernel `k-NN` | 15 folds | `0.64301` (`LL=0.30350`) | `alpha = 0.000` | Curse of dimensionality |
| `Free9` unrestricted simplex stacker | 15 folds | `0.73802` (`lam_w=0`) | `-0.000042` (`t=-0.61`) vs `v8` | Weak families hurt 4-model simplex |
| Unsupervised `SwapDAE_MLP` (70k pretrain) | Rep 0 | `0.71605` (`LL=0.24584`) | `alpha = 0.000` | Underperformed `PeriodicEmbeddings` |
| `HistGradientBoostingClassifier d=2` | Rep 0 | `0.73299` (`LL=0.23269`) | `alpha = 0.000` | Inferior to depth-1 `LGBM`/`XGB` |
| In-fold L2 Logistic residual on `v8` | 15 folds | `0.73700–0.73736` | `t = -9.36` to `-12.68` (`0/3`) | Post-hoc feature fitting overfits |
| `PLR35_SWASkip` (Linear skip + SWA) | Rep 0 | `0.73589` (`LL=0.23042`) | `-0.00042` vs `PLR35_Ctrl` | Underperformed 100% `OneCycleLR` |
| `LinLGB30_Distill` (duplicated weighted Test) | Rep 0 | `0.73601` (`LL=0.23037`) | Neutral/below `LinLGB_10s` | Did not improve over `LinLGB_10s` |
| `PLR40_Wide_5s` (`d=16, n_freq=48`) | Rep 0 | `0.73646` (`LL=0.22993`) | `-0.000026` in stack | Wider embeddings overfit on 32k rows |
| `V4_XGB1_Tuned_5s` / `V4_LGB_Top200_5s` | Rep 0 | `0.73286` / `0.73382` | `-0.000110` / `-0.000077` | `top 200–250` + heavy reg lost weak ratios |
| `CatBoost depth=1` (`top150` / `top300`) | Rep 0 | `0.73375` / `0.73366` | `-0.000095` / `-0.000092` | Standalone ~0.003 below `PLR` |

---

## Repository Structure

```text
├── ImprovedLiquidityStress_v9.ipynb   # Self-contained v9 notebook (pipeline + visualizations)
├── ImprovedLiquidityStress_v3.ipynb   # v3 baseline notebook (V4 features + PLR_35 + SegStack)
├── ImprovedLiquidityStress.ipynb      # v2 notebook (10-fold diverse ensemble)
├── StarterNotebook.ipynb              # Competition starter notebook (LogReg baseline)
├── README.md                          # Project overview, results & notebook visualizations
├── data_dictionary.csv                # Feature definitions for all 184 columns
├── assets/                            # Exported high-res plots from ImprovedLiquidityStress_v9.ipynb
│   ├── v9_progression_and_ablation.png
│   ├── v9_calibration_and_roc.png
│   ├── v9_segment_and_ensemble.png
│   └── v9_distillation_and_features.png
├── v9/                                # v9 modular scripts, logs, results ledger & final submissions
│   ├── diag_deep.py                   # Leak forensics & residual correlation audit
│   ├── step1_cal_and_knn.py           # MonoPoly5/MonoCubLoc calibration, Kernel k-NN & Free9 stacker
│   ├── step2_swap_dae_and_hgbc.py     # Unsupervised 70k SwapDAE MLP & HGBC d=2
│   ├── step3_quick_checks.py          # 4m_10s sweep & L2 residual correction tests
│   ├── step4_distill_and_plr_tune.py  # Repeat-0 Teacher4 + SWA/Skip/Distill ablation
│   ├── step5_v4_model_tuning.py       # Repeat-0 Pure OneCycle PLR distillation & GBDT tuning
│   ├── step5b_catboost_d1.py          # CatBoost depth=1 oblivious stump check
│   ├── step5c_promote_plr_distill_15f.py # Full 15-fold Teacher4 & PLR35_PureDis_10s training
│   ├── step6_finalize.py              # Full 15-fold sweep & submission verification
│   ├── results.md                     # Detailed v9 experiment ledger
│   ├── logs/                          # Execution logs for every v9 step
│   ├── sub_1_v9_best.csv              # Primary submission (Bagged CV 0.73814)
│   ├── sub_2_v9_avgplr.csv            # Secondary submission (Bagged CV 0.73813)
│   └── sub_3_v9_5m.csv                # Tertiary 5-model submission (Bagged CV 0.73812)
└── v5/, v6/, v7/, v8/                 # Historical evolution modules, experiment ledgers & submissions
```

---

## Reproducing the v9 Pipeline

1. **Data Setup**: Place `Train.csv`, `Test.csv`, and `SampleSubmission.csv` from the Zindi competition in the repository root (ignored in git via `.gitignore`).
2. **Environment**: Python 3.12+ with `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `torch`, `rtdl_num_embeddings`, `matplotlib`, and `seaborn`.
3. **Run the Notebook**:
   - Open [`ImprovedLiquidityStress_v9.ipynb`](ImprovedLiquidityStress_v9.ipynb).
   - Keep `RUN_FULL_TRAINING = False` to reproduce Stage-2 optimization, forensics, and visualizations from cached fold logits, or set `RUN_FULL_TRAINING = True` to retrain `Teacher4` and `PLR35_PureDis_10s` across all 15 folds (`LinLGB_10s`, `V4_LGB2_10s`, and `V4_XGB1` logits are loaded from `v5/cache/`, generated via `v5/phase2a_part1_trees.py` and `ImprovedLiquidityStress_v3.ipynb`).
4. **Modular CLI Pipeline (`v9/`)**:
   ```bash
   python v9/diag_deep.py
   python v9/step5c_promote_plr_distill_15f.py
   python v9/step6_finalize.py
   ```
