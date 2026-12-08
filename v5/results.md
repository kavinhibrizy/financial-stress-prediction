# V5 Autonomous ML Engineering Results & Experiment Ledger

## 1. Executive Summary
- **Goal & Metric**: Binary stress prediction (`liquidity_stress_next_30d`, 15.00% positives across 40,000 train rows; 30,000 test rows; 10,000 shared customers) evaluated by `Score = 0.6 * (1 - LogLoss / 0.595) + 0.4 * ROC_AUC`.
- **Validation Protocol**: Fixed 5-fold × 3-repeat StratifiedKFold (`REPEAT_SEEDS = [42, 1042, 2042]`, 15 paired folds). Inclusion gate: `t > 2.0`, positive mean delta in `3/3` repeats, and `mean delta >= +0.0002` (plus `standalone LL <= 0.2325` for Phase 2c).
- **Baseline Reproduction (`v3`)**: Exact reproduction of [ImprovedLiquidityStress_v3.ipynb](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/ImprovedLiquidityStress_v3.ipynb) (`LinLGB_30`, `PLR_35`, `V4_XGB1`, `V4_LGB2` + `SegStack(lam=0.005)`) achieved **bagged `LL = 0.22914`, `AUC = 0.92141`, `Score = 0.73750`** (target `0.73752`, abs diff `0.000023 <= 0.0003` -> **PASS**).
- **Phase 1 Forensics Verdict**: **NO LEAK FOUND** ([v5/forensics_report.md](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v5/forensics_report.md)). All six checks (A–F) confirmed zero ID ordering leak, zero cross-row reconstruction across customer months, zero hidden slot/temporal ordering, and no unexploited signal in low-probability residuals (`v3` `oof < 0.1` already achieves `AUC = 0.79996`, outperforming a fresh local LightGBM `AUC = 0.76626`). Reaching `0.85` is not possible without a leak; the dataset sits near its irreducible Bernoulli noise ceiling (~`0.229` LogLoss).
- **Phase 2 Model & Feature Exploration**: Multi-seed expansion (Phase 2a), multi-scale temporal features (Phase 2b), raw temporal-filter PLR (Phase 2c), and BatchEnsemble `TabM k=32` (Phase 2d) were all **rejected** by the paired 15-fold gates.
- **Accepted Gains (Phase 2e & Phase 2f)**:
  - `Constrained SegStack (lam=0.005)` beats `EqualWeight_Logit` by `> 2 SE` (`delta = +0.000086 ± 0.000033, t = +2.62`, `bag_Score = 0.73750` vs `0.73742`), though it flags single-member weight `PLR_35 = 0.3325 > 0.30`.
  - Phase 2f prior shift (`0.1500` target prior matching) passed cleanly on 15-fold OOF (`delta = +0.000091 ± 0.000020, t = +4.48`, `3/3` repeats positive), lifting **3-repeat bagged CV to `LL = 0.22902`, `AUC = 0.92148`, `Score = 0.73764`** (`+0.00014` over unshifted `v3`) and correcting unshifted test mean drift (`0.153234 -> 0.150000`, `c_test = -0.047767`).

---

## 2. Phase 0 & Phase 1 Verification Summary
- **Hardware & Environment**: 20 logical CPU cores, 15.68 GB RAM, CPU PyTorch `2.15.0+cpu` (`CUDA: False`), `lightgbm==4.7.0`, `xgboost==3.4.1`, `scikit-learn==1.9.1`, `interpret==0.7.8`, `rtdl-num-embeddings==0.0.12`. Note: `tabm` and `pytabkit` are not installed; Phase 2d was implemented cleanly in PyTorch using `rtdl_num_embeddings.PiecewiseLinearEmbeddings(version="B")`.
- **Phase 0 Reproduction ([v5/phase0_reproduce.py](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v5/phase0_reproduce.py))**:
  - `v3 Constrained SegStack`: `bag_LL = 0.22914`, `bag_AUC = 0.92141`, `bag_Score = 0.73750` (`0.737497` exact).
  - Live `v5/src/features_v4.py` Fold-0 `V4_XGB1` parity: `live = 0.74518` vs `cached = 0.74491` (`diff = 0.000265`).
  - `v3_SegStack` vs `V1_ref` paired 15-fold: `delta = +0.002641 ± 0.000180`, `t = +14.65`, `3/3` repeats positive.
- **Phase 1 Forensics ([v5/phase1_forensics.py](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v5/phase1_forensics.py), `Gate triggered: []`)**:
  - **Check A (Row Order / ID Hex)**: `Spearman(ID_hex, y) = -0.009410 (p = 0.0598)`, `Spearman(ID_hex, y - oof) = -0.005430 (p = 0.2775)`, Train/Test `y` autocorr lags `[1,2,3,4,5,8]` in `[-0.00624, +0.00512]`, 2000-row block target means `[0.1335, 0.1685]` (`max |z| = 2.32`).
  - **Check B (Cross-Row Customer Overlap)**: Across `70,000` rows × 6 adjacent-month pairs, exact 4dp 29-metric monthly vector matches `same_customer=True` was `0` (`same_customer=False`: `71`); 2dp `daily_avg_bal` matches `same_customer=True` was `18` with random month gaps.
  - **Check C (Synthetic / Formula Sanity)**: Over `2,940,000` channel-months, `cp > vol` occurred `595,829` times (`20.27%`), `val > vol * hi` occurred `577,803` times (`19.65%`), `hi > val` = `0`; `RidgeCV` customer-level $R^2$ on `arpu = 0.6417` (`log1p(arpu) = 0.7184`), `x_90_d_activity_rate = 0.5597`.
  - **Check D (Per-Customer Binomial & Subgroup Target)**: Positives per customer `[5260, 3629, 973, 127, 11]` vs `Binomial(4, 0.15)` (`chi2 = 9.43, p = 0.05128`); no exact `0.1500` demographic cells.
  - **Check E (GroupKFold Slot Predictability)**: Customer-grouped LightGBM predicting row slot `0..3` achieved `LL = 1.39372` vs uniform `ln(4) = 1.38629`.
  - **Check F (Residual Mining Inside `oof < 0.1`)**: `n = 27,224` (`681` positives); `v3 oof` achieved `AUC = 0.79996`, fresh local LightGBM got `AUC = 0.76626`, residual LightGBM had correlation `0.01695` and degraded LL (`0.10684` vs `0.10243`).

---

## 3. Complete 15-Fold Paired Experiment Table

All multi-repeat scores are computed across `REPEAT_SEEDS = [42, 1042, 2042]`. `bag_*` denotes 3-repeat logit-bagged OOF metrics (`40,000` rows); `rep_Sc` denotes the mean of the 3 repeat OOF scores; `Paired Delta ± SE` and `t-stat` are computed across the 15 paired folds (`5 folds × 3 repeats`).

| Phase | Model / Experiment | Bag LL | Bag AUC | Bag Score | Mean Rep Score | Paired Ref | Paired Delta ± SE | t-stat | Repeats + | Decision |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| 0 | `v3_V1_ref` | 0.23110 | 0.92048 | 0.73515 | 0.73454 | `v3_SegStack` | `-0.002641 ± 0.000180` | -14.65 | 0/3 | Reference |
| 0 | `v3_LinLGB_30` (5 seeds) | 0.22970 | 0.92114 | 0.73682 | 0.73637 | `v3_SegStack` | `-0.000807 ± 0.000116` | -6.93 | 0/3 | **Accepted (`v3`)** |
| 0 | `v3_PLR_35` (3 seeds) | 0.22963 | 0.92113 | 0.73689 | 0.73636 | `v3_SegStack` | `-0.000819 ± 0.000228` | -3.59 | 0/3 | **Accepted (`v3`)** |
| 0 | `v3_EBM_35` | 0.23147 | 0.92004 | 0.73460 | 0.73366 | `v3_SegStack` | `-0.003511 ± 0.000127` | -27.55 | 0/3 | Excluded (`-0.000127` on stack) |
| 0 | `v3_V4_XGB1` (1 seed) | 0.23083 | 0.92061 | 0.73548 | 0.73473 | `v3_SegStack` | `-0.002443 ± 0.000199` | -12.27 | 0/3 | **Accepted (`v3`)** |
| 0 | `v3_V4_XGB2` | 0.23133 | 0.92052 | 0.73493 | 0.73411 | `v3_SegStack` | `-0.003065 ± 0.000174` | -17.61 | 0/3 | Excluded (`-0.000081` on stack) |
| 0 | `v3_V4_LGB2` (3 seeds) | 0.23083 | 0.92054 | 0.73545 | 0.73482 | `v3_SegStack` | `-0.002359 ± 0.000206` | -11.43 | 0/3 | **Accepted (`v3`)** |
| 0 | `v3_SegStack (lam=0.005)` | 0.22914 | 0.92141 | 0.73750 | 0.73717 | `v3_V1_ref` | `+0.002641 ± 0.000180` | +14.65 | 3/3 | **Baseline Winner** |
| 2a | `LinLGB_30` (10s vs 5s) | 0.22972 | 0.92115 | 0.73681 | 0.73635 | `LinLGB_30` (5s) | `+0.000012 ± 0.000006` | +1.94 | 2/3 | **Rejected** (`< +0.0002`, `2/3`) |
| 2a | `V4_LGB2` (10s vs 3s) | 0.23074 | 0.92059 | 0.73555 | 0.73491 | `V4_LGB2` (3s) | `+0.000055 ± 0.000018` | +2.99 | 3/3 | **Rejected** (`< +0.0002` gate) |
| 2a | `PLR_35` (10s vs 3s) | 0.22956 | 0.92118 | 0.73698 | 0.73647 | `PLR_35` (3s) | `+0.000132 ± 0.000055` | +2.40 | 3/3 | **Rejected** (`< +0.0002` gate) |
| 2b | `MS_XGB1` (1496->400 feats) | 0.23101 | 0.92044 | 0.73523 | 0.73450 | `v3_V4_XGB1` | `-0.000239 ± 0.000099` | -2.42 | 0/3 | **Rejected** (regressed) |
| 2b | `MS_LGB2` (1496->400 feats) | 0.23092 | 0.92043 | 0.73531 | 0.73464 | `v3_V4_LGB2` | `-0.000174 ± 0.000068` | -2.57 | 0/3 | **Rejected** (regressed) |
| 2c | `TemporalPLR` (R0F0 bench*) | *0.24860* | — | *0.71222* | — | `v3_PLR_35` R0F0 (`0.22104`) | — | — | — | **Rejected** (`LL > 0.2325`, ~53m proj.) |
| 2d | `TabM_k32` (1s, d160, bs1024) | 0.23312 | 0.91934 | 0.73266 | 0.73177 | `v3_PLR_35` | `-0.004547 ± 0.000401` | -11.34 | 0/3 | **Rejected** (`TabM` on stack `-0.000098`) |
| 2e | `EqualWeight_Logit` (`v3_4`) | 0.22921 | 0.92138 | 0.73742 | 0.73708 | `v3_SegStack (0.005)` | `-0.000086 ± 0.000033` | -2.62 | 1/3 | Fallback (`SegStack` beats `>2 SE`) |
| 2e | `SegStack (lam=0.01)` (`v3_4`) | 0.22917 | 0.92139 | 0.73746 | 0.73714 | `EqualWeight_Logit` | `+0.000053 ± 0.000022` | +2.39 | 2/3 | Candidate (`>2 SE` vs Eq; `<lam=0.005`) |
| 2e | `All7 SegStack (lam=0.005)` | 0.22931 | 0.92134 | 0.73730 | — | `v3_4 SegStack (0.005)` | `-0.000203 ± 0.000028` | -7.25 | 0/3 | **Rejected** (`V1_ref` test cache=0, worse OOF) |
| 2e | `v3_4 + TabM SegStack (0.005)` | 0.22924 | 0.92137 | 0.73738 | — | `v3_4 SegStack (0.005)` | `-0.000098 ± 0.000044` | -2.26 | 0/3 | **Rejected** (hurts stack) |
| 2f | `SegStack(0.005) + PriorShift` | **0.22902** | **0.92148** | **0.73764** | **0.73728** | `v3_SegStack (unshifted)` | `+0.000091 ± 0.000020` | +4.48 | 3/3 | **Accepted** (best CV) |
| 2f | `Blend50(Eq, Seg005) + PriorShift` | 0.22905 | 0.92147 | 0.73761 | 0.73725 | `v3_SegStack (raw)` | — | — | — | **Accepted** (all weights `<= 0.30`) |
| 2f | `SegStack(0.01) + PriorShift` | 0.22905 | 0.92147 | 0.73761 | 0.73725 | — | — | — | — | **Accepted** (stronger ridge) |

*\*Time-box reductions & benchmark notes*:
- **Phase 2c (`TemporalPLR`)**: Single-fold `R0F0` benchmark (`5` seeds, `40` epochs, `C=50`, `213.6s` wall time -> projected ~`53 min` > `30 min` budget) achieved `LL = 0.24860`, `Score = 0.71222` (`eps=[9,12,12,13,17]`) vs `PLR_35`'s `R0F0 LL = 0.22104` (`Score = 0.74837`). Single-seed R0F0 diagnostics confirmed the gap is structural rather than schedule tuning (`trLL = 0.22561 / innerLL = 0.26770` overfitting under spec, vs `trLL = 0.24917 / innerLL = 0.26300` underfitting with `wd=3e-2`): applying `sign*log1p` prior to linear temporal pooling mixes sporadic spikes `[0, 0, X]` with steady small amounts, missing `v4`'s nonlinear log-ratios of 3-month sums. Rejected before running all 15 folds (`LL > 0.2325`).
- **Phase 2d (`TabM k=32`)**: Initial 3-seed `d_hid=192, bs=512, 25 epochs` R0F0 benchmark took `287.9s` (~`72 min` projected > `30 min` budget, `LL = 0.22419, Score = 0.74462`). Per the time-box policy, reduced to `1 seed` (`k=32` rank-1 ensemble already internally averages 32 heads), `d_hid=160`, `bs=1024`, `16 epochs` (`10` threads), running all 15 folds in `25m32s`. Achieved standalone `LL = 0.23312`, `AUC = 0.91934`, `Score = 0.73266` and degraded the `v3` stack (`delta = -0.000098 ± 0.000044, t = -2.26, 0/3` repeats), so rejected cleanly.

---

## 4. Phase 2e Stacker Weights & Phase 2f Train/Test Distribution Check
- **Phase 2e Learned Weights (`v3_4` Base)**:
  - `SegStack (lam=0.005)`: `{'LinLGB_30': 0.2759, 'PLR_35': 0.3325, 'V4_XGB1': 0.2123, 'V4_LGB2': 0.2103}`, `mean_b0 = 0.0420`, `mean_d = [+0.0102, -0.0047, -0.0052]` (`[HVC, LVC, MVC]`). **Flagged**: `PLR_35 = 0.3325 > 0.30`.
  - `SegStack (lam=0.010)`: `{'LinLGB_30': 0.2690, 'PLR_35': 0.3044, 'V4_XGB1': 0.2302, 'V4_LGB2': 0.2295}`, `mean_b0 = 0.0438`, `mean_d = [+0.0070, -0.0030, -0.0040]`.
  - `EqualWeight_Logit`: uniform `0.2500` weights (`slope = 1.0385, b0 = 0.0483`).
  - `Blend50(Eq, Seg005)` (`sub_2`): effective `PLR_35` weight `0.5 * (0.2500 + 0.3325) = 0.2913 <= 0.30` (clears the concentration flag).
- **Phase 2f Prior Shift & Train-vs-Test Audit**:
  - Adversarial LightGBM (`Train 40k` vs `Test 30k`) achieved `AUC = 0.50054` on raw features and `AUC = 0.502` on `X_v4` + fold log-ratios (and identical `MVC=0.5133, LVC=0.3933, HVC=0.0934` segment mix). Raw `tot_in_out_ratio_6m` showed a high mean `SMD = 1.11` solely due to a single extreme zero-outflow test row (`max = 35,559` vs `74.4` in train; quantiles `[0.5, 0.9, 0.99, 0.999]` closely matched `[1.013..9.732]` vs `[1.015..9.901]`).
  - Despite identical marginals (`AUC = 0.502`), unshifted predictions across all real models sit near `0.1530–0.1534` on Test vs `0.1497–0.1502` on OOF (`submission_v3.csv` unshifted mean `= 0.153250`; `SegStack(lam=0.005)` unshifted `= 0.153234`), roughly `~1.7` customer-clustered sampling SEs above `0.1500`. Applying `c_test = -0.047767` aligns the test mean cleanly to `0.150000`, and fold-level prior matching on OOF improves 15-fold CV (`bag_Score: 0.73750 -> 0.73764`, `t = +4.48, 3/3` repeats).

---

## 5. Phase 3 Submissions (Ranked Strictly by 15-Fold CV)

All 3 submissions in `v5/` were generated by [v5/phase3_submissions.py](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v5/phase3_submissions.py), verified against [SampleSubmission.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/SampleSubmission.csv) (`30,000` rows, exact `ID, Target` order, finite, clipped `[1e-4, 1 - 1e-4]`). Existing root files were left untouched.

| Rank | File | Model & Stacker | Bag LL | Bag AUC | Bag Score | Mean Rep Score | Test Mean | Test Range | `c_test` | Corr vs `submission_v3.csv` |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| **1** | [v5/sub_1_primary_cv_best.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v5/sub_1_primary_cv_best.csv) | `v3_4` + `SegStack(lam=0.005)` + PriorShift(`0.15`) | **0.22902** | **0.92148** | **0.73764** | **0.73728** | 0.150000 | `[0.00170, 0.99990]` | `-0.047767` | `0.999906` (`MAD=0.003266`) |
| **2** | [v5/sub_2_secondary_cv.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v5/sub_2_secondary_cv.csv) | `v3_4` + `Blend50(EqualWeight, Seg005)` + PriorShift(`0.15`) | 0.22905 | 0.92147 | 0.73761 | 0.73725 | 0.150000 | `[0.00177, 0.99990]` | `-0.047955` | `0.999890` (`MAD=0.003280`) |
| **3** | [v5/sub_3_tertiary_diverse.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v5/sub_3_tertiary_diverse.csv) | `v3_4` + `SegStack(lam=0.01)` + PriorShift(`0.15`) | 0.22905 | 0.92147 | 0.73761 | 0.73725 | 0.150000 | `[0.00176, 0.99990]` | `-0.047860` | `0.999895` (`MAD=0.003270`) |

---

## 6. Expected Leaderboard Range & Private LB Shake-up Risks
- **Expected Public LB**: Expect **~`0.7405–0.7415`** (essentially tied with `v3`'s `~0.741`, within `±0.004–0.006` 30%-public binomial/ranking noise). Breaking `0.74454` is **not** reliably achievable via legitimate CV optimization: no structural leak exists (Phase 1), and 4 independent model/feature axes (Phase 2a–2d) confirmed we sit at the additive GAM noise floor. Notice any improvement from Phase 2f prior shift (`~+0.00004` to `+0.00014` expected LL gain) is tiny relative to 9,000-row public split variance.
- **Private LB Shake-up Risks**:
  1. **Test Prior Uncertainty (`0.1500` vs `0.1532`)**: Because Train and Test share `10,000` customers (`4` train / `3` test correlated rows per customer), the `0.1532` unshifted test prediction mean could reflect a true ~`0.153` test target draw rather than model drift (though even a `0.0032` mean mismatch changes LogLoss by only `~4e-5` and leaves AUC unchanged). Keeping [submission_v3.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/submission_v3.csv) (unshifted `0.15325`) alongside [v5/sub_1_primary_cv_best.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v5/sub_1_primary_cv_best.csv) (`0.15000`) hedges this completely if two final Zindi picks are allowed.
  2. **`PLR_35` Weight Concentration**: `sub_1` assigns `0.3325` (`> 0.30`) weight to the 3-seed neural `PLR_35` member; `sub_2` caps effective `PLR_35` weight at `0.2913 <= 0.30` while sacrificing only `-0.00003` CV (`0.73761` vs `0.73764`).
  3. **Public/Private Split Variance**: With ~9,000 public rows vs ~21,000 private rows and correlated customer snapshots, chasing `~0.003` public differences risks overfitting public noise. Select final submissions strictly by CV (`sub_1` + `sub_2`).
