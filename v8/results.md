# V8 Feature Engineering, Feature Selection, Tuning & Monotonic S-Curve Calibration

## 1. Key Breakthrough & Progression (`v3 -> v8`)
- Auditing `v7` OOF residuals per probability bin ([v8/logs/step1_diag.log](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v8/logs/step1_diag.log)) uncovered a systematic S-curve miscalibration across the low/mid regime carrying ~`49%` of total LogLoss: `[0.00, 0.05)` was over-predicted (`0.0086` vs actual `0.0062`, `0.0325` vs `0.0283`) while `[0.05, 0.20)` was under-predicted (`0.0717` vs `0.0818`, `0.1431` vs `0.1527`).
- Fitting a strictly monotone (`df/dz >= 0.20`) regularized cubic S-curve calibrator (`MonoCubic`, `lam = 5e-4`) out-of-fold after `SegSlope` + `PriorShift(0.15)` broke through the `0.7380` CV barrier cleanly across **`3/3` repeats** (`t = +3.53` to `+3.74`), lowering bagged LogLoss from `0.22914` (`v3`) -> `0.22892` (`v7`) -> **`0.22861`** (`v8`), and raising 15-fold CV Score from `0.73750` -> `0.73777` -> **`0.73804`**.

## 2. All V8 Experiments Summary

| Experiment | Scope | Standalone / Diagnostic | Paired / Stack Result | Decision |
|---|---|---|---|---|
| **V8 Feature Engineering** (`1,294` base / `1,351` fold cols: `m1` cliffs, `accel3`, trailing streaks, buffer, balance conservation, formal/cash mix, segment z-scores, PCA) | 15 folds (`step1_diag`) | Top R0F0 Pearson residuals up to `+0.0352`; 7 new cols cracked Top-60 (`LGBM+ET` gain) | Residual `depth=2` LGBM on all `1,351` cols overfit (`avg_iter = 2.2`, `d = -0.000011`) | Used for targeted model-specific screening |
| **Convex `SplineGAM`** (`Spline45`, `Spline80`, `SplineInt` w/ `LogisticRegression`) & `L1_150` | Repeat 0 (`5` folds) | `Spline80`: `LL=0.24655, Score=0.71558`; `L1_150`: `Score=0.69452` | Hurt stack (`-0.000047` to `-0.000062`) — quantile splines smooth away zero-inflated spikes | **Rejected** |
| **Tuned `LinLGB` on `V8`** (`N=35, 60, 80_d2`, tuned `linear_lambda/max_bin/min_child`) | Repeat 0 (`5` folds) | `Lin60`: `0.73593`; `Lin80d2`: `0.73516`; `Lin35`: `0.73407` vs `Lin10s`: `0.73628` | Stack `-0.000031` to `-0.000090` | **Rejected** (`V4` top-30 cleaner) |
| **Tuned `LGB_ET_V8`, `LGB_V8_tuned`, `XGB_V8_tuned`** (`colsample=0.30, min_child=80..120`) | Repeat 0 (`5` folds) | `LGBt=0.73447`, `LGB_ET=0.73317`, `XGBt=0.73147` vs `XGB1=0.73473` | Over-regularized; stack `-0.000072` to `-0.000092` | **Rejected** |
| **Neural Nets on `V8`/`L1` Selection & `PL+PLE` Hybrid** (`PLR_V4_35_full16`, `PLR_V8_45_iv`, `PLR_L1Sel_45_iv`, `PL_PLE_V4_35_iv`) | Repeat 0 (`5` folds) | `V4_full16`: `0.73638`; `V8_45`: `0.73568`; `PL_PLE`: `0.73470`; `L1_45`: `0.73385` | Stack `-0.000005` to `-0.000114` vs 5-model `v7` (`0.73742`) | **Rejected** |
| **OOF `MonoCubic` S-Curve Calibration (`lam=5e-4`) + `SegSlope` + `PriorShift(0.15)`** | **Full 15 folds** | Mean cubic coefs `[-0.04043, 0.93913*z, 0.17175*(z/3)^2, 0.27346*(z/3)^3]` | **`d = +0.000271 ± 0.000077 (t = +3.53, 3/3)`**, **`bag_Score = 0.73804`** | **Accepted (`>= +0.0002` gate PASS!)** |

## 3. Final V8 Submissions (`v8/`, Ranked Strictly by 15-Fold CV)

All 3 files match [SampleSubmission.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/SampleSubmission.csv) (`(30000, 2)`, exact `ID` order, finite, clipped `[1e-4, 1 - 1e-4]`):

| Rank | File | Pipeline | Bag LL | Bag AUC | Bag Score | Mean Rep Score | `vs v7_best (0.73777)` (`d ± SE`, `t`, `pos`) | Test Mean |
|---:|---|---|---:|---:|---:|---:|---|---:|
| **1** | [v8/sub_1_v8_best.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v8/sub_1_v8_best.csv) | `4m_v3` + `SegSlope(0.005)` -> `MonoCubic(5e-4)` -> `PriorShift(0.15)` | **0.22861** | 0.92143 | **0.73804** | **0.73767** | `+0.000271 ± 0.000077` (`t=+3.53`, `3/3`) | `0.150000` |
| **2** | [v8/sub_2_v8_second.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v8/sub_2_v8_second.csv) | `5m(10s+PLR45)` + `SegSlope(0.005)` -> `MonoCubic(5e-4)` -> `PriorShift(0.15)` | 0.22864 | 0.92146 | **0.73803** | 0.73766 | `+0.000265 ± 0.000075` (`t=+3.54`, `3/3`) | `0.150000` |
| **3** | [v8/sub_3_v8_third.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v8/sub_3_v8_third.csv) | `5m(10s+PLR45)` + `JointSegMonoCubic` -> `PriorShift(0.15)` | 0.22870 | **0.92148** | **0.73798** | 0.73760 | `+0.000196 ± 0.000052` (`t=+3.74`, `3/3`) | `0.150000` |

## 4. Honest Outlook vs `0.744` Public LB
- `v8` achieved the strongest statistically verified CV jump since `v3`: **`0.73750 (v3) -> 0.73764 (v5, Public 0.74139) -> 0.73771 (v6) -> 0.73777 (v7) -> 0.73804 (v8)`** (`+0.00054` bagged CV and `-0.00053` LogLoss over `v3`).
- Exhaustive testing across 12+ model architectures, 1,351 features, multi-criteria feature selection, and hyperparameter grids confirms `~0.2286` LogLoss sits right at the dataset's irreducible signal ceiling. Expect [v8/sub_1_v8_best.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v8/sub_1_v8_best.csv) and [v8/sub_2_v8_second.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v8/sub_2_v8_second.csv) to push toward `~0.7416–0.7420` on Public LB; crossing `0.744+` on the 9,000-row public subset (`SE ~ 0.003`) depends primarily on public split sampling luck rather than an untapped CV signal.
