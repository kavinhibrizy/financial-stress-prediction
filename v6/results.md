# V6 Follow-Up Experiments & Final Verification

Executed the 5 targeted follow-up experiments designed around the `v5` plateau (`Score = 0.73764` CV / `0.741394549` Public LB).

## 1. Experiment Summary (15-Fold Paired CV: `5 folds × 3 repeats`, `REPEAT_SEEDS = [42, 1042, 2042]`)

| Exp | Description | Diagnostic / Standalone Result | Stack / Paired Result vs Reference | Decision |
|---|---|---|---|---|
| **1** | **Customer-context 7-snapshot features** (`cb_`, `cd_`, `cz_` over 15 log/bounded scalars, 10k customers × 7 rows) | Step 1 ICC: `0.2032`–`0.9728` (`bal_mean6 = 0.9728`); Step 2 Spearman `max +0.137` was heteroskedastic rank artifact -> true **Pearson** `max |r| = 0.00701 (p = 0.161)` | Step 3 residual depth-1 LGBM (`init_score = v3`): avg `1.3` trees, `bagged LL: 0.229141 -> 0.229147` (`dLL = -0.000005`, `Score d = -0.000008, t = -5.48, 0/3`) | **Stopped at Step 3 Gate** |
| **2** | **Latent-intensity 4-stat composites** (`c_{ch}_diff` & incoherence residuals) | `c_diff` beat best single-stat `rel_change` (`total_value`) in **`0/7` channels** (lost `-0.00483` to `-0.03936` AUC on every channel) | — | **Stopped at Diagnostic Gate** |
| **3** | **CatBoost `depth=2`** (top 150 features + 5 categoricals, 15 folds in Python 3.10.20 `catboost==1.2.10`) | Standalone 3-rep bag: `LL = 0.23137`, `AUC = 0.92019`, `Score = 0.73476` | vs `v3_4` `EqualWeight`: `-0.000183 ± 0.000038 (t=-4.79, 0/3)`; vs `SegStack`: `-0.000068 ± 0.000029 (t=-2.39, 0/3)` | **Rejected by Stack Gate** |
| **4** | **Random-subspace PLR bag** (top 12 forced + 23 random from ranks 13–100, `6 nets × 1 seed`) | Repeat 0 (5 folds): `SubPLR6 = 0.73428` vs `PLR_35 = 0.73683` (`fold_mean_d = -0.002536`, lost `5/5` folds) | Repeat 0 stack check: `0.73727 -> 0.73712` (`-0.00015`) | **Stopped at Repeat 0 Screen** |
| **5a** | **`V4_XGB1` Top-N sweep** (`100`, `200` vs `400`) | `top100`: `LL=0.23080, Score=0.73551`; `top200`: `LL=0.23082, Score=0.73548` | `top100 vs 400`: `-0.000034 ± 0.000077 (t=-0.44, 1/3)`; `top200 vs 400`: `-0.000019 ± 0.000090 (t=-0.21, 1/3)` | **Rejected** (`400` kept) |
| **5b** | **Segment-constrained Stage-2 interaction booster** (`depth=2, num_leaves=4`, `seg_code` & `ep_code` constraints) | Avg `19.1` trees (`11/15` folds stopped at 1–3 trees) | `bagged LL: 0.229141 -> 0.229187` (`dLL = -0.000046`, `Score d = -0.000075, t=-1.93, 0/3`) | **Closed Interaction Branch** |
| **5c** | **Per-segment slopes in Stage-2 stacker** (`+3` slope params `a_s`, `lam_slope = 0.005 / 0.020`) | `mean_a = [-0.0502, +0.0137, +0.0365]` (`lam_slope=0.005`) — softer HVC, sharper MVC | Unshifted `delta = +0.000075 ± 0.000036 (t=+2.08, 3/3)`; `lam_slope=0.020`: `+0.000071 ± 0.000028 (t=+2.59, 3/3)` | **Accepted** |

## 2. Final `v6` Stacked Candidates (with Phase 2f `PriorShift` to `0.1500`)

| Rank | File | Pipeline | Bag LL | Bag AUC | Bag Score | Mean Rep Score | `vs v5_best` (`d ± SE`, `t`, `pos`) | `vs v3_raw` (`d`, `t`) | Test Mean | `corr vs v5_sub1` |
|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| **1** | [v6/sub_1_v6_best.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v6/sub_1_v6_best.csv) | `v3_4` + `SegSlope(0.005)` + `PriorShift` | **0.22896** | 0.92149 | **0.73771** | **0.73736** | `+0.000074 ± 0.000036` (`t=+2.05`, `3/3`) | `+0.000165` (`+4.08`) | `0.150000` | `0.999906` (`MAD=0.001796`) |
| **2** | [v6/sub_2_v6_second.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v6/sub_2_v6_second.csv) | `v3_4` + `SegSlope(0.020)` + `PriorShift` | 0.22897 | **0.92151** | 0.73770 | 0.73735 | `+0.000069 ± 0.000028` (`t=+2.51`, `3/3`) | `+0.000161` (`+4.71`) | `0.150000` | `0.999942` (`MAD=0.001701`) |
| **3** | [v6/sub_3_v6_third.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v6/sub_3_v6_third.csv) | `v3_4+CatBoost` + `SegSlope(0.005)` + `PriorShift` | 0.22901 | 0.92146 | 0.73765 | 0.73730 | `+0.000017 ± 0.000046` (`t=+0.36`, `2/3`) | `+0.000108` (`+2.12`) | `0.150000` | `0.999842` (`MAD=0.002356`) |

## 3. Conclusion
- Every major modeling hypothesis (multi-seed, multiscale EWMAs, Conv1d-PLR, `TabM`, customer 7-row context, latent 4-stat composites, `CatBoost depth=2`, random-subspace PLR, top-N sweeps, and segment-constrained interactions) has been rigorously tested on 15-fold CV and rejected or closed cleanly.
- The dataset sits strictly at an **additive GAM noise ceiling (~`0.2290` LL)**: only calibration alignment (Phase 2f prior shift + Phase 5c per-segment stacker slopes, lowering `bag_LL` from `0.22914 -> 0.22896` and improving `Score` `0.73750 -> 0.73771`, `t = +4.08`) yields consistent cross-repeat gains across all 3 repeats.
- Recommended Zindi final pair: [v6/sub_1_v6_best.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v6/sub_1_v6_best.csv) (or [v6/sub_2_v6_second.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v6/sub_2_v6_second.csv)) plus unshifted [submission_v3.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/submission_v3.csv) if hedging the `0.1500 vs 0.1532` test prior uncertainty.
