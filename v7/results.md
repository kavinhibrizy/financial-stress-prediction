# V7 Deep Learning Exploration & Final Hybrid Results

## 1. Deep Learning Architecture Screen (Strict Leak-Free Inner-Val vs `PLR_35`)
We built and benchmarked 8 distinct PyTorch neural architectures on the `15`-fold CV harness (`REPEAT_SEEDS = [42, 1042, 2042]`):

| Architecture | Scope Tested | Standalone Metrics | Stack Impact / Notes | Outcome |
|---|---|---|---|---|
| **`PLR_35_innerval`** (`PeriodicEmbeddings(35, d=12, K=32)` + 256 SiLU MLP) | R0F0 (3 seeds) | `LL=0.22159`, `Score=0.74775` (`21.1s`) | Reference fair baseline vs `v3_PLR_35` (`0.22104` / `0.74837`) | Baseline |
| **`NAM_PLR_120`** (Additive PLR over 120 feats + top-40 interaction MLP + EMA) | R0F0 (3 seeds) | `LL=0.22657`, `Score=0.74105` (`91.1s`) | Hurt `v3` R0F0 stack (`-0.00038`) | Stopped at R0F0 |
| **`FT_Transformer_48`** (2-layer Self-Attention, 48 Periodic + 5 Cat + `[CLS]` tokens) | R0F0 (3 seeds) | `LL=0.22290`, `Score=0.74599` (`947.1s`) | `+0.00002` at `w=0.15`, `~16 min/fold` CPU | Stopped at R0F0 |
| **`SeqTab_BiGRU_PLR40`** (BiGRU + Attn on 6m `log1p + active mask` fused w/ `PLR_40`) | R0 (5 folds, 3 seeds) | `R0F0=0.74553`; `R0F1..R0F4` trailed `PLR_35` | `R0F0 +0.00037` did not hold on Repeat 0 (`+0.000004`) | Stopped at Repeat 0 |
| **`ResGated_PLR_60`** (2 Residual SwiGLU blocks + linear skip + EMA) | R0 (5 folds, 3 seeds) | Repeat 0 `Score=0.73307` | Repeat 0 stack `0.73727 -> 0.73729` (`+0.000023`) | Stopped at Repeat 0 |
| **`PLRPlus40`** (`d=16` GAM skip + MLP + SWA on 100% `tr_idx`) | R0 (5 folds, 3 seeds) | Repeat 0 `Score=0.73548` | Repeat 0 stack `-0.000042` | Stopped at Repeat 0 |
| **`MultiSigma35`** (`sigma=0.03` + `sigma=0.12` PeriodicEmbeddings) | R0 (5 folds, 3 seeds) | Repeat 0 `Score=0.73586` | Repeat 0 stack `+0.000010` | Stopped at Repeat 0 |
| **`NormEMA35`** (`LayerNorm` + embedding dropout + EMA) | R0 (5 folds, 3 seeds) | Repeat 0 `Score=0.73489` | Repeat 0 stack `-0.000050` | Stopped at Repeat 0 |
| **`PLR45Reg`** (Top 45 features, `wd=3e-2`, `Dropout=0.40`, 5 seeds) | **Full 15 folds** | Bagged **`LL=0.22990`**, `AUC=0.92097`, `Score=0.73656` | Repeat 0 stack `+0.000080`; 15-fold `SegSlope+Shift` lowered `bag_LL` to `0.22892` (`Score=0.73777`) | **Accepted into `v7` Hybrid** |

## 2. Final 15-Fold Pure-DL vs Hybrid `v7` Evaluation (`SegSlope + PriorShift(0.15)`)

| Rank | Submission File | Pipeline | Bag LL | Bag AUC | Bag Score | Mean Rep Score | `vs v6_best (0.73771)` (`d ± SE`, `t`, `pos`) | Test Mean |
|---:|---|---|---:|---:|---:|---:|---|---:|
| **1** | [v7/sub_1_v7_hybrid_best.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v7/sub_1_v7_hybrid_best.csv) | `10s_v3 + PLR45_5s` + `SegSlope(0.005)` + `PriorShift` | **0.22892** | 0.92153 | **0.73777** | **0.73742** | `+0.000070 ± 0.000037` (`t=+1.89`, `2/3`) | `0.150000` |
| **2** | [v7/sub_2_v7_hybrid_alt.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v7/sub_2_v7_hybrid_alt.csv) | `10s_v3 + PLR45_5s` + `SegSlope(0.020)` + `PriorShift` | 0.22893 | **0.92155** | **0.73777** | **0.73742** | `+0.000067 ± 0.000043` (`t=+1.57`, `2/3`) | `0.150000` |
| — | `v7_Hyb(v3_raw+PLR45_5s)` | `v3_4 + PLR45_5s` + `SegSlope(0.005)` + `PriorShift` | 0.22893 | 0.92150 | 0.73774 | 0.73740 | `+0.000050 ± 0.000031` (`t=+1.58`, `2/3`) | `0.150000` |
| **3** | [v7/sub_3_v7_pure_dl.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/v7/sub_3_v7_pure_dl.csv) | `PureDL_2Net (PLR35_10s + PLR45_5s)` + `SegSlope(0.005)` + `PriorShift` | 0.22965 | 0.92110 | 0.73686 | 0.73638 | `-0.000964 ± 0.000190` (`t=-5.07`, `0/3`) | `0.150000` |
| — | `PureDL_3Net (+TabM)` | `PLR35_10s + PLR45_5s + TabM_k32` + `SegSlope(0.005)` + `PriorShift` | 0.22990 | 0.92103 | 0.73658 | 0.73612 | `-0.001219 ± 0.000168` (`t=-7.27`, `0/3`) | `0.150000` |

- **Balanced Weights in `v7/sub_1_v7_hybrid_best.csv`**: `LinLGB_30_10s = 0.2215`, `PLR_35_10s = 0.2305`, `V4_XGB1 = 0.1695`, `V4_LGB2_10s = 0.1734`, `PLR45_5s = 0.2051` (all `<= 0.231`), segment slopes `[-0.0440, +0.0127, +0.0313]`.

## 3. Honest Assessment on Reaching `0.745`
- Pure Deep Learning (`0.73686` CV) still lags the Hybrid DL + Tree ensemble (`0.73777` CV) by **`-0.00091`**, because linear-tree/depth-1 boosted trees (`LinLGB_30`, `V4_XGB1`, `V4_LGB2`) add orthogonal boundary calibration that no neural architecture replicated alone.
- Across `v3` (`0.73750`) -> `v5` (`0.73764`, Public LB `0.74139`) -> `v6` (`0.73771`) -> `v7` (`0.73777`), every incremental gain came from calibration/ensembling (`SegSlope` + `PriorShift` + `PLR45_5s` + `10-seed` bagging). Pushing Public LB cleanly to `0.745` from `0.7414` (`+0.0036`) without an external leak is beyond the ~`0.2289` LogLoss ceiling of this dataset.
