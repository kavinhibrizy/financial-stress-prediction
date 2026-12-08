# Phase 0: Workspace Audit & v3 Reproduction

## 1. Environment & Hardware
- CPU logical cores: `20`
- PyTorch: `2.15.0+cpu` (`CUDA: False`)
- Installed open-source stack: `lightgbm==4.7.0`, `xgboost==3.4.1`, `scikit-learn==1.9.1`, `interpret==0.7.8`, `torch==2.15.0+cpu`, `rtdl-num-embeddings==0.0.12`.

## 2. Existing Artifacts Audited
- [StarterNotebook.ipynb](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/StarterNotebook.ipynb): Original baseline (`LogReg balanced`, 5-fold CV `LL=0.59746`, `AUC=0.75536`, `Score=0.29967`).
- [ImprovedLiquidityStress.ipynb](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/ImprovedLiquidityStress.ipynb): v2 (`10-fold CV`, `LL=0.22975`, `AUC=0.92101`).
- [ImprovedLiquidityStress_v3.ipynb](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/ImprovedLiquidityStress_v3.ipynb): Current best v3 (`5-fold x 3 repeats`, `LinLGB_30`, `PLR_35`, `V4_XGB1`, `V4_LGB2` + constrained segment stacker, `3-rep bag LL=0.229128`, `AUC=0.921430`, `Score=0.737519`), with [submission_v3.csv](file:///c:/Users/KAVIN/Documents/Coding/Financial%20Stress/submission_v3.csv).
- Cached 15-fold OOF and test arrays located in `scratch/stage3_cache.npz` (exact split seeds `[42, 1042, 2042]`).

## 3. CV Harness & Reproduction Gate
- Split definitions: `StratifiedKFold(n_splits=5, shuffle=True, random_state=rseed)` for `rseed in [42, 1042, 2042]`.
- Cached logits exported to `v5/cache/v3_{model}_oof_logits.npy` `(3, 40000)` and `v5/cache/v3_{model}_test_logits.npy` `(3, 30000)`.
- **v3 Reproduction Result (3-rep bag)**:
  - `v3 Constrained SegStack (lam=0.005)`: `LL = 0.22914`, `AUC = 0.92141`, **`Score = 0.73750`** (target `0.73752`, abs diff `0.000023 <= 0.0003` -> **PASS**).
  - `EqualWeight Logit`: `LL = 0.22921`, `AUC = 0.92138`, `Score = 0.73742`.
  - Live `v5/src/features_v4.py` Fold-0 `V4_XGB1` parity: `live = 0.74518` vs `cached = 0.74491` (`diff = 0.000265`).
  - `submission_v3.csv` max abs diff vs fresh stacker on cached logits: `0.026622`.
  - Paired 15-fold test (`v3_SegStack` vs `V1_ref`): `delta = +0.00264 ± 0.00018`, `t = +14.65`, `pos_repeats = 3/3`.
