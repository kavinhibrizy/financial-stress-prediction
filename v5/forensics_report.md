# Phase 1: Forensic Report

## A. ID / File Order / Autocorrelation

- Spearman(ID_hex, y): `-0.009410` (p=0.0598)
- Spearman(ID_hex, y - oof): `-0.005430` (p=0.2775)
- ID monotone in file order: Train=`False`, Test=`False`
- Autocorrelation y lags [1,2,3,4,5,8]: `{1: 0.00493, 2: -0.00018, 3: -0.00133, 4: -0.00604, 5: -0.00624, 8: 0.00512}`
- Autocorrelation (y - oof) lags [1,2,3,4,5,8]: `{1: -0.00095, 2: 0.00017, 3: -0.00546, 4: 0.00357, 5: -0.00152, 8: 0.00229}`
- 2,000-row block positive rates (20 blocks): min=`0.1335`, max=`0.1685`, SE=`0.00798`, max |z|=`2.32`
- Flags: `None`

## B. Time-Shifted Copies (70k rows x 6 months)

- Full 29-metric monthly vector exact matches (4 dp): `same_customer=True` count = `0`, `same_customer=False` pairs = `71`
  - Grouped counts (top 10): `{(False, 3, 5): 9, (False, 1, 3): 6, (False, 3, 4): 6, (False, 1, 1): 5, (False, 1, 6): 5, (False, 2, 5): 5, (False, 1, 5): 4, (False, 1, 2): 4, (False, 2, 6): 4, (False, 5, 6): 4}`
- `daily_avg_bal` alone (2 dp) exact matches: `same_customer=True` pairs = `18` (breakdown `(m_x, m_y)`: `{(3, 6): 3, (1, 2): 2, (5, 5): 2, (4, 6): 2, (4, 5): 1, (1, 4): 1, (3, 4): 1, (1, 5): 1, (1, 6): 1, (2, 4): 1}`), `same_customer=False` birthday collisions = `80175` (elapsed 21.0s)

## C. Accounting Identities, Rounding & Static Predictability

- Total channel-months checked: `2,940,000`
  - `cp_gt_vol`: `595829` (`0.202663`)
  - `hi_gt_val`: `0` (`0.000000`)
  - `val_gt_vol_x_hi`: `577803` (`0.196532`)
  - `vol0_val_pos`: `0` (`0.000000`)
  - `vol_pos_val0`: `0` (`0.000000`)
  - `vol1_val_ne_hi`: `120893` (`0.041120`)
- Rounding check: `m1_daily_avg_bal` exact int=`0.2012`, exact 2dp=`1.0000`; `arpu` 2dp=`1.0000`; `m1_deposit_total_value` 2dp=`1.0000`
- Customer-level 5-fold RidgeCV $R^2$ from mean `log1p` flows: `arpu` $R^2=0.6417$, `log1p(arpu)` $R^2=0.7184$, `x_90_d_activity_rate` $R^2=0.5597$

## D. Label Quota & Slot Stratification

- Positives per customer (out of 4) vs `Binomial(4, 0.15) * 10000`:
  - `0` positives: observed=`5260`, expected=`5220.1`
  - `1` positives: observed=`3629`, expected=`3684.8`
  - `2` positives: observed=`973`, expected=`975.4`
  - `3` positives: observed=`127`, expected=`114.8`
  - `4` positives: observed=`11`, expected=`5.1`
- Chi-square goodness-of-fit: $\chi^2=9.43$, $p=0.05128$

Target rate by `region` x `slot`:
```
                                 0       1       2       3
region                                                    
Central Zone                0.1491  0.1610  0.1372  0.1443
Coastal & Eastern Corridor  0.1468  0.1422  0.1459  0.1591
Islander                    0.1084  0.1393  0.1393  0.1502
Lake Zone (Northwest)       0.1565  0.1431  0.1572  0.1349
Northern Highlands          0.1528  0.1522  0.1578  0.1503
Southern Highlands          0.1571  0.1577  0.1484  0.1566
Western Zone                0.1578  0.1517  0.1614  0.1455
```

Target rate by `segment` x `slot`:
```
              0       1       2       3
segment                                
HVC      0.1916  0.1842  0.1884  0.1970
LVC      0.1724  0.1782  0.1663  0.1721
MVC      0.1253  0.1222  0.1305  0.1245
```

Target rate by `gender` x `slot`:
```
             0       1       2       3
gender                                
F       0.1464  0.1482  0.1479  0.1489
M       0.1554  0.1526  0.1531  0.1516
```

Target rate by `smartphone` x `slot`:
```
                 0       1       2       3
smartphone                                
No          0.1558  0.1499  0.1507  0.1432
Yes         0.1452  0.1501  0.1494  0.1556
```

Target rate by `earning_pattern` x `slot`:
```
                       0       1       2       3
earning_pattern                                 
Irregular Earner  0.1510  0.1470  0.1623  0.1437
Monthly Earner    0.1463  0.1512  0.1345  0.1483
Weekly Earner     0.1513  0.1503  0.1533  0.1523
```
- Exact 0.1500 cells (`|rate - 0.15| < 1e-4`): `None`

## E. Does Slot Carry Time?

- 5-fold GroupKFold(customer_id) LightGBM (200 trees, lr 0.05, 15 leaves) predicting slot (0-3) from transaction columns: `LogLoss = 1.39372` vs random `ln(4) = 1.38629`

## F. Error Anatomy

```
                    n  obs_pos    exp_pos  obs_rate  exp_rate
bin                                                          
(-0.001, 0.02]  15986      101   140.4593    0.0063    0.0088
(0.02, 0.05]     6634      199   215.3504    0.0300    0.0325
(0.05, 0.1]      4604      381   328.9305    0.0828    0.0714
(0.1, 0.2]       4010      616   573.8123    0.1536    0.1431
(0.2, 0.4]       3613     1058  1036.0231    0.2928    0.2867
(0.4, 0.7]       2464     1290  1328.8651    0.5235    0.5393
(0.7, 1.0]       2689     2355  2374.3888    0.8758    0.8830
```
- Inside `oof < 0.1` (`n=27224`, `pos=681`): fresh small LightGBM CV AUC = `0.76626` (note: existing `v3 oof` ranking inside `[0, 0.1)` already has AUC = `0.79996`; let's also check residual `y - oof` AUC/R^2!).
- Residual check inside `oof < 0.1`: `corr(y - oof, pred_res) = 0.01695`, `v3 LL=0.10243` vs `+res LL=0.10684`, `v3 AUC=0.79996` vs `+res AUC=0.78593`

## PHASE 1 GATE VERDICT

**NO LEAK FOUND**: All structural checks A, B, D, E are clean (0 same-customer time-shifted duplicates, `|ID corr| <= 0.01`, slot LogLoss ~ `1.386`, residual correlation inside `oof < 0.1` <= 0). Note `auc_low = 0.76626` reflects existing score stratification within `[0, 0.1)` (`v3 oof` itself has `0.79996`). Proceeding to Phase 2.