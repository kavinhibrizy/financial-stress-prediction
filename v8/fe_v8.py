"""V8 Domain Feature Engineering:
Builds upon build_features_v4 and adds previously missing temporal cliff, acceleration,
consecutive streak, worst-month liquidity, unobserved balance conservation,
channel reliance, activity consistency, and segment-relative features.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from features_v4 import (
    CHANNELS,
    INFLOW_CH,
    MONTHS_OLD_TO_NEW,
    OUTFLOW_CH,
    add_fold_scale_log_ratios,
    build_features_v4,
    rel_change,
)


def _signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def _trailing_streak(cond_oldest_to_newest: np.ndarray) -> np.ndarray:
    """Count consecutive True steps ending at m1 (column index -1)."""
    n, m = cond_oldest_to_newest.shape
    out = np.zeros(n, dtype=np.float32)
    active = np.ones(n, dtype=bool)
    for col in range(m - 1, -1, -1):
        c = cond_oldest_to_newest[:, col]
        active &= c
        out += active.astype(np.float32)
    return out


def build_features_v8_base(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Return V4 features + new V8 temporal cliffs, streaks, conservation, and cross-channel features."""
    v4 = build_features_v4(df_raw)
    eps = 10.0
    n = len(df_raw)
    new = {}

    # Reconstruct monthly matrices oldest (m6=0) -> newest (m1=5)
    bal = np.stack([df_raw[f"{m}_daily_avg_bal"].to_numpy(dtype=np.float64) for m in MONTHS_OLD_TO_NEW], axis=1)
    inf = sum(
        np.stack([df_raw[f"{m}_{ch}_total_value"].to_numpy(dtype=np.float64) for m in MONTHS_OLD_TO_NEW], axis=1)
        for ch in INFLOW_CH
    )
    outf = sum(
        np.stack([df_raw[f"{m}_{ch}_total_value"].to_numpy(dtype=np.float64) for m in MONTHS_OLD_TO_NEW], axis=1)
        for ch in OUTFLOW_CH
    )
    net = inf - outf
    inf_vol = sum(
        np.stack([df_raw[f"{m}_{ch}_volume"].to_numpy(dtype=np.float64) for m in MONTHS_OLD_TO_NEW], axis=1)
        for ch in INFLOW_CH
    )
    outf_vol = sum(
        np.stack([df_raw[f"{m}_{ch}_volume"].to_numpy(dtype=np.float64) for m in MONTHS_OLD_TO_NEW], axis=1)
        for ch in OUTFLOW_CH
    )
    tot_vol = inf_vol + outf_vol

    ch_val = {
        ch: np.stack([df_raw[f"{m}_{ch}_total_value"].to_numpy(dtype=np.float64) for m in MONTHS_OLD_TO_NEW], axis=1)
        for ch, _ in CHANNELS
    }
    ch_vol = {
        ch: np.stack([df_raw[f"{m}_{ch}_volume"].to_numpy(dtype=np.float64) for m in MONTHS_OLD_TO_NEW], axis=1)
        for ch, _ in CHANNELS
    }
    ch_cp = {
        ch: np.stack([df_raw[f"{m}_{ch}_{cp}"].to_numpy(dtype=np.float64) for m in MONTHS_OLD_TO_NEW], axis=1)
        for ch, cp in CHANNELS
    }

    arpu = np.maximum(df_raw["arpu"].to_numpy(dtype=np.float64), 1.0)
    act_rate = df_raw["x_90_d_activity_rate"].to_numpy(dtype=np.float64)

    # 1. Immediate m1 levels, m1-vs-m2 cliffs, m1-vs-m23, quadratic acceleration
    core_arrays = {
        "bal": (bal, 10.0),
        "inflow": (inf, 10.0),
        "outflow": (outf, 10.0),
        "net": (net, 10.0),
        "tot_vol": (tot_vol, 0.5),
        "withdraw_val": (ch_val["withdraw"], 10.0),
        "deposit_val": (ch_val["deposit"], 10.0),
        "received_val": (ch_val["received"], 10.0),
        "paybill_val": (ch_val["paybill"], 10.0),
        "merchantpay_val": (ch_val["merchantpay"], 10.0),
        "mm_send_val": (ch_val["mm_send"], 10.0),
        "bank_val": (ch_val["transfer_from_bank"], 10.0),
    }
    for nm, (arr, ceps) in core_arrays.items():
        m1, m2, m3 = arr[:, 5], arr[:, 4], arr[:, 3]
        m23 = arr[:, 3:5].mean(axis=1)
        m46 = arr[:, :3].mean(axis=1)
        mean6 = arr.mean(axis=1)
        std6 = arr.std(axis=1)

        new[f"v8_{nm}_m1"] = m1
        new[f"v8_{nm}_m2"] = m2
        new[f"v8_{nm}_rc_m1_m2"] = rel_change(m1, m2, eps=ceps)
        new[f"v8_{nm}_rc_m1_m23"] = rel_change(m1, m23, eps=ceps)
        new[f"v8_{nm}_rc_m1_past3"] = rel_change(m1, m46, eps=ceps)
        new[f"v8_{nm}_rc_m1_mean6"] = rel_change(m1, mean6, eps=ceps)
        # Curvature / acceleration: m1 - 2*m2 + m3 normalized by scale
        new[f"v8_{nm}_accel3"] = (m1 - 2.0 * m2 + m3) / (np.abs(mean6) + ceps)
        new[f"v8_{nm}_z_m1"] = (m1 - mean6) / (std6 + ceps)
        # Within-row 6-month percentile rank of m1 (0..1)
        new[f"v8_{nm}_rank_m1"] = (arr <= m1[:, None]).mean(axis=1)
        # Trough / peak recency (0=m6 .. 5=m1)
        new[f"v8_{nm}_argmin_idx"] = np.argmin(arr, axis=1).astype(np.float64)
        new[f"v8_{nm}_argmax_idx"] = np.argmax(arr, axis=1).astype(np.float64)

    # 2. Trailing zero/negative/drop streaks ending at m1
    new["v8_streak_neg_net"] = _trailing_streak(net < 0)
    new["v8_streak_bal_drop"] = _trailing_streak(np.diff(bal, axis=1) < 0)
    new["v8_streak_zero_inflow"] = _trailing_streak(inf <= 0)
    new["v8_streak_zero_deposit"] = _trailing_streak(ch_val["deposit"] <= 0)
    new["v8_streak_zero_received"] = _trailing_streak(ch_val["received"] <= 0)
    new["v8_streak_zero_bank"] = _trailing_streak(ch_val["transfer_from_bank"] <= 0)
    new["v8_streak_zero_bal"] = _trailing_streak(bal <= 1.0)
    new["v8_m1_bal_is_zero"] = (bal[:, 5] <= 1.0).astype(np.float64)
    new["v8_m1_inflow_is_zero"] = (inf[:, 5] <= 0.0).astype(np.float64)
    new["v8_m1_bal_lt_half_past3"] = (bal[:, 5] < 0.5 * bal[:, :3].mean(axis=1)).astype(np.float64)

    # 3. Monthly liquidity coverage & worst-month shock
    runway_m = bal / (outf + 10.0)
    new["v8_runway_m1"] = runway_m[:, 5]
    new["v8_runway_m2"] = runway_m[:, 4]
    new["v8_runway_rc_m1_m2"] = rel_change(runway_m[:, 5], runway_m[:, 4], eps=0.05)
    new["v8_runway_min_rec3"] = runway_m[:, 3:].min(axis=1)
    new["v8_runway_min_all6"] = runway_m.min(axis=1)
    new["v8_runway_rc_min_rec3_past3"] = rel_change(runway_m[:, 3:].min(axis=1), runway_m[:, :3].min(axis=1), eps=0.05)

    # Post-flow buffer: bal + net_flow
    buffer_m = bal + net
    new["v8_buffer_m1"] = buffer_m[:, 5]
    new["v8_buffer_min_rec3"] = buffer_m[:, 3:].min(axis=1)
    new["v8_neg_buffer_cnt_rec3"] = (buffer_m[:, 3:] < 0).sum(axis=1).astype(np.float64)
    new["v8_neg_buffer_cnt_all6"] = (buffer_m < 0).sum(axis=1).astype(np.float64)

    # Balance conservation discrepancy: bal_{t} - bal_{t-1} - net_t (t=1..5)
    disc_m = np.diff(bal, axis=1) - net[:, 1:]
    new["v8_bal_disc_m1"] = disc_m[:, 4]
    new["v8_bal_disc_rec3"] = disc_m[:, 2:].mean(axis=1)
    new["v8_bal_disc_past2"] = disc_m[:, :2].mean(axis=1)
    new["v8_bal_disc_to_arpu"] = disc_m[:, 2:].mean(axis=1) / arpu

    # 4. Cross-channel mix, cash drain, ARPU & 90d activity consistency
    rec3_inf_sum = inf[:, 3:].sum(axis=1)
    rec3_outf_sum = outf[:, 3:].sum(axis=1)
    past3_inf_sum = inf[:, :3].sum(axis=1)
    past3_outf_sum = outf[:, :3].sum(axis=1)

    formal_rec3 = ch_val["transfer_from_bank"][:, 3:].sum(axis=1) + ch_val["deposit"][:, 3:].sum(axis=1)
    formal_past3 = ch_val["transfer_from_bank"][:, :3].sum(axis=1) + ch_val["deposit"][:, :3].sum(axis=1)
    new["v8_formal_share_rec3"] = formal_rec3 / (rec3_inf_sum + 10.0)
    new["v8_formal_share_shift"] = new["v8_formal_share_rec3"] - formal_past3 / (past3_inf_sum + 10.0)
    new["v8_cash_drain_rec3"] = ch_val["withdraw"][:, 3:].sum(axis=1) / (rec3_inf_sum + 10.0)
    new["v8_cash_drain_past3"] = ch_val["withdraw"][:, :3].sum(axis=1) / (past3_inf_sum + 10.0)
    new["v8_cash_drain_shift"] = new["v8_cash_drain_rec3"] - new["v8_cash_drain_past3"]

    # Active channel count per month
    act_ch_m = sum((ch_vol[ch] > 0).astype(np.float64) for ch, _ in CHANNELS)
    new["v8_act_ch_m1"] = act_ch_m[:, 5]
    new["v8_act_ch_rec3_mean"] = act_ch_m[:, 3:].mean(axis=1)
    new["v8_act_ch_past3_mean"] = act_ch_m[:, :3].mean(axis=1)
    new["v8_act_ch_diff"] = new["v8_act_ch_rec3_mean"] - new["v8_act_ch_past3_mean"]

    # Monthly activity count vs x_90_d_activity_rate
    active_months_rec3 = (tot_vol[:, 3:] > 0).sum(axis=1).astype(np.float64)
    new["v8_act_months_rec3"] = active_months_rec3
    new["v8_vol_per_act_rate"] = tot_vol[:, 3:].mean(axis=1) / (act_rate + 0.02)
    new["v8_outflow_per_act_rate"] = outf[:, 3:].mean(axis=1) / (act_rate + 0.02)
    new["v8_bal_per_act_rate"] = bal[:, 3:].mean(axis=1) / (act_rate + 0.02)
    new["v8_m1_bal_to_arpu"] = bal[:, 5] / arpu
    new["v8_m1_inflow_to_arpu"] = inf[:, 5] / arpu
    new["v8_m1_outflow_to_arpu"] = outf[:, 5] / arpu
    new["v8_m1_net_to_arpu"] = net[:, 5] / arpu

    # Counterparties inflow vs outflow balance
    cp_in_rec3 = sum(ch_cp[ch][:, 3:].sum(axis=1) for ch in INFLOW_CH)
    cp_out_rec3 = sum(ch_cp[ch][:, 3:].sum(axis=1) for ch in OUTFLOW_CH)
    cp_in_past3 = sum(ch_cp[ch][:, :3].sum(axis=1) for ch in INFLOW_CH)
    cp_out_past3 = sum(ch_cp[ch][:, :3].sum(axis=1) for ch in OUTFLOW_CH)
    new["v8_cp_in_out_ratio_rec3"] = (cp_in_rec3 + 1.0) / (cp_out_rec3 + 1.0)
    new["v8_cp_in_out_ratio_shift"] = new["v8_cp_in_out_ratio_rec3"] - (cp_in_past3 + 1.0) / (cp_out_past3 + 1.0)

    # Monthly zero-fraction & stability across 6m (how erratic are flows)
    new["v8_inflow_zero_cnt6"] = (inf <= 0).sum(axis=1).astype(np.float64)
    new["v8_inflow_zero_cnt3"] = (inf[:, 3:] <= 0).sum(axis=1).astype(np.float64)
    new["v8_bal_iqr6"] = np.percentile(bal, 75, axis=1) - np.percentile(bal, 25, axis=1)

    v8_df = pd.DataFrame(new, index=v4.index)
    return pd.concat([v4, v8_df], axis=1)


def add_fold_v8_features(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame | None = None,
):
    """Add fold-safe v4 scale log ratios + v8 m1/m2 log ratios + segment/ep relative diffs + PCA features."""
    X_tr_o, X_va_o, *maybe_te = add_fold_scale_log_ratios(X_tr, X_va, X_te)
    X_te_o = maybe_te[0] if maybe_te else None

    tr_ext, va_ext, te_ext = {}, {}, {}

    # 1. Immediate m1 vs m2 and m1 vs past3 scale-normalized log-ratios
    m1_pairs = [
        ("v8_bal", "v8_bal_m1", "v8_bal_m2", "bal_past3_mean"),
        ("v8_inflow", "v8_inflow_m1", "v8_inflow_m2", "inflow_past3_mean"),
        ("v8_outflow", "v8_outflow_m1", "v8_outflow_m2", "outflow_past3_mean"),
        ("v8_withdraw", "v8_withdraw_val_m1", "v8_withdraw_val_m2", "withdraw_val_past3_mean"),
        ("v8_deposit", "v8_deposit_val_m1", "v8_deposit_val_m2", "deposit_val_past3_mean"),
        ("v8_received", "v8_received_val_m1", "v8_received_val_m2", "received_val_past3_mean"),
    ]
    dfs = [(X_tr_o, tr_ext), (X_va_o, va_ext)] + ([(X_te_o, te_ext)] if X_te_o is not None else [])
    for nm, c1, c2, cp3 in m1_pairs:
        pos = np.concatenate([X_tr_o[c1].values, X_tr_o[c2].values, X_tr_o[cp3].values])
        pos = pos[pos > 0]
        s = max(float(np.percentile(pos, 5)) if len(pos) > 0 else 1.0, 1e-3)
        for df_src, d_out in dfs:
            l1 = np.log1p(np.maximum(df_src[c1].values, 0.0) / s)
            l2 = np.log1p(np.maximum(df_src[c2].values, 0.0) / s)
            lp = np.log1p(np.maximum(df_src[cp3].values, 0.0) / s)
            d_out[f"{nm}_log_m1_vs_m2"] = l1 - l2
            d_out[f"{nm}_log_m1_vs_past3"] = l1 - lp
            d_out[f"{nm}_log_m1"] = l1

    # 2. Segment-relative deviations for core stress indicators (fit strictly on X_tr)
    rel_cols = [
        "bal_log_level_r3",
        "inflow_log_level_r3",
        "outflow_log_level_r3",
        "runway_log_level_r3",
        "bal_log_ratio_s",
        "inflow_log_ratio_s",
        "burn_rate_rec3",
    ]
    seg_tr = X_tr_o["segment"].astype(str)
    seg_va = X_va_o["segment"].astype(str)
    seg_te = X_te_o["segment"].astype(str) if X_te_o is not None else None
    for rc in rel_cols:
        grp_stats = X_tr_o.groupby(seg_tr, observed=False)[rc].agg(["mean", "std"])
        m_map = grp_stats["mean"].to_dict()
        s_map = grp_stats["std"].clip(lower=1e-4).to_dict()
        tr_ext[f"{rc}_seg_z"] = (X_tr_o[rc].values - seg_tr.map(m_map).values) / seg_tr.map(s_map).values
        va_ext[f"{rc}_seg_z"] = (X_va_o[rc].values - seg_va.map(m_map).values) / seg_va.map(s_map).values
        if X_te_o is not None:
            te_ext[f"{rc}_seg_z"] = (X_te_o[rc].values - seg_te.map(m_map).values) / seg_te.map(s_map).values

    # 3. Unsupervised 10-dim PCA over standardized signed-log core trajectories (fit on X_tr)
    pca_cols = [c for c in X_tr_o.columns if c.endswith("_log_ratio_s") or c.endswith("_log_level_r3")]
    tr_mat = np.nan_to_num(X_tr_o[pca_cols].values.astype(np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
    va_mat = np.nan_to_num(X_va_o[pca_cols].values.astype(np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
    mu = tr_mat.mean(axis=0, keepdims=True)
    sd = np.maximum(tr_mat.std(axis=0, keepdims=True), 1e-4)
    pca = PCA(n_components=8, random_state=42)
    z_tr = pca.fit_transform((tr_mat - mu) / sd)
    z_va = pca.transform((va_mat - mu) / sd)
    for k in range(8):
        tr_ext[f"v8_pca_{k}"] = z_tr[:, k]
        va_ext[f"v8_pca_{k}"] = z_va[:, k]
    if X_te_o is not None:
        te_mat = np.nan_to_num(X_te_o[pca_cols].values.astype(np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
        z_te = pca.transform((te_mat - mu) / sd)
        for k in range(8):
            te_ext[f"v8_pca_{k}"] = z_te[:, k]

    X_tr_f = pd.concat([X_tr_o, pd.DataFrame(tr_ext, index=X_tr_o.index)], axis=1)
    X_va_f = pd.concat([X_va_o, pd.DataFrame(va_ext, index=X_va_o.index)], axis=1)
    if X_te_o is not None:
        return X_tr_f, X_va_f, pd.concat([X_te_o, pd.DataFrame(te_ext, index=X_te_o.index)], axis=1)
    return X_tr_f, X_va_f
