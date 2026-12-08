"""Domain Feature Engineering v4 (exact v3 baseline features) and v5 multi-scale extensions."""

from __future__ import annotations

import numpy as np
import pandas as pd

CHANNELS = [
    ("paybill", "companies"),
    ("merchantpay", "merchants"),
    ("transfer_from_bank", "banks"),
    ("mm_send", "recipients"),
    ("received", "senders"),
    ("deposit", "agents"),
    ("withdraw", "agents"),
]
INFLOW_CH = ["deposit", "received", "transfer_from_bank"]
OUTFLOW_CH = ["withdraw", "mm_send", "paybill", "merchantpay"]
MONTHS_OLD_TO_NEW = ["m6", "m5", "m4", "m3", "m2", "m1"]
REC3 = ["m3", "m2", "m1"]
PAST3 = ["m6", "m5", "m4"]
TREND_WEIGHTS = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])


def rel_change(rec, past, eps: float = 1.0):
    return (rec - past) / (np.abs(rec) + np.abs(past) + eps)


def build_features_v4(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Exact V4 per-row domain feature engineering used in v3."""
    out = df_raw.copy()
    eps = 1.0
    mcols = {}

    # 1. Per-month cash flow aggregates
    for m in MONTHS_OLD_TO_NEW:
        bal = out[f"{m}_daily_avg_bal"].astype(float)
        inf = sum(out[f"{m}_{ch}_total_value"].astype(float) for ch in INFLOW_CH)
        outf = sum(out[f"{m}_{ch}_total_value"].astype(float) for ch in OUTFLOW_CH)
        net = inf - outf
        in_vol = sum(out[f"{m}_{ch}_volume"].astype(float) for ch in INFLOW_CH)
        out_vol = sum(out[f"{m}_{ch}_volume"].astype(float) for ch in OUTFLOW_CH)
        cp_sum = sum(out[f"{m}_{ch}_{cp}"].astype(float) for ch, cp in CHANNELS)
        disc = out[f"{m}_merchantpay_total_value"].astype(float) + out[f"{m}_paybill_total_value"].astype(float)

        mcols[f"{m}_inflow"] = inf
        mcols[f"{m}_outflow"] = outf
        mcols[f"{m}_net_flow"] = net
        mcols[f"{m}_in_out_ratio"] = (inf + eps) / (outf + eps)
        mcols[f"{m}_outflow_to_bal"] = outf / (bal + eps)
        mcols[f"{m}_inflow_to_bal"] = inf / (bal + eps)
        mcols[f"{m}_net_to_bal"] = net / (bal + eps)
        mcols[f"{m}_withdraw_to_bal"] = out[f"{m}_withdraw_total_value"] / (bal + eps)
        mcols[f"{m}_withdraw_to_deposit"] = (out[f"{m}_withdraw_total_value"] + eps) / (out[f"{m}_deposit_total_value"] + eps)
        mcols[f"{m}_cash_net"] = out[f"{m}_deposit_total_value"] - out[f"{m}_withdraw_total_value"]
        mcols[f"{m}_p2p_net"] = out[f"{m}_received_total_value"] - out[f"{m}_mm_send_total_value"]
        mcols[f"{m}_discretionary_spend"] = disc
        mcols[f"{m}_total_volume"] = in_vol + out_vol
        mcols[f"{m}_total_counterparties"] = cp_sum

        for ch in ["withdraw", "deposit", "paybill", "merchantpay", "received", "mm_send"]:
            val = out[f"{m}_{ch}_total_value"].astype(float)
            vol = out[f"{m}_{ch}_volume"].astype(float)
            hi = out[f"{m}_{ch}_highest_amount"].astype(float)
            mcols[f"{m}_{ch}_avg_ticket"] = val / np.maximum(vol, 1.0)
            mcols[f"{m}_{ch}_hi_share"] = hi / np.maximum(val, 1.0)

    out = pd.concat([out, pd.DataFrame(mcols, index=out.index)], axis=1)

    # 2. Trajectory M1-M3 vs M4-M6
    traj = {}
    core_series = {
        "bal": [f"{m}_daily_avg_bal" for m in MONTHS_OLD_TO_NEW],
        "inflow": [f"{m}_inflow" for m in MONTHS_OLD_TO_NEW],
        "outflow": [f"{m}_outflow" for m in MONTHS_OLD_TO_NEW],
        "net_flow": [f"{m}_net_flow" for m in MONTHS_OLD_TO_NEW],
        "in_out_ratio": [f"{m}_in_out_ratio" for m in MONTHS_OLD_TO_NEW],
        "outflow_to_bal": [f"{m}_outflow_to_bal" for m in MONTHS_OLD_TO_NEW],
        "inflow_to_bal": [f"{m}_inflow_to_bal" for m in MONTHS_OLD_TO_NEW],
        "net_to_bal": [f"{m}_net_to_bal" for m in MONTHS_OLD_TO_NEW],
        "withdraw_to_bal": [f"{m}_withdraw_to_bal" for m in MONTHS_OLD_TO_NEW],
        "withdraw_to_deposit": [f"{m}_withdraw_to_deposit" for m in MONTHS_OLD_TO_NEW],
        "cash_net": [f"{m}_cash_net" for m in MONTHS_OLD_TO_NEW],
        "p2p_net": [f"{m}_p2p_net" for m in MONTHS_OLD_TO_NEW],
        "discretionary_spend": [f"{m}_discretionary_spend" for m in MONTHS_OLD_TO_NEW],
        "total_volume": [f"{m}_total_volume" for m in MONTHS_OLD_TO_NEW],
        "total_cp": [f"{m}_total_counterparties" for m in MONTHS_OLD_TO_NEW],
    }
    for ch, cp in CHANNELS:
        core_series[f"{ch}_val"] = [f"{m}_{ch}_total_value" for m in MONTHS_OLD_TO_NEW]
        core_series[f"{ch}_vol"] = [f"{m}_{ch}_volume" for m in MONTHS_OLD_TO_NEW]
        core_series[f"{ch}_hi"] = [f"{m}_{ch}_highest_amount" for m in MONTHS_OLD_TO_NEW]
        core_series[f"{ch}_cp"] = [f"{m}_{ch}_{cp}" for m in MONTHS_OLD_TO_NEW]
    for ch in ["withdraw", "deposit", "paybill", "merchantpay", "received", "mm_send"]:
        core_series[f"{ch}_ticket"] = [f"{m}_{ch}_avg_ticket" for m in MONTHS_OLD_TO_NEW]
        core_series[f"{ch}_hishare"] = [f"{m}_{ch}_hi_share" for m in MONTHS_OLD_TO_NEW]

    for name, c_list in core_series.items():
        arr = out[c_list].values.astype(float)
        past3_arr, rec3_arr = arr[:, :3], arr[:, 3:]
        past3, rec3 = past3_arr.mean(axis=1), rec3_arr.mean(axis=1)
        past3_std, rec3_std = past3_arr.std(axis=1), rec3_arr.std(axis=1)
        rec2 = arr[:, 4:].mean(axis=1)
        mean6, std6 = arr.mean(axis=1), arr.std(axis=1)

        traj[f"{name}_mean6"] = mean6
        traj[f"{name}_std6"] = std6
        traj[f"{name}_cv6"] = std6 / (np.abs(mean6) + eps)
        traj[f"{name}_rec3_mean"] = rec3
        traj[f"{name}_past3_mean"] = past3
        traj[f"{name}_rec3_std"] = rec3_std
        traj[f"{name}_past3_std"] = past3_std
        traj[f"{name}_rec3_std_div_past3_std"] = (rec3_std + eps) / (past3_std + eps)
        traj[f"{name}_rec3_minus_past3"] = rec3 - past3
        traj[f"{name}_rec3_div_past3"] = (rec3 + eps) / (np.abs(past3) + eps)
        traj[f"{name}_rec2_div_past3"] = (rec2 + eps) / (np.abs(past3) + eps)
        traj[f"{name}_slope"] = (arr * TREND_WEIGHTS).sum(axis=1) / (TREND_WEIGHTS ** 2).sum()

        if name in ["bal", "inflow", "outflow", "net_flow", "discretionary_spend", "withdraw_val", "deposit_val", "received_val", "paybill_val", "merchantpay_val"]:
            r3m, p3m = np.median(rec3_arr, axis=1), np.median(past3_arr, axis=1)
            traj[f"{name}_min6"] = arr.min(axis=1)
            traj[f"{name}_max6"] = arr.max(axis=1)
            traj[f"{name}_rec3_min_div_past3_min"] = (rec3_arr.min(axis=1) + eps) / (np.abs(past3_arr.min(axis=1)) + eps)
            traj[f"{name}_rec3_max_div_past3_max"] = (rec3_arr.max(axis=1) + eps) / (np.abs(past3_arr.max(axis=1)) + eps)
            traj[f"{name}_rec3_med_div_past3_med"] = (r3m + eps) / (np.abs(p3m) + eps)
            traj[f"{name}_rec3_med_minus_past3_med"] = r3m - p3m
            traj[f"{name}_m1_div_past3"] = (arr[:, 5] + eps) / (np.abs(past3) + eps)
            traj[f"{name}_rec2_minus_past3"] = rec2 - past3

    drop_inter = [f"{m}_{ch}_{sfx}" for m in MONTHS_OLD_TO_NEW for ch in ["withdraw", "deposit", "paybill", "merchantpay", "received", "mm_send"] for sfx in ["avg_ticket", "hi_share"]]
    drop_inter += [f"{m}_{sfx}" for m in MONTHS_OLD_TO_NEW for sfx in ["in_out_ratio", "outflow_to_bal", "inflow_to_bal", "net_to_bal", "withdraw_to_bal", "withdraw_to_deposit", "cash_net", "p2p_net", "discretionary_spend", "total_volume", "total_counterparties"]]
    out = out.drop(columns=drop_inter)

    # 3. Cross-window & cross-channel liquidity stress ratios
    bal_arr = out[core_series["bal"]].values.astype(float)
    inf_arr = out[core_series["inflow"]].values.astype(float)
    outf_arr = out[core_series["outflow"]].values.astype(float)
    net_arr = out[core_series["net_flow"]].values.astype(float)

    rec3_bal, past3_bal = bal_arr[:, 3:].sum(axis=1), bal_arr[:, :3].sum(axis=1)
    rec3_inf, past3_inf = inf_arr[:, 3:].sum(axis=1), inf_arr[:, :3].sum(axis=1)
    rec3_outf, past3_outf = outf_arr[:, 3:].sum(axis=1), outf_arr[:, :3].sum(axis=1)

    traj["rec3_in_out_ratio"] = (rec3_inf + eps) / (rec3_outf + eps)
    traj["past3_in_out_ratio"] = (past3_inf + eps) / (past3_outf + eps)
    traj["rec3_vs_past3_in_out_ratio"] = (traj["rec3_in_out_ratio"] + 0.01) / (traj["past3_in_out_ratio"] + 0.01)
    traj["rec3_minus_past3_in_out_ratio"] = traj["rec3_in_out_ratio"] - traj["past3_in_out_ratio"]

    traj["rec3_outflow_to_bal"] = rec3_outf / (rec3_bal + eps)
    traj["past3_outflow_to_bal"] = past3_outf / (past3_bal + eps)
    traj["rec3_vs_past3_outflow_to_bal"] = (traj["rec3_outflow_to_bal"] + 0.01) / (traj["past3_outflow_to_bal"] + 0.01)

    traj["rec3_inflow_to_bal"] = rec3_inf / (rec3_bal + eps)
    traj["past3_inflow_to_bal"] = past3_inf / (past3_bal + eps)
    traj["rec3_vs_past3_inflow_to_bal"] = (traj["rec3_inflow_to_bal"] + 0.01) / (traj["past3_inflow_to_bal"] + 0.01)

    traj["rec3_net_to_bal"] = (rec3_inf - rec3_outf) / (rec3_bal + eps)
    traj["past3_net_to_bal"] = (past3_inf - past3_outf) / (past3_bal + eps)
    traj["rec3_minus_past3_net_to_bal"] = traj["rec3_net_to_bal"] - traj["past3_net_to_bal"]

    disc_arr = out[[f"{m}_merchantpay_total_value" for m in MONTHS_OLD_TO_NEW]].values + out[[f"{m}_paybill_total_value" for m in MONTHS_OLD_TO_NEW]].values
    traj["disc_rec3_to_bal"] = disc_arr[:, 3:].sum(axis=1) / (rec3_bal + eps)
    traj["disc_past3_to_bal"] = disc_arr[:, :3].sum(axis=1) / (past3_bal + eps)
    traj["disc_to_bal_ratio"] = (traj["disc_rec3_to_bal"] + 0.01) / (traj["disc_past3_to_bal"] + 0.01)

    traj["bal_drop_vs_inflow_drop"] = traj["bal_rec3_div_past3"] / (traj["inflow_rec3_div_past3"] + 0.01)
    traj["withdraw_surge_vs_deposit_drop"] = traj["withdraw_val_rec3_div_past3"] / (traj["deposit_val_rec3_div_past3"] + 0.01)
    traj["withdraw_surge_vs_bal_drop"] = traj["withdraw_val_rec3_div_past3"] / (traj["bal_rec3_div_past3"] + 0.01)
    traj["disc_vs_withdraw_shift"] = traj["discretionary_spend_rec3_div_past3"] / (traj["withdraw_val_rec3_div_past3"] + 0.01)
    traj["disc_surge_vs_bal_drop"] = traj["discretionary_spend_rec3_div_past3"] / (traj["bal_rec3_div_past3"] + 0.01)
    traj["disc_surge_vs_inflow_drop"] = traj["discretionary_spend_rec3_div_past3"] / (traj["inflow_rec3_div_past3"] + 0.01)
    traj["inflow_growth_vs_outflow_growth"] = traj["inflow_rec3_div_past3"] / (traj["outflow_rec3_div_past3"] + 0.01)

    for ch in INFLOW_CH + OUTFLOW_CH:
        c_rec3 = out[[f"{m}_{ch}_total_value" for m in REC3]].sum(axis=1).values
        c_past3 = out[[f"{m}_{ch}_total_value" for m in PAST3]].sum(axis=1).values
        denom_rec = rec3_inf if ch in INFLOW_CH else rec3_outf
        denom_past = past3_inf if ch in INFLOW_CH else past3_outf
        s_rec3 = c_rec3 / (denom_rec + eps)
        s_past3 = c_past3 / (denom_past + eps)
        traj[f"{ch}_share_rec3"] = s_rec3
        traj[f"{ch}_share_past3"] = s_past3
        traj[f"{ch}_share_shift"] = s_rec3 - s_past3
        traj[f"{ch}_rec3_to_bal"] = c_rec3 / (rec3_bal + eps)
        traj[f"{ch}_past3_to_bal"] = c_past3 / (past3_bal + eps)
        traj[f"{ch}_to_bal_ratio"] = (traj[f"{ch}_rec3_to_bal"] + 0.01) / (traj[f"{ch}_past3_to_bal"] + 0.01)

    traj["bal_drop_count"] = (np.diff(bal_arr, axis=1) < 0).sum(axis=1)
    traj["bal_recent_drop_count"] = (np.diff(bal_arr[:, 2:], axis=1) < 0).sum(axis=1)
    traj["neg_netflow_count6"] = (net_arr < 0).sum(axis=1)
    traj["neg_netflow_count3"] = (net_arr[:, 3:] < 0).sum(axis=1)
    traj["m1_is_min_bal"] = (bal_arr[:, 5] <= bal_arr.min(axis=1) + 1e-6).astype(int)
    traj["bal_drawdown_from_max"] = (bal_arr.max(axis=1) - bal_arr[:, 5]) / (bal_arr.max(axis=1) + eps)

    tot_in6, tot_out6 = inf_arr.sum(axis=1), outf_arr.sum(axis=1)
    traj["tot_inflow_6m"] = tot_in6
    traj["tot_outflow_6m"] = tot_out6
    traj["tot_net_6m"] = tot_in6 - tot_out6
    traj["tot_in_out_ratio_6m"] = (tot_in6 + eps) / (tot_out6 + eps)

    arpu = out["arpu"].astype(float).values
    traj["bal_mean6_to_arpu"] = traj["bal_mean6"] / (arpu + eps)
    traj["bal_rec3_to_arpu"] = traj["bal_rec3_mean"] / (arpu + eps)
    traj["m1_bal_to_arpu"] = bal_arr[:, 5] / (arpu + eps)
    traj["inflow_rec3_to_arpu"] = traj["inflow_rec3_mean"] / (arpu + eps)
    traj["outflow_rec3_to_arpu"] = traj["outflow_rec3_mean"] / (arpu + eps)
    traj["activity_x_rec3_vol"] = out["x_90_d_activity_rate"].values * traj["total_volume_rec3_mean"]

    out = pd.concat([out, pd.DataFrame(traj, index=out.index)], axis=1)

    # 4. V4: Bounded rel_change, dormant/awakened flags & HVC runway/burn/shock/concentration
    ext = {}
    bal_rec3_mean = bal_arr[:, 3:].mean(axis=1)
    bal_past3_mean = bal_arr[:, :3].mean(axis=1)
    ext["bal_rel_change"] = rel_change(bal_rec3_mean, bal_past3_mean, eps=10.0)
    ext["bal_rec3_min_rel_past3_mean"] = rel_change(bal_arr[:, 3:].min(axis=1), bal_past3_mean, eps=10.0)

    agg_pairs = [
        ("inflow", out["inflow_rec3_mean"].values, out["inflow_past3_mean"].values),
        ("outflow", out["outflow_rec3_mean"].values, out["outflow_past3_mean"].values),
        ("net_flow", out["net_flow_rec3_mean"].values, out["net_flow_past3_mean"].values),
        ("discretionary", out["discretionary_spend_rec3_mean"].values, out["discretionary_spend_past3_mean"].values),
        ("total_volume", out["total_volume_rec3_mean"].values, out["total_volume_past3_mean"].values),
        ("total_cp", out["total_cp_rec3_mean"].values, out["total_cp_past3_mean"].values),
    ]
    for ch, _ in CHANNELS:
        agg_pairs.append((f"{ch}_val", out[f"{ch}_val_rec3_mean"].values, out[f"{ch}_val_past3_mean"].values))
        ext[f"{ch}_vol_rel_change"] = rel_change(out[f"{ch}_vol_rec3_mean"].values, out[f"{ch}_vol_past3_mean"].values, eps=0.5)
        ext[f"{ch}_hi_rel_change"] = rel_change(out[f"{ch}_hi_rec3_mean"].values, out[f"{ch}_hi_past3_mean"].values, eps=10.0)
        ext[f"{ch}_cp_rel_change"] = rel_change(out[f"{ch}_cp_rec3_mean"].values, out[f"{ch}_cp_past3_mean"].values, eps=0.5)

    for name, r3, p3 in agg_pairs:
        ext[f"{name}_rel_change"] = rel_change(r3, p3, eps=10.0 if "val" in name or name in ["inflow", "outflow", "discretionary", "net_flow"] else 0.5)
        if name in ["inflow", "outflow", "discretionary"] or name.endswith("_val"):
            ext[f"{name}_dormant"] = ((p3 > 0) & (r3 == 0)).astype(float)
            ext[f"{name}_awakened"] = ((p3 == 0) & (r3 > 0)).astype(float)
            ext[f"{name}_rec3_zero"] = (r3 == 0).astype(float)
            ext[f"{name}_past3_zero"] = (p3 == 0).astype(float)

    ext["rec3_in_out_rel"] = rel_change(out["inflow_rec3_mean"].values, out["outflow_rec3_mean"].values, eps=10.0)
    ext["past3_in_out_rel"] = rel_change(out["inflow_past3_mean"].values, out["outflow_past3_mean"].values, eps=10.0)
    ext["in_out_rel_shift"] = ext["rec3_in_out_rel"] - ext["past3_in_out_rel"]

    outflow_rec3_mo, outflow_past3_mo = out["outflow_rec3_mean"].values, out["outflow_past3_mean"].values
    bal_mean6 = out["bal_mean6"].values
    ext["runway_rec3"] = bal_rec3_mean / (outflow_rec3_mo + 10.0)
    ext["runway_past3"] = bal_past3_mean / (outflow_past3_mo + 10.0)
    ext["runway_rel_change"] = rel_change(ext["runway_rec3"], ext["runway_past3"], eps=0.05)
    ext["burn_rate_rec3"] = out["net_flow_rec3_mean"].values / (bal_mean6 + 10.0)
    ext["burn_rate_rec3_local"] = out["net_flow_rec3_mean"].values / (bal_rec3_mean + 10.0)
    ext["burn_rate_past3"] = out["net_flow_past3_mean"].values / (bal_mean6 + 10.0)

    out_hi_rec3 = np.max(np.column_stack([df_raw[f"{m}_{ch}_highest_amount"].values for m in REC3 for ch in OUTFLOW_CH]), axis=1)
    out_hi_past3 = np.max(np.column_stack([df_raw[f"{m}_{ch}_highest_amount"].values for m in PAST3 for ch in OUTFLOW_CH]), axis=1)
    ext["outflow_shock_rec3_to_bal"] = out_hi_rec3 / (bal_mean6 + 10.0)
    ext["outflow_shock_rec3_to_rec3bal"] = out_hi_rec3 / (bal_rec3_mean + 10.0)
    ext["outflow_shock_past3_to_bal"] = out_hi_past3 / (bal_mean6 + 10.0)
    ext["outflow_shock_rel_change"] = rel_change(ext["outflow_shock_rec3_to_bal"], ext["outflow_shock_past3_to_bal"], eps=0.05)

    ext["bal_rec3_min_div_past3_mean"] = (bal_arr[:, 3:].min(axis=1) + 10.0) / (bal_past3_mean + 10.0)
    ext["bal_rec3_cv"] = bal_arr[:, 3:].std(axis=1) / (bal_rec3_mean + 10.0)
    ext["bal_past3_cv"] = bal_arr[:, :3].std(axis=1) / (bal_past3_mean + 10.0)

    out_vol_rec3 = sum(df_raw[[f"{m}_{ch}_volume" for m in REC3]].sum(axis=1).values for ch in OUTFLOW_CH)
    out_cp_rec3 = sum(df_raw[[f"{m}_{ch}_{cp}" for m in REC3]].sum(axis=1).values for ch, cp in CHANNELS if ch in OUTFLOW_CH)
    out_vol_past3 = sum(df_raw[[f"{m}_{ch}_volume" for m in PAST3]].sum(axis=1).values for ch in OUTFLOW_CH)
    out_cp_past3 = sum(df_raw[[f"{m}_{ch}_{cp}" for m in PAST3]].sum(axis=1).values for ch, cp in CHANNELS if ch in OUTFLOW_CH)
    ext["outflow_vol_per_cp_rec3"] = out_vol_rec3 / np.maximum(out_cp_rec3, 1.0)
    ext["outflow_vol_per_cp_past3"] = out_vol_past3 / np.maximum(out_cp_past3, 1.0)
    ext["outflow_vol_per_cp_rel"] = rel_change(ext["outflow_vol_per_cp_rec3"], ext["outflow_vol_per_cp_past3"], eps=0.5)

    return pd.concat([out, pd.DataFrame(ext, index=out.index)], axis=1)


def add_fold_scale_log_ratios(X_tr: pd.DataFrame, X_va: pd.DataFrame, X_te: pd.DataFrame | None = None):
    pairs = [
        ("bal", "bal_rec3_mean", "bal_past3_mean"),
        ("inflow", "inflow_rec3_mean", "inflow_past3_mean"),
        ("outflow", "outflow_rec3_mean", "outflow_past3_mean"),
        ("discretionary", "discretionary_spend_rec3_mean", "discretionary_spend_past3_mean"),
        ("withdraw_val", "withdraw_val_rec3_mean", "withdraw_val_past3_mean"),
        ("deposit_val", "deposit_val_rec3_mean", "deposit_val_past3_mean"),
        ("received_val", "received_val_rec3_mean", "received_val_past3_mean"),
        ("paybill_val", "paybill_val_rec3_mean", "paybill_val_past3_mean"),
        ("merchantpay_val", "merchantpay_val_rec3_mean", "merchantpay_val_past3_mean"),
        ("mm_send_val", "mm_send_val_rec3_mean", "mm_send_val_past3_mean"),
        ("transfer_from_bank_val", "transfer_from_bank_val_rec3_mean", "transfer_from_bank_val_past3_mean"),
        ("runway", "runway_rec3", "runway_past3"),
    ]
    tr_ext, va_ext, te_ext = {}, {}, {}
    for name, rc, pc in pairs:
        pos_vals = np.concatenate([X_tr[rc].values, X_tr[pc].values])
        pos_vals = pos_vals[pos_vals > 0]
        s = max(float(np.percentile(pos_vals, 5)) if len(pos_vals) > 0 else 1.0, 1e-3)
        dfs = [(X_tr, tr_ext), (X_va, va_ext)] + ([(X_te, te_ext)] if X_te is not None else [])
        for df_src, d_out in dfs:
            r = np.log1p(np.maximum(df_src[rc].values, 0.0) / s)
            p = np.log1p(np.maximum(df_src[pc].values, 0.0) / s)
            d_out[f"{name}_log_ratio_s"] = r - p
            d_out[f"{name}_log_level_r3"] = r
    X_tr_o = pd.concat([X_tr, pd.DataFrame(tr_ext, index=X_tr.index)], axis=1)
    X_va_o = pd.concat([X_va, pd.DataFrame(va_ext, index=X_va.index)], axis=1)
    if X_te is not None:
        return X_tr_o, X_va_o, pd.concat([X_te, pd.DataFrame(te_ext, index=X_te.index)], axis=1)
    return X_tr_o, X_va_o
