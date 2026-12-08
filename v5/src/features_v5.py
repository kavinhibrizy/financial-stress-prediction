"""Phase 2b: Multi-scale temporal window means, EWMAs, and bounded/log-ratio contrasts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from features_v4 import CHANNELS, INFLOW_CH, OUTFLOW_CH, MONTHS_OLD_TO_NEW, rel_change, build_features_v4


def _ewma_weights(halflife: float, n: int = 6) -> np.ndarray:
    # Oldest (m6, lag=5) to newest (m1, lag=0)
    lags = np.arange(n - 1, -1, -1, dtype=np.float64)
    w = 0.5 ** (lags / halflife)
    return w / w.sum()


EWMA_W = {hl: _ewma_weights(hl, 6) for hl in (1.0, 2.0, 3.0)}


def _get_series_dict(df_raw: pd.DataFrame) -> dict[str, np.ndarray]:
    series = {}
    series["bal"] = df_raw[[f"{m}_daily_avg_bal" for m in MONTHS_OLD_TO_NEW]].values.astype(np.float64)
    inflow = np.zeros((len(df_raw), 6), dtype=np.float64)
    outflow = np.zeros((len(df_raw), 6), dtype=np.float64)
    for ch in INFLOW_CH:
        inflow += df_raw[[f"{m}_{ch}_total_value" for m in MONTHS_OLD_TO_NEW]].values.astype(np.float64)
    for ch in OUTFLOW_CH:
        outflow += df_raw[[f"{m}_{ch}_total_value" for m in MONTHS_OLD_TO_NEW]].values.astype(np.float64)
    series["inflow"] = inflow
    series["outflow"] = outflow
    series["net_flow"] = inflow - outflow
    series["discretionary"] = (
        df_raw[[f"{m}_merchantpay_total_value" for m in MONTHS_OLD_TO_NEW]].values.astype(np.float64)
        + df_raw[[f"{m}_paybill_total_value" for m in MONTHS_OLD_TO_NEW]].values.astype(np.float64)
    )
    for ch, _ in CHANNELS:
        series[f"{ch}_val"] = df_raw[[f"{m}_{ch}_total_value" for m in MONTHS_OLD_TO_NEW]].values.astype(np.float64)
        series[f"{ch}_vol"] = df_raw[[f"{m}_{ch}_volume" for m in MONTHS_OLD_TO_NEW]].values.astype(np.float64)
    return series


def build_multiscale_base(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Compute V4 features + raw multi-scale window means/EWMAs + bounded rel_change contrasts."""
    v4_df = build_features_v4(df_raw)
    s_dict = _get_series_dict(df_raw)
    win_cache: dict[str, dict[str, np.ndarray]] = {}
    ext = {}

    adj_pairs = [("m1", "m23"), ("m12", "m46"), ("m23", "m46"), ("m13", "m46"), ("ew1", "ew3")]
    vs_all_wins = ["m1", "m12", "m13", "m23", "m46", "ew1"]

    for name, arr in s_dict.items():
        w = {
            "m1": arr[:, 5],
            "m12": arr[:, 4:6].mean(axis=1),
            "m13": arr[:, 3:6].mean(axis=1),
            "m23": arr[:, 3:5].mean(axis=1),
            "m46": arr[:, 0:3].mean(axis=1),
            "all6": arr.mean(axis=1),
            "ew1": arr @ EWMA_W[1.0],
            "ew2": arr @ EWMA_W[2.0],
            "ew3": arr @ EWMA_W[3.0],
        }
        win_cache[name] = w
        eps = 0.5 if name.endswith("_vol") else 10.0

        for wk, wv in w.items():
            ext[f"ms_{name}_{wk}"] = wv
        for a, b in adj_pairs:
            ext[f"ms_{name}_rc_{a}_vs_{b}"] = rel_change(w[a], w[b], eps=eps)
        for a in vs_all_wins:
            ext[f"ms_{name}_rc_{a}_vs_all6"] = rel_change(w[a], w["all6"], eps=eps)

    ms_df = pd.DataFrame(ext, index=v4_df.index)
    # Drop exact column collisions with v4 if any
    new_cols = [c for c in ms_df.columns if c not in v4_df.columns]
    return pd.concat([v4_df, ms_df[new_cols]], axis=1), win_cache


def add_fold_multiscale_log_ratios(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
    win_tr: dict[str, dict[str, np.ndarray]],
    win_va: dict[str, dict[str, np.ndarray]],
    win_te: dict[str, dict[str, np.ndarray]],
):
    """In-fold scale-normalized log-ratio contrasts between adjacent windows and vs all-6 mean."""
    adj_pairs = [("m1", "m23"), ("m12", "m46"), ("m23", "m46"), ("m13", "m46"), ("ew1", "ew3")]
    vs_all_wins = ["m1", "m12", "m13", "m23", "m46", "ew1"]
    all_contrasts = [(a, b) for a, b in adj_pairs] + [(a, "all6") for a in vs_all_wins]

    tr_ext, va_ext, te_ext = {}, {}, {}

    for name, w_tr in win_tr.items():
        vals_all = np.concatenate([np.abs(w_tr["m13"]), np.abs(w_tr["m46"])])
        pos = vals_all[vals_all > 0]
        s = max(float(np.percentile(pos, 5)) if len(pos) > 0 else 1.0, 1e-3)

        def _slog(v):
            return np.sign(v) * np.log1p(np.abs(v) / s)

        for a, b in all_contrasts:
            col = f"ms_{name}_lr_{a}_vs_{b}"
            tr_ext[col] = _slog(w_tr[a]) - _slog(w_tr[b])
            va_ext[col] = _slog(win_va[name][a]) - _slog(win_va[name][b])
            te_ext[col] = _slog(win_te[name][a]) - _slog(win_te[name][b])

    return (
        pd.concat([X_tr, pd.DataFrame(tr_ext, index=X_tr.index)], axis=1),
        pd.concat([X_va, pd.DataFrame(va_ext, index=X_va.index)], axis=1),
        pd.concat([X_te, pd.DataFrame(te_ext, index=X_te.index)], axis=1),
    )
