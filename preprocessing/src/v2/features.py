"""Candidate features for one world's receiver timelines.

`compute` must receive every row of each (run, receiver) timeline in that world: session, traffic and neighbour
features read neighbouring rows, so filtering before the call corrupts them. Receiver state is read from the
`ego_*` columns (ego.Track.restrict), never from the row's `rcv_*` fields. Units are physical (m, m/s, s);
NaN marks an undefined value (e.g. the first message of a session).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

GROUPS = {
    "msg": ["msg_spd", "msg_acl", "msg_abs_acl", "msg_dre"],
    "rel": ["rel_dist", "rel_closing_spd", "rel_spd", "rel_spd_diff", "rel_hed_diff_cos",
            "rel_bearing_sin", "rel_bearing_cos", "rel_delay"],
    "ses": ["ses_first", "ses_idx", "ses_dt", "ses_dt_send", "ses_dt_skew", "ses_dmsgid", "ses_implied_spd",
            "ses_spd_resid", "ses_acl_resid", "ses_motion_hed_err", "ses_dhed", "ses_pos_pred_err",
            "ses_ddist_resid", "ses_ddre", "ses_age"],
    "trf": ["trf_rx_1s", "trf_rx_5s", "trf_snd_1s", "trf_snd_5s", "trf_snd_share_5s", "trf_new_alias_5s"],
    "win": ["win_spd_resid_mean5", "win_spd_resid_max5", "win_acl_resid_mean5", "win_hed_err_mean5", "win_pos_pred_mean5",
            "win_pos_pred_max5", "win_dhed_mean5", "win_dt_std5", "win_spd_resid_cum"],
    "nbr": ["nbr_min_dist", "nbr_n_close"],
    "sim": ["sim_snd_pos_noise", "sim_snd_spd_noise", "sim_snd_acl_noise", "sim_snd_hed_noise",
            "sim_rcv_pos_noise", "sim_rcv_spd_noise", "sim_snd_profile", "sim_rcv_profile"],
}
FEATURES = [name for names in GROUPS.values() for name in names]
PROFILE_CODE = {"NORMAL": 0, "CAUTIOUS": 1, "AGGRESSIVE": 2}
SPAN = 1e5  # seconds; larger than any timeline, separates groups on one time axis
MIN_MOVE_M = 0.5  # below this displacement the direction of motion is noise
WINDOW = 5  # messages, causal, within a session
NBR_SECONDS, NBR_LAGS, NBR_CLOSE_M = 1.0, 64, 5.0  # other-alias claims in (t - 1 s, t], at most 64 rows back


def _wrap(deg: np.ndarray) -> np.ndarray:
    return (deg + 180.0) % 360.0 - 180.0


def _prev(values: np.ndarray, first: np.ndarray) -> np.ndarray:
    out = np.empty(values.size, np.float64)
    out[0] = np.nan
    out[1:] = values[:-1]
    out[first] = np.nan
    return out


def _window(group: np.ndarray, t: np.ndarray, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """Row index and left index of the (t - seconds, t] window within each group; rows sorted by (group, t)."""
    axis = group * SPAN + t
    left = np.searchsorted(axis, axis - seconds, side="right")
    return np.arange(t.size), left


def _lagged(values: np.ndarray, group: np.ndarray, k: int) -> np.ndarray:
    """(k, n): values of the current and k-1 previous rows of the same group (NaN across a group start)."""
    out = np.full((k, values.size), np.nan)
    for lag in range(k):
        out[lag, lag:] = values[:values.size - lag]
        out[lag, lag:][group[lag:] != group[:group.size - lag]] = np.nan
    return out


def _neighbours(g: np.ndarray, ts: np.ndarray, alias: np.ndarray, x: np.ndarray, y: np.ndarray,
                vx: np.ndarray, vy: np.ndarray, send: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows sorted by (receiver, t). Distance from each claimed position to the nearest claim of another alias received
    in the last NBR_SECONDS (dead-reckoned to this row's send time), and how many such claims lie within NBR_CLOSE_M."""
    n = ts.size
    nearest, close = np.full(n, np.nan), np.zeros(n)
    for lag in range(1, min(NBR_LAGS, n - 1) + 1):
        i, j = np.arange(lag, n), np.arange(n - lag)
        ok = (g[i] == g[j]) & (ts[i] - ts[j] <= NBR_SECONDS)
        if not ok.any():
            break
        ok &= alias[i] != alias[j]
        lead = send[i] - send[j]
        d = np.hypot(x[i] - (x[j] + vx[j] * lead), y[i] - (y[j] + vy[j] * lead))
        d = np.where(ok, d, np.nan)
        nearest[i] = np.fmin(nearest[i], d)
        close[i] += d < NBR_CLOSE_M
    return nearest, close


def compute(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    col = {c: df[c].to_numpy() for c in df.columns}
    f = {}
    t = col["rcv_time_ns"].astype(np.float64) / 1e9
    send = col["send_time_ns"].astype(np.float64) / 1e9
    sx, sy = col["snd_pos_x"].astype(np.float64), col["snd_pos_y"].astype(np.float64)
    rx, ry = col["ego_pos_x"].astype(np.float64), col["ego_pos_y"].astype(np.float64)
    s_spd, s_acl, s_hed = (col[c].astype(np.float64) for c in ("snd_spd", "snd_acl", "snd_hed"))
    r_spd, r_hed = col["ego_spd"].astype(np.float64), col["ego_hed"].astype(np.float64)
    dre = col["snd_dist_road_edge"].astype(np.float64)

    f["msg_spd"], f["msg_acl"], f["msg_abs_acl"], f["msg_dre"] = s_spd, s_acl, np.abs(s_acl), dre

    # Heading is a compass angle: 0 deg = +y, clockwise.
    s_rad, r_rad = np.radians(s_hed), np.radians(r_hed)
    svx, svy = s_spd * np.sin(s_rad), s_spd * np.cos(s_rad)
    rvx, rvy = r_spd * np.sin(r_rad), r_spd * np.cos(r_rad)
    dx, dy = sx - rx, sy - ry
    dist = np.hypot(dx, dy)
    with np.errstate(invalid="ignore", divide="ignore"):
        inv = np.where(dist > 0, 1.0 / dist, np.nan)
        closing = -((svx - rvx) * dx + (svy - rvy) * dy) * inv
    bearing = np.arctan2(dx, dy) - r_rad
    f["rel_dist"], f["rel_closing_spd"] = dist, closing
    f["rel_spd"], f["rel_spd_diff"] = np.hypot(svx - rvx, svy - rvy), s_spd - r_spd
    f["rel_hed_diff_cos"] = np.cos(s_rad - r_rad)
    f["rel_bearing_sin"], f["rel_bearing_cos"] = np.where(dist > 0, np.sin(bearing), np.nan), np.where(dist > 0, np.cos(bearing), np.nan)
    f["rel_delay"] = t - send

    # --- session: (run, receiver, alias), ordered by reception time
    session = df.groupby(["run", "receiver_id", "sender_alias"], sort=False).ngroup().to_numpy()
    order = np.lexsort((t, session))
    g, ts = session[order], t[order]
    first = np.ones(n, bool)
    first[1:] = g[1:] != g[:-1]
    p = lambda a: _prev(a[order], first)  # noqa: E731
    x_o, y_o, spd_o, acl_o, hed_o = sx[order], sy[order], s_spd[order], s_acl[order], s_hed[order]
    dt = ts - p(t)
    dt_send = send[order] - p(send)
    with np.errstate(invalid="ignore", divide="ignore"):
        dts = np.where(dt > 0, dt, np.nan)
        px, py = p(sx), p(sy)
        mx, my = x_o - px, y_o - py
        move = np.hypot(mx, my)
        implied = move / dts
        avg_spd = (spd_o + p(s_spd)) / 2
        avg_acl = (acl_o + p(s_acl)) / 2
        motion_hed = np.degrees(np.arctan2(mx, my))
        mean_hed = p(s_hed) + _wrap(hed_o - p(s_hed)) / 2
        pvx, pvy = p(svx), p(svy)
        ses = {
            "ses_first": first.astype(np.float64),
            "ses_dt": dt, "ses_dt_send": dt_send, "ses_dt_skew": dt - dt_send,
            "ses_dmsgid": col["message_id"].astype(np.float64)[order] - p(col["message_id"].astype(np.float64)),
            "ses_implied_spd": implied,
            "ses_spd_resid": implied - avg_spd,
            "ses_acl_resid": (spd_o - p(s_spd)) / dts - avg_acl,
            "ses_motion_hed_err": np.where(move >= MIN_MOVE_M, np.abs(_wrap(motion_hed - mean_hed)), np.nan),
            "ses_dhed": _wrap(hed_o - p(s_hed)),
            "ses_pos_pred_err": np.hypot(x_o - (px + pvx * dt), y_o - (py + pvy * dt)),
            "ses_ddist_resid": (dist[order] - p(dist)) + p(closing) * dt,
            "ses_ddre": dre[order] - p(dre),
        }
    with warnings.catch_warnings():  # all-NaN windows (session starts) are expected
        warnings.simplefilter("ignore", RuntimeWarning)
        lag = lambda v: _lagged(np.asarray(v, np.float64), g, WINDOW)  # noqa: E731
        spd_resid, pos_pred = lag(np.abs(ses["ses_spd_resid"])), lag(ses["ses_pos_pred_err"])
        ses["win_spd_resid_mean5"], ses["win_spd_resid_max5"] = np.nanmean(spd_resid, 0), np.nanmax(spd_resid, 0)
        ses["win_acl_resid_mean5"] = np.nanmean(lag(np.abs(ses["ses_acl_resid"])), 0)
        ses["win_hed_err_mean5"] = np.nanmean(lag(ses["ses_motion_hed_err"]), 0)
        ses["win_pos_pred_mean5"], ses["win_pos_pred_max5"] = np.nanmean(pos_pred, 0), np.nanmax(pos_pred, 0)
        ses["win_dhed_mean5"] = np.nanmean(lag(np.abs(ses["ses_dhed"])), 0)
        ses["win_dt_std5"] = np.nanstd(lag(dt), 0)
    starts = np.flatnonzero(first)
    lengths = np.diff(np.append(starts, n))
    resid = ses["ses_spd_resid"]
    total = np.nancumsum(resid)
    count = np.cumsum(~np.isnan(resid))
    base_total = np.repeat(np.r_[0.0, total][starts], lengths)
    base_count = np.repeat(np.r_[0, count][starts], lengths)
    with np.errstate(invalid="ignore", divide="ignore"):
        ses["win_spd_resid_cum"] = (total - base_total) / (count - base_count)
    ses["ses_idx"] = np.arange(n) - np.repeat(starts, lengths)
    ses["ses_age"] = ts - np.repeat(ts[starts], lengths)
    idx, left = _window(g, ts, 1.0)
    ses["trf_snd_1s"] = idx - left + 1
    idx, left = _window(g, ts, 5.0)
    ses["trf_snd_5s"] = idx - left + 1
    first_sorted = first
    inverse = np.empty(n, np.int64)
    inverse[order] = np.arange(n)
    for name, values in ses.items():
        f[name] = np.asarray(values, np.float64)[inverse]
    is_first = first_sorted[inverse]

    # --- traffic at the receiver: (run, receiver), ordered by reception time
    rcv = df.groupby(["run", "receiver_id"], sort=False).ngroup().to_numpy()
    order = np.lexsort((t, rcv))
    inverse[order] = np.arange(n)
    g, ts = rcv[order], t[order]
    idx, left = _window(g, ts, 1.0)
    f["trf_rx_1s"] = (idx - left + 1)[inverse].astype(np.float64)
    idx, left = _window(g, ts, 5.0)
    f["trf_rx_5s"] = (idx - left + 1)[inverse].astype(np.float64)
    new = np.concatenate(([0], np.cumsum(is_first[order])))
    f["trf_new_alias_5s"] = (new[idx + 1] - new[left])[inverse].astype(np.float64)
    f["trf_snd_share_5s"] = f["trf_snd_5s"] / f["trf_rx_5s"]
    nearest, close = _neighbours(g, ts, col["sender_alias"][order], sx[order], sy[order], svx[order], svy[order], send[order])
    f["nbr_min_dist"], f["nbr_n_close"] = nearest[inverse], close[inverse]

    f["sim_snd_pos_noise"] = np.hypot(col["snd_pos_noise_x"], col["snd_pos_noise_y"]).astype(np.float64)
    f["sim_rcv_pos_noise"] = np.hypot(col["rcv_pos_noise_x"], col["rcv_pos_noise_y"]).astype(np.float64)
    for side in ("snd", "rcv"):
        f[f"sim_{side}_spd_noise"] = col[f"{side}_spd_noise"].astype(np.float64)
        f[f"sim_{side}_profile"] = df[f"{side}_profile"].map(PROFILE_CODE).to_numpy(np.float64)
    f["sim_snd_acl_noise"] = col["snd_acl_noise"].astype(np.float64)
    f["sim_snd_hed_noise"] = col["snd_hed_noise"].astype(np.float64)

    out = pd.DataFrame({name: f[name] for name in FEATURES}, index=df.index)
    return out.where(np.isfinite(out), np.nan).astype(np.float32)
