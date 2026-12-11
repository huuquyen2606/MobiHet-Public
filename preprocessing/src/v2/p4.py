"""P4 temporal summaries (mobihet archive Build11 `scripts/p4_summary_fixture.py`), on one world's receiver timelines.

For each row and each BASE feature, over the causal window of the last WINDOW messages of the same session
(run, receiver, sender_alias), current message included: `p4_std_<f>` (variability) and `p4_dmean_<f>` (current minus the
window mean). Like features.compute, the call must receive every row of each timeline in the world. A window shorter than
WINDOW at a session start uses the messages it has; NaN values are skipped.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .features import _lagged

WINDOW = 10
BASE = ["msg_spd", "msg_acl", "msg_dre", "rel_dist", "rel_closing_spd", "rel_spd", "rel_spd_diff", "rel_hed_diff_cos",
        "rel_bearing_sin", "rel_bearing_cos", "rel_delay", "ses_dt", "ses_dt_send", "ses_dt_skew", "ses_implied_spd",
        "ses_spd_resid", "ses_acl_resid", "ses_motion_hed_err", "ses_dhed", "ses_pos_pred_err", "ses_ddist_resid",
        "ses_ddre", "trf_rx_1s", "nbr_min_dist"]
FEATURES = [f"p4_std_{f}" for f in BASE] + [f"p4_dmean_{f}" for f in BASE]


def summarize(df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """df: the world rows passed to features.compute; features: its output (same index)."""
    session = df.groupby(["run", "receiver_id", "sender_alias"], sort=False).ngroup().to_numpy()
    order = np.lexsort((df["rcv_time_ns"].to_numpy(), session))
    g = session[order]
    inverse = np.empty(order.size, np.int64)
    inverse[order] = np.arange(order.size)
    out = {}
    with warnings.catch_warnings():  # all-NaN windows are expected
        warnings.simplefilter("ignore", RuntimeWarning)
        for name in BASE:
            values = features[name].to_numpy(np.float64)[order]
            window = _lagged(values, g, WINDOW)
            out[f"p4_std_{name}"] = np.nanstd(window, 0)[inverse]
            out[f"p4_dmean_{name}"] = (values - np.nanmean(window, 0))[inverse]
    frame = pd.DataFrame({name: out[name] for name in FEATURES}, index=df.index)
    return frame.where(np.isfinite(frame), np.nan).astype(np.float32)
