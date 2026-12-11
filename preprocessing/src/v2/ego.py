"""Receiver ("ego") state from the receiver's own trajectory in `normal`, and its lifetime.

In the raw VeReMi NextGen logs, attack rows of six classes carry a wrong `receiver.pos`, and most Sybil rows are logged
after the receiver has left the simulation (evidence: docs/research/evidence/rcv-pos-consistency-*.json). A real receiver
always knows its own state, so features use the state rebuilt here: the receiver's own broadcasts and receptions in
`normal` (mobility is identical in every world), nearest point in time, dead-reckoned with its speed and heading.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import common as C

LIFE_MARGIN_NS = 1_000_000_000
SPAN = 1e5  # seconds; separates vehicles on one float time axis
EGO = ["ego_pos_x", "ego_pos_y", "ego_spd", "ego_hed"]


def vehicle(ids: pd.Series, runs: pd.Series) -> np.ndarray:
    """(run, vehicle) as one int64: ids are `veh_<int>`; run test adds an offset."""
    number = ids.str.slice(4).astype(np.int64).to_numpy()
    return number + np.where(runs.to_numpy() == "test", 1 << 32, 0)


def save_track(out: Path, scenario: str) -> None:
    target = out / "pass1" / f"{scenario}_track.parquet"
    if target.exists():
        return
    columns = ["receiver_id", "sender_id", "message_id", "rcv_time_ns", "send_time_ns", "orig_split", "rcv_pos_x",
               "rcv_pos_y", "rcv_spd", "rcv_hed", "snd_pos_x", "snd_pos_y", "snd_spd", "snd_hed"]
    parts = []
    for path in C.shards(scenario, "normal"):
        f = C.with_run(pq.read_table(path, columns=columns).to_pandas())
        parts.append(pd.DataFrame({"vehicle": vehicle(f.receiver_id, f.run), "t": f.rcv_time_ns.to_numpy(),
                                   "x": f.rcv_pos_x, "y": f.rcv_pos_y, "spd": f.rcv_spd, "hed": f.rcv_hed}))
        own = f.drop_duplicates(["run", "sender_id", "message_id", "send_time_ns"])
        parts.append(pd.DataFrame({"vehicle": vehicle(own.sender_id, own.run), "t": own.send_time_ns.to_numpy(),
                                   "x": own.snd_pos_x, "y": own.snd_pos_y, "spd": own.snd_spd, "hed": own.snd_hed}))
    track = pd.concat(parts, ignore_index=True).drop_duplicates(["vehicle", "t"]).sort_values(["vehicle", "t"], ignore_index=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    track.to_parquet(target, index=False)


class Track:
    def __init__(self, out: Path, scenario: str):
        frame = pd.read_parquet(out / "pass1" / f"{scenario}_track.parquet")
        self.vehicle = frame.vehicle.to_numpy()
        self.t = frame.t.to_numpy()
        self.x, self.y, self.spd, self.hed = (frame[c].to_numpy(np.float64) for c in ("x", "y", "spd", "hed"))
        starts = np.flatnonzero(np.r_[True, self.vehicle[1:] != self.vehicle[:-1]])
        self.ids, self.lo, self.hi = self.vehicle[starts], starts, np.r_[starts[1:], self.vehicle.size]
        rank = np.repeat(np.arange(starts.size), self.hi - self.lo)
        self.axis = rank * SPAN + self.t / 1e9

    def restrict(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Rows received while the receiver exists, with its rebuilt state in EGO columns; counts of dropped rows."""
        veh, t = vehicle(frame.receiver_id, frame.run), frame.rcv_time_ns.to_numpy()
        k = np.minimum(np.searchsorted(self.ids, veh), self.ids.size - 1)
        known = self.ids[k] == veh
        alive = known & (t >= self.t[self.lo[k]] - LIFE_MARGIN_NS) & (t <= self.t[self.hi[k] - 1] + LIFE_MARGIN_NS)
        attack = frame.attacker.to_numpy() == 1
        dropped = {"attack_outside_life": int((attack & known & ~alive).sum()), "benign_outside_life": int((~attack & known & ~alive).sum()),
                   "attack_no_track": int((attack & ~known).sum()), "benign_no_track": int((~attack & ~known).sum())}
        frame, k, t = frame.loc[alive].copy(), k[alive], t[alive]
        i = np.searchsorted(self.axis, k * SPAN + t / 1e9)
        before, after = np.maximum(i - 1, self.lo[k]), np.minimum(i, self.hi[k] - 1)
        j = np.where(np.abs(self.t[after] - t) < np.abs(self.t[before] - t), after, before)
        dt = (t - self.t[j]) / 1e9
        rad = np.radians(self.hed[j])
        frame["ego_pos_x"] = self.x[j] + self.spd[j] * np.sin(rad) * dt
        frame["ego_pos_y"] = self.y[j] + self.spd[j] * np.cos(rad) * dt
        frame["ego_spd"], frame["ego_hed"] = self.spd[j], self.hed[j]
        return frame, dropped
