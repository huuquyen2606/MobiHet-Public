"""Normalisation, the last step (split → features → selection → scale): fit on fold = train only, then transform every fold.

Usage (env nckh, from repo root):
    python -m src.v2.scale fit --data data/v3 --extra data/v3-map --features <features.json> --out data/scaler.json
    python -m src.v2.scale apply --data data/v3 --extra data/v3-map --scaler data/scaler.json --out data/veremi-nextgen-5k [--workers 4]
`features.json` is a JSON list of feature names; `--extra` dirs are row-aligned sidecars with the same relative paths.

Transform per feature: CDF → standard normal. The CDF is a histogram of sign(x)·log1p(|x|/UNIT) on BINS fixed bins; in FL each
client uploads its histogram once (BINS counts per feature) and the server sums them. A sum does not depend on how rows are
grouped, so `fit` sums per-file histograms and gets exactly the federated result. z = Φ⁻¹(clip(u)) with u the mid-rank of the
value's bin, (F(bin start) + F(bin end)) / 2: a value repeated on many rows (a count that is mostly 0) maps to the middle of its
mass, not to its edge. A bin never seen in train takes F at that point.
NaN becomes 0; one `<name>_nan` indicator per distinct NaN pattern on train (features that are NaN on exactly the same rows,
e.g. every session feature at a session start, share the indicator of the first such feature).
`apply` keeps the id/label/fold columns and writes the same {train,test}/scenario=*/world=*/part-*.parquet layout, float32.
"""
from __future__ import annotations

import argparse
import glob
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import ndtri

from . import common as C

KEEP = ["scenario", "world", "run", "client_id", "fold", "label", "receiver_id", "sender_id", "message_id", "rcv_time_ns"]
# sign(x)·log1p(|x|/UNIT) on [−LIMIT, LIMIT]: bins 0.37 % of |x| wide for 1e-5 ≲ |x| ≲ 1e7 (delays are ~1e-3 s, distances ~1e3 m)
BINS, LIMIT, UNIT = 16384, 30.0, 1e-6
U_CLIP = 1e-4  # z within ±3.72


def _bin(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x)  # NaN rows are masked by the caller
    s = np.sign(x) * np.log1p(np.abs(x) / UNIT)
    return np.clip(np.floor((s + LIMIT) * (BINS / (2 * LIMIT))), 0, BINS - 1).astype(np.int64)


def histogram(x: np.ndarray) -> np.ndarray:
    """BINS counts of the non-NaN values: what one client uploads per feature."""
    return np.bincount(_bin(x[~np.isnan(x)]), minlength=BINS)


def cdf_table(counts: np.ndarray) -> dict:
    """Summed histogram → occupied bins and the CDF at each one's end (sparse)."""
    bins = np.flatnonzero(counts)
    return {"bins": bins.tolist(), "cdf": (np.cumsum(counts[bins]) / counts.sum()).round(7).tolist()}


def to_normal(x: np.ndarray, table: dict, u_clip: float = U_CLIP) -> np.ndarray:
    bins, cdf = np.asarray(table["bins"]), np.asarray(table["cdf"])
    b = _bin(x)
    i = np.searchsorted(bins, b)
    before = np.where(i > 0, cdf[np.maximum(i - 1, 0)], 0.0)  # F at the start of x's bin
    seen = (i < bins.size) & (bins[np.minimum(i, bins.size - 1)] == b)
    u = np.where(seen, (before + cdf[np.minimum(i, bins.size - 1)]) / 2, before)
    return ndtri(np.clip(u, u_clip, 1 - u_clip))


def _read(path: str, data: Path, extra: list[Path], columns: list[str]) -> pd.DataFrame:
    """Columns from the dataset file and its row-aligned sidecars."""
    rel = Path(path).relative_to(data)
    parts, wanted = [], set(columns)
    for root in [data, *extra]:
        names = [c for c in pq.read_schema(root / rel).names if c in wanted]
        if names:
            parts.append(pq.read_table(root / rel, columns=names).to_pandas())
            wanted -= set(names)
    assert not wanted, f"missing columns {sorted(wanted)} for {rel}"
    return pd.concat(parts, axis=1)[columns]


def fit(data: Path, extra: list[Path], features: list[str], out: Path) -> None:
    files = sorted(glob.glob(f"{data}/train/scenario=*/*/*.parquet"))
    counts = np.zeros((len(features), BINS), np.int64)
    nan_rows = np.zeros(len(features), np.int64)
    same_mask = np.ones((len(features), len(features)), bool)  # same_mask[i, j]: NaN rows of i == NaN rows of j so far
    rows = 0
    for path in files:
        frame = _read(path, data, extra, ["fold", *features])
        frame = frame[frame.fold == "train"]
        rows += len(frame)
        x = frame[features].to_numpy(np.float64)
        isnan = np.isnan(x)
        nan_rows += isnan.sum(0)
        for i, j in zip(*np.nonzero(np.triu(same_mask, 1))):
            same_mask[i, j] = same_mask[j, i] = np.array_equal(isnan[:, i], isnan[:, j])
        for i in range(len(features)):
            counts[i] += histogram(x[:, i])
    stats, indicator = {}, {}
    for i, name in enumerate(features):
        stats[name] = {**cdf_table(counts[i]), "nan_fraction": float(nan_rows[i] / rows)}
        if nan_rows[i]:
            first = next(j for j in range(i + 1) if nan_rows[j] and same_mask[i, j])
            indicator[name] = f"{features[first]}_nan"
    C.write_json(out, {"fit_on": "fold == train", "train_rows": rows, "transform": "mid-rank histogram CDF → Φ⁻¹, NaN → 0",
                       "federated": f"sum of per-client histograms of sign(x)·log1p(|x|/{UNIT}), {BINS} bins on [−{LIMIT}, {LIMIT}]",
                       "bins": BINS, "limit": LIMIT, "unit": UNIT,
                       "u_clip": U_CLIP, "order": features, "nan_indicator": indicator, "features": stats})


def transform(frame: pd.DataFrame, scaler: dict) -> pd.DataFrame:
    cols = {c: frame[c] for c in KEEP}
    for name in scaler["order"]:
        x = frame[name].to_numpy(np.float64)
        cols[name] = np.where(np.isnan(x), 0.0, to_normal(x, scaler["features"][name], scaler["u_clip"])).astype(np.float32)
    for name in scaler["order"]:
        flag = scaler["nan_indicator"].get(name)
        if flag and flag not in cols:
            cols[flag] = frame[name].isna().to_numpy(np.float32)
    return pd.DataFrame(cols)


def _apply_one(path: str, data: Path, extra: list[Path], scaler: dict, out: Path) -> int:
    target = out / Path(path).relative_to(data)
    if target.exists():
        return 0
    frame = _read(path, data, extra, KEEP + list(scaler["features"]))
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(transform(frame, scaler), preserve_index=False), target.with_suffix(".tmp"), compression="zstd")
    target.with_suffix(".tmp").replace(target)
    return len(frame)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fit", "apply"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--extra", type=Path, nargs="*", default=[])
    parser.add_argument("--features", type=Path)
    parser.add_argument("--scaler", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "fit":
        fit(args.data, args.extra, json.loads(args.features.read_text()), args.out)
        return
    scaler = json.loads(args.scaler.read_text())
    files = sorted(glob.glob(f"{args.data}/train/scenario=*/*/*.parquet") + glob.glob(f"{args.data}/test/scenario=*/*/*.parquet"))
    n = len(files)
    with ProcessPoolExecutor(args.workers) as pool:
        total = sum(pool.map(_apply_one, files, [args.data] * n, [args.extra] * n, [scaler] * n, [args.out] * n))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scaler.json").write_text(json.dumps(scaler, indent=1))
    print("rows written this run", total)


if __name__ == "__main__":
    main()
