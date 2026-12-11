"""Audit a scaled dataset (src/v2/scale.py apply) against the dataset it came from.

Usage: python scripts/audit/audit_scaled.py <source dataset dir> <scaled dir> <out.json>
Checks per file: same rows and reception keys as the source, all scaled columns finite; per feature on fold = train: mean, std,
min, max, share of rows at the clip bound. Also label × fold counts and the column list.
"""
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SRC, SCALED, OUT = (Path(a) for a in sys.argv[1:4])
KEY = ["client_id", "receiver_id", "sender_id", "message_id", "rcv_time_ns", "label", "fold"]
scaler = json.loads((SCALED / "scaler.json").read_text())
files = sorted(glob.glob(f"{SRC}/train/scenario=*/*/*.parquet") + glob.glob(f"{SRC}/test/scenario=*/*/*.parquet"))
columns = None
sums = sq = None
lo = hi = at_bound = None
n_train, counts, bad = 0, Counter(), []
for path in files:
    rel = Path(path).relative_to(SRC)
    t = pq.read_table(SCALED / rel)
    if columns is None:
        columns = t.column_names
        values = [c for c in columns if c not in scaler["order"] and c.endswith("_nan")] + scaler["order"]
    if not t.select(KEY).equals(pq.read_table(path, columns=KEY)):
        bad.append(str(rel))
    counts.update(zip(t.column("label").to_pylist(), t.column("fold").to_pylist()))
    x = np.stack([t.column(c).to_numpy() for c in values], 1).astype(np.float64)
    if not np.isfinite(x).all():
        bad.append(f"non-finite {rel}")
    x = x[t.column("fold").to_numpy(zero_copy_only=False) == "train"]
    if sums is None:
        sums, sq = np.zeros(len(values)), np.zeros(len(values))
        lo, hi, at_bound = np.full(len(values), np.inf), np.full(len(values), -np.inf), np.zeros(len(values))
    n_train += len(x)
    sums += x.sum(0)
    sq += (x ** 2).sum(0)
    if len(x):
        lo, hi = np.minimum(lo, x.min(0)), np.maximum(hi, x.max(0))
        at_bound += (np.abs(x) >= 3.71).sum(0)  # Φ⁻¹(1 − u_clip) ≈ 3.72 for u_clip = 1e-4
mean = sums / n_train
report = {
    "files": len(files), "rows": sum(counts.values()), "train_rows": n_train, "columns": columns, "problems": bad,
    "label_fold_counts": {f"{label}/{fold}": n for (label, fold), n in sorted(counts.items())},
    "train_stats": {c: {"mean": round(float(mean[i]), 4), "std": round(float(np.sqrt(sq[i] / n_train - mean[i] ** 2)), 4),
                        "min": round(float(lo[i]), 3), "max": round(float(hi[i]), 3),
                        "at_clip": round(float(at_bound[i] / n_train), 5)} for i, c in enumerate(values)},
}
Path(OUT).write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps({k: report[k] for k in ("files", "rows", "train_rows", "problems")}, default=str))
