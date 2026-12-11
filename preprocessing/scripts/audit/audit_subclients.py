"""Audit a sub-client split (src/v2/subclients.py) against the dataset it came from.

Usage: python scripts/audit/audit_subclients.py <source dir> <split dir> <out.json>
Checks per file: same rows in the same order with every source column unchanged except `client_id`, which moved to
`parent_client_id`; each new id maps to one parent as in clients.parquet. Global: counts per new client and fold match
clients.parquet, ≥ 100 rows and ≥ 1 train and test row per client, parent totals preserved, label skew of sub-clients.
"""
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SRC, OUT_DIR, OUT = (Path(a) for a in sys.argv[1:4])
FOLDS = ("train", "val", "test")
clients = pd.read_parquet(OUT_DIR / "clients.parquet")
split = json.loads((OUT_DIR / "split.json").read_text())
parent_of = clients.parent_client_id.to_numpy()
files = sorted(glob.glob(f"{SRC}/train/scenario=*/*/*.parquet") + glob.glob(f"{SRC}/test/scenario=*/*/*.parquet"))
problems = []
n_new, n_cls = len(clients), 16
counts = np.zeros((n_new, len(FOLDS), n_cls), np.int64)
for path in files:
    rel = Path(path).relative_to(SRC)
    src, out = pq.read_table(path), pq.read_table(OUT_DIR / rel)
    at = src.column_names.index("client_id") + 1
    if out.column_names != src.column_names[:at] + ["parent_client_id"] + src.column_names[at:]:
        problems.append(f"columns {rel}")
    rest = [c for c in src.column_names if c != "client_id"]
    if not out.select(rest).equals(src.select(rest)):
        problems.append(f"rows/values differ {rel}")
    old, new = src.column("client_id").to_numpy(), out.column("client_id").to_numpy()
    if not (out.column("parent_client_id").to_numpy() == old).all() or not (parent_of[new] == old).all():
        problems.append(f"parent mapping {rel}")
    fold = pd.Series(out.column("fold").to_numpy(zero_copy_only=False)).map({f: i for i, f in enumerate(FOLDS)}).to_numpy()
    np.add.at(counts, (new, fold, out.column("label").to_numpy()), 1)

per_fold = counts.sum(2)
if not (per_fold == clients[list(FOLDS)].to_numpy()).all():
    problems.append("clients.parquet fold counts differ from data")
rows = per_fold.sum(1)
for name, bad in {"rows < 100": rows < 100, "no train": per_fold[:, 0] == 0, "no test": per_fold[:, 2] == 0}.items():
    if bad.any():
        problems.append(f"{name}: {int(bad.sum())} clients")
sub = clients["sub"].to_numpy() >= 0
share = counts.sum(1) / np.maximum(rows, 1)[:, None]  # label share per client


def q(x):
    return {p: round(float(np.quantile(x, p / 100)), 4) for p in (5, 50, 95)}


parent_rows = pd.Series(rows).groupby(parent_of).sum()
by_parent = np.zeros((parent_rows.size, n_cls), np.int64)
np.add.at(by_parent, parent_of, counts.sum(1))
split_parents = np.unique(parent_of[sub])
report = {
    "files": len(files), "rows": int(rows.sum()), "clients": n_new, "parents": int(parent_rows.size),
    "parents_split": int(clients.loc[sub, "parent_client_id"].nunique()), "threshold_rows": split["threshold_rows"],
    "problems": problems,
    "rows_per_client": {"whole": q(rows[~sub]), "sub": q(rows[sub])},
    "classes_present": {"whole": q((counts[~sub].sum(1) > 0).sum(1)), "sub": q((counts[sub].sum(1) > 0).sum(1)),
                        "split_parents": q((by_parent[split_parents] > 0).sum(1))},
    "max_class_share": {"whole": q(share[~sub].max(1)), "sub": q(share[sub].max(1))},
    "sub_without_val": int((sub & (per_fold[:, 1] == 0)).sum()),
    "label_fold_counts": {f"{c}/{FOLDS[f]}": int(counts[:, f, c].sum()) for c in range(n_cls) for f in range(3)},
}
Path(OUT).write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "label_fold_counts"}, indent=1))
