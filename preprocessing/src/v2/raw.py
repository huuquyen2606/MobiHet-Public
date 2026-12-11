"""Export a feature build (v3) with the raw staging columns instead of features: same rows, clients and folds.

Usage (env nckh, from repo root):
    python -m src.v2.raw --v2 data/v3 --out data/v3-raw [--workers 6]
Re-runs the pass-2 row selection (lifetime filter, pass1 index) and the pass-3 cut (clients.parquet) of an existing build,
adds the rebuilt receiver state (`ego_*`, ego.py) next to the raw `rcv_*` fields,
writes <out>/{train,test}/<scenario>/<world>/part-*.parquet (plain directory names: the files carry `scenario` and
`world` columns, which hive-style names would clash with), and checks every file against the matching file of that build: identical (run, receiver, sender, message, rcv_time, label, client, fold) rows. Resumable.
"""
from __future__ import annotations

import argparse
import glob
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import common as C
from .build import _vehicle, emitted
from .ego import EGO, Track

FRONT = ["scenario", "world", "run", "client_id", "fold", "label"]
CHECK = ["run", "receiver_id", "sender_id", "message_id", "rcv_time_ns", "label", "client_id", "fold"]


def export(v2: Path, out: Path, scenario: str, world: str, path: str) -> tuple[str, int]:
    rel = Path(f"scenario={scenario}") / f"world={world}" / Path(path).name
    mine_rel = Path(scenario) / world / Path(path).name
    if (out / "train" / mine_rel).exists():
        return str(mine_rel), -1
    index = np.load(v2 / "pass1" / f"{scenario}.npz")
    plan = pd.read_parquet(v2 / "clients.parquet").query("scenario == @scenario").set_index("vehicle")
    frame, _ = Track(v2, scenario).restrict(C.with_run(pq.read_table(path).to_pandas()))
    _, rows = emitted(frame, index["key"], index["best"], scenario, world)
    rows = rows.join(plan[["client_id", "test_from", "val_from"]], on=_vehicle(rows), how="inner")
    test = rows.rcv_time_ns >= rows.test_from
    rows["fold"] = np.where(test, "test", np.where(rows.rcv_time_ns >= rows.val_from, "val", "train"))
    rows = rows[FRONT + [c for c in frame.columns if c not in ("run", *EGO)] + EGO]
    for split, part in (("test", rows[test]), ("train", rows[~test])):  # train last: its presence marks done
        reference = pq.read_table(v2 / split / rel, columns=CHECK).to_pandas()
        mine = part[CHECK].sort_values(CHECK[:5], ignore_index=True)
        assert mine.equals(reference.sort_values(CHECK[:5], ignore_index=True)), (split, rel)
        target = out / split / mine_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(part, preserve_index=False), target.with_suffix(".tmp"), compression="zstd")
        target.with_suffix(".tmp").replace(target)
    return str(mine_rel), len(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    jobs = [(s, w, p) for s in C.SCENARIOS for w in C.WORLDS for p in C.shards(s, w)]
    expected = len(glob.glob(f"{args.v2}/train/scenario=*/*/*.parquet"))
    assert len(jobs) == expected, (len(jobs), expected)
    total = 0
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(export, args.v2, args.out, *job) for job in jobs]
        for done, future in enumerate(futures, 1):
            rel, n = future.result()
            total += max(n, 0)
            print(f"{done}/{len(jobs)} {rel} {n}", flush=True)
    print("rows written this run", total)


if __name__ == "__main__":
    main()
