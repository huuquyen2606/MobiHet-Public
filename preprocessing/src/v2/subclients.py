"""Split the largest clients of a per-vehicle dataset into 5 sub-clients each (label-skew Dirichlet), so the total reaches a target.

Usage (env nckh, from repo root):
    python -m src.v2.subclients --data data/veremi-nextgen-5k --out data/veremi-nextgen-10k [--target 10000 --parts 5 --alpha 0.1 --workers 4]

Rule (owner 21/11/2026): sample count = rows of all folds. With N clients, the K largest are split into `parts` each and the
rest stay whole; K is the smallest number with (N − K) + parts·K ≥ target, the threshold is the size of the K-th largest client.
Each split parent draws, for every class c, p_c ~ Dir(alpha·1_parts) and gives sub-client k the share p_c[k] of its class-c rows
**in every fold separately** (train, val, test), so a sub-client's test follows its own train distribution and every row keeps
the fold of the parent's time cut. Within a (parent, fold, class) group rows are ordered by a seeded hash of the reception and
cut at round(n · cumsum(p_c)). A draw is rejected and redrawn (attempt + 1) until every sub-client has ≥ MIN_ROWS rows and at
least one `train` and one `test` row.
Output: same {train,test}/scenario=*/world=*/part-*.parquet layout and rows in the same order; `client_id` is the new id and
`parent_client_id` (inserted after it) the original one. New ids run over parents in original id order, sub-clients 0..parts−1.
`clients.parquet` (one row per new client, with counts), `dirichlet.parquet` (p per parent × class) and `split.json` describe it.
"""
from __future__ import annotations

import argparse
import glob
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import common as C

FOLDS = ("train", "val", "test")
HASH_KEY = ["client_id", "label", "sender_id", "message_id", "rcv_time_ns"]
SEED = 20261121
MAX_ATTEMPTS = 10_000


def files_of(data: Path) -> list[str]:
    return sorted(glob.glob(f"{data}/train/scenario=*/*/*.parquet") + glob.glob(f"{data}/test/scenario=*/*/*.parquet"))


def _keys(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frame = pq.read_table(path, columns=HASH_KEY + ["fold"]).to_pandas()
    fold = frame["fold"].map({f: i for i, f in enumerate(FOLDS)}).to_numpy(np.int8)
    x = C.row_hash(frame, HASH_KEY) ^ np.uint64(SEED)  # seeded splitmix64 of the reception key: order inside a group
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return frame["client_id"].to_numpy(np.int64), fold, frame["label"].to_numpy(np.int8), x ^ (x >> np.uint64(31))


def counts_ok(n: np.ndarray, p: np.ndarray, min_rows: int) -> tuple[bool, np.ndarray]:
    """n[fold, class] rows of a parent, p[class, part] → (accepted, rows[fold, class, part])."""
    ends = np.rint(n[:, :, None] * np.cumsum(p, 1)[None]).astype(np.int64)
    ends[:, :, -1] = n
    rows = np.diff(ends, axis=2, prepend=0)
    per = rows.sum(1)  # [fold, part]
    return bool((per.sum(0) >= min_rows).all() and (per[0] > 0).all() and (per[2] > 0).all()), rows


def _write(path: str, data: Path, out: Path, new_id: np.ndarray) -> int:
    target = out / Path(path).relative_to(data)
    if target.exists():
        return 0
    table = pq.read_table(path)
    at = table.column_names.index("client_id")
    parent = table.column("client_id")
    table = table.set_column(at, "client_id", pa.array(new_id, pa.int64()))
    table = table.add_column(at + 1, "parent_client_id", parent)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target.with_suffix(".tmp"), compression="zstd")
    target.with_suffix(".tmp").replace(target)
    return table.num_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", type=int, default=10_000)
    parser.add_argument("--parts", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    files = files_of(args.data)
    with ProcessPoolExecutor(args.workers) as pool:
        keys = list(pool.map(_keys, files))
    sizes = [len(k[0]) for k in keys]
    client, fold, label, order = (np.concatenate([k[i] for k in keys]) for i in range(4))
    del keys
    parents = pd.read_parquet(args.data / "clients.parquet").sort_values("client_id").reset_index(drop=True)
    n_clients, n_classes = len(parents), len(C.CLASSES)
    assert (parents.client_id.to_numpy() == np.arange(n_clients)).all()
    n = np.zeros((n_clients, len(FOLDS), n_classes), np.int64)
    np.add.at(n, (client, fold, label), 1)
    total = n.sum((1, 2))

    k_big = -(-(args.target - n_clients) // (args.parts - 1))  # smallest K with N − K + parts·K ≥ target
    threshold = int(np.sort(total)[::-1][k_big - 1])
    big = total >= threshold
    assert big.sum() == k_big, f"tie at threshold {threshold}: {big.sum()} clients ≥ it, need {k_big}"

    # Dirichlet draws with rejection, per parent
    p_all, attempts, rows_all = {}, {}, {}
    for parent in np.flatnonzero(big):
        for attempt in range(MAX_ATTEMPTS):
            p = np.random.default_rng([SEED, int(parent), attempt]).dirichlet([args.alpha] * args.parts, n_classes)
            assert np.isfinite(p).all()
            ok, rows = counts_ok(n[parent], p, C.MIN_ROWS)
            if ok:
                break
        else:
            raise RuntimeError(f"parent {parent}: no accepted draw in {MAX_ATTEMPTS}")
        p_all[parent], attempts[parent], rows_all[parent] = p, attempt, rows

    # new ids: parents in id order, sub-clients 0..parts−1
    width = np.where(big, args.parts, 1)
    first = np.concatenate([[0], np.cumsum(width)[:-1]])
    n_new = int(width.sum())

    # row → sub-client: rank inside (parent, fold, class) by hash order, cut at the cumulative ends
    sub = np.zeros(len(client), np.int64)
    is_big = big[client]
    idx = np.flatnonzero(is_big)
    srt = idx[np.lexsort((order[idx], label[idx], fold[idx], client[idx]))]
    g_c, g_f, g_l = client[srt], fold[srt], label[srt]
    start = np.r_[True, (g_c[1:] != g_c[:-1]) | (g_f[1:] != g_f[:-1]) | (g_l[1:] != g_l[:-1])]
    pos = np.arange(len(srt))
    rank = pos - np.maximum.accumulate(np.where(start, pos, 0))
    ends = np.zeros((n_clients, len(FOLDS), n_classes, args.parts), np.int64)
    for parent, rows in rows_all.items():
        ends[parent] = np.cumsum(rows, 2)
    sub[srt] = (rank[:, None] >= ends[g_c, g_f, g_l, :-1]).sum(1)
    new_id = first[client] + sub
    del srt, g_c, g_f, g_l, start, pos, rank, idx

    offsets = np.concatenate([[0], np.cumsum(sizes)])
    chunks = [new_id[offsets[i]:offsets[i + 1]] for i in range(len(files))]
    with ProcessPoolExecutor(args.workers) as pool:
        written = sum(pool.map(_write, files, [args.data] * len(files), [args.out] * len(files), chunks))

    # per-new-client table
    counts = np.zeros((n_new, len(FOLDS)), np.int64)
    np.add.at(counts, (new_id, fold), 1)
    rep = np.repeat(np.arange(n_clients), width)
    table = parents.iloc[rep].reset_index(drop=True).drop(columns="client_id")
    table.insert(0, "client_id", np.arange(n_new))
    table.insert(1, "parent_client_id", rep)
    table.insert(2, "sub", np.where(big[rep], np.arange(n_new) - first[rep], -1))
    table["rows"] = counts.sum(1)
    for i, f in enumerate(FOLDS):
        table[f] = counts[:, i]
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out / "clients.parquet", index=False)
    pd.DataFrame([{"parent_client_id": int(parent), "label": c, "attempt": attempts[parent],
                   **{f"p_{k}": float(p_all[parent][c, k]) for k in range(args.parts)}}
                  for parent in p_all for c in range(n_classes)]).to_parquet(args.out / "dirichlet.parquet", index=False)
    for name in ("scaler.json", "label_mapping.json"):
        if (args.data / name).exists():
            shutil.copyfile(args.data / name, args.out / name)
    C.write_json(args.out / "split.json", {
        "source": str(args.data), "seed": SEED, "alpha": args.alpha, "parts": args.parts, "target": args.target,
        "min_rows": C.MIN_ROWS, "count": "rows of all folds", "threshold_rows": threshold,
        "parents": n_clients, "parents_split": int(big.sum()), "parents_whole": int((~big).sum()), "clients": n_new,
        "rows": int(len(client)),
        "attempts": {"max": max(attempts.values()), "redrawn_parents": sum(a > 0 for a in attempts.values())},
        "sub_rows": {q: int(np.quantile(table.rows[table["sub"] >= 0], q / 100)) for q in (0, 1, 5, 50, 95, 100)},
        "sub_without_val": int(((table["sub"] >= 0) & (table.val == 0)).sum()),
    })
    print(open(args.out / "split.json").read(), "rows written this run", written)


if __name__ == "__main__":
    main()
