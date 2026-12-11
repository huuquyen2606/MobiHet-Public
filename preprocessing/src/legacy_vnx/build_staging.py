#!/usr/bin/env python3
"""Phase 1 - convert every per-receiver CAM log in data/ into Parquet shards.

The conversion is faithful: one output row per CAM message, no filtering and no
derived columns. Three things differ from the raw JSON:

  * ``sender.distance_to_road_edge`` is **kept** (it was dropped by the earlier
    pipeline). It is absent from the ``normal`` run only, and the multiclass
    build does not use ``normal`` - the benign class comes from the
    ``attacker == 0`` rows of ``trafficCongestionSybil``, which do carry it. So
    there is no benign-vs-attack missingness pattern left to leak.
  * The constant ``z`` component of every position vector is dropped. Its
    non-zero count is still tallied per shard, so a silent change to the data
    would show up rather than pass unnoticed.
  * ``orig_split`` becomes a column instead of a directory level, so one
    receiver's whole message stream lands in a single shard even when the
    source dataset spread it over Train/Validation/Test.

Usage:
    python script/preprocessed/build_staging.py --workers 5
    python script/preprocessed/build_staging.py --scenario highway_2   # pilot
    python script/preprocessed/build_staging.py --verify-only
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import orjson
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vnx_common import (  # noqa: E402
    PARQUET_COMPRESSION,
    PARQUET_COMPRESSION_LEVEL,
    PARQUET_ROW_GROUP,
    RUNS,
    SCENARIOS,
    STAGING_DIR,
    ShardTask,
    atomic_write_json,
    clear_partials,
    filter_shards,
    load_source_files,
    plan_shards,
)

MOTION_FIELDS = ("spd", "spd_noise", "acl", "acl_noise", "hed", "hed_noise")

STAGING_SCHEMA = pa.schema(
    [
        ("receiver_id", pa.string()),
        ("sender_id", pa.string()),
        ("sender_alias", pa.int64()),
        ("message_id", pa.int32()),
        ("rcv_time_ns", pa.int64()),
        ("send_time_ns", pa.int64()),
        ("attacker", pa.int8()),
        ("orig_split", pa.string()),
        ("rcv_pos_x", pa.float64()),
        ("rcv_pos_y", pa.float64()),
        ("rcv_pos_noise_x", pa.float32()),
        ("rcv_pos_noise_y", pa.float32()),
        ("rcv_spd", pa.float32()),
        ("rcv_spd_noise", pa.float32()),
        ("rcv_acl", pa.float32()),
        ("rcv_acl_noise", pa.float32()),
        ("rcv_hed", pa.float32()),
        ("rcv_hed_noise", pa.float32()),
        ("rcv_profile", pa.string()),
        ("snd_pos_x", pa.float64()),
        ("snd_pos_y", pa.float64()),
        ("snd_pos_noise_x", pa.float32()),
        ("snd_pos_noise_y", pa.float32()),
        ("snd_spd", pa.float32()),
        ("snd_spd_noise", pa.float32()),
        ("snd_acl", pa.float32()),
        ("snd_acl_noise", pa.float32()),
        ("snd_hed", pa.float32()),
        ("snd_hed_noise", pa.float32()),
        ("snd_profile", pa.string()),
        ("snd_dist_road_edge", pa.float32()),
    ]
)


def _cast(values: list, dtype: pa.DataType, safe: bool = True) -> pa.Array:
    """Build an Arrow array from raw JSON scalars.

    The ``normal`` run serialises every scalar as a string while the 15 attack
    runs use native JSON numbers, so both have to survive one code path. Arrow's
    string -> numeric cast parses the text form, exponent notation included.
    """
    array = pa.array(values)
    if array.type == dtype:
        return array
    return array.cast(dtype, safe=safe)


def _split_xy(values: list, dtype: pa.DataType) -> tuple[pa.Array, pa.Array, pa.Array]:
    """Split ``"x,y,z"`` strings into three numeric arrays, vectorised in Arrow."""
    parts = pc.split_pattern(pa.array(values, pa.string()), ",")
    x = pc.list_element(parts, 0).cast(dtype, safe=False)
    y = pc.list_element(parts, 1).cast(dtype, safe=False)
    z = pc.list_element(parts, 2).cast(pa.float32(), safe=False)
    return x, y, z


def _minmax(column) -> tuple[float, float]:
    result = pc.min_max(column).as_py()
    return result["min"], result["max"]


def file_to_table(path: str, receiver_id: str, orig_split: str) -> tuple[pa.Table | None, int]:
    """Return ``(table, z_nonzero)`` for one per-receiver JSON log."""
    with open(path, "rb") as fh:
        records = orjson.loads(fh.read())
    n = len(records)
    if n == 0:
        return None, 0

    receivers = [m["receiver"] for m in records]
    senders = [m["sender"] for m in records]

    columns: dict[str, pa.Array] = {
        "receiver_id": pa.array([receiver_id] * n, pa.string()),
        "sender_id": pa.array([m["sender_id"] for m in records], pa.string()),
        "sender_alias": _cast([m["sender_alias"] for m in records], pa.int64()),
        "message_id": _cast([m["messageID"] for m in records], pa.int32()),
        "rcv_time_ns": _cast([m["rcvTime"] for m in records], pa.int64()),
        "send_time_ns": _cast([m["sendTime"] for m in records], pa.int64()),
        "orig_split": pa.array([orig_split] * n, pa.string()),
    }
    if "attacker" in records[0]:
        columns["attacker"] = _cast([m.get("attacker", 0) for m in records], pa.int8())
    else:
        columns["attacker"] = pa.array(np.zeros(n, np.int8))

    z_nonzero = 0
    for prefix, side in (("rcv", receivers), ("snd", senders)):
        x, y, z = _split_xy([s["pos"] for s in side], pa.float64())
        columns[f"{prefix}_pos_x"] = x
        columns[f"{prefix}_pos_y"] = y
        z_nonzero += pc.sum(pc.cast(pc.not_equal(z, 0.0), pa.int64())).as_py() or 0

        nx, ny, _ = _split_xy([s["pos_noise"] for s in side], pa.float32())
        columns[f"{prefix}_pos_noise_x"] = nx
        columns[f"{prefix}_pos_noise_y"] = ny

        for field in MOTION_FIELDS:
            columns[f"{prefix}_{field}"] = _cast([s[field] for s in side], pa.float32(), safe=False)
        columns[f"{prefix}_profile"] = pa.array([s["driversProfile"] for s in side], pa.string())

    # absent from the whole `normal` run, present everywhere else
    columns["snd_dist_road_edge"] = _cast(
        [s.get("distance_to_road_edge") for s in senders], pa.float32(), safe=False
    )

    table = pa.Table.from_arrays(
        [columns[name] for name in STAGING_SCHEMA.names], schema=STAGING_SCHEMA
    )
    return table, z_nonzero


def shard_paths(task: ShardTask) -> tuple[Path, Path]:
    """Data file plus its sidecar.

    The sidecar lives under ``_meta/`` rather than next to the Parquet file so
    that pyarrow.dataset can be pointed at the shard tree without tripping over
    non-Parquet files.
    """
    stem = task.stem()
    return (
        STAGING_DIR / task.relative_dir() / f"{stem}.parquet",
        STAGING_DIR / "_meta" / task.relative_dir() / f"{stem}.stats.json",
    )


def shard_done(task: ShardTask) -> bool:
    return all(p.exists() for p in shard_paths(task))


def process_shard(task: ShardTask) -> dict:
    parquet_path, stats_path = shard_paths(task)
    if shard_done(task):
        return {"skipped": True, **read_json(stats_path)}

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    stats = {
        "shard_id": task.shard_id,
        "scenario": task.scenario,
        "run": task.run,
        "n_files": len(task.files),
        "n_rows": 0,
        "n_attacker": 0,
        "z_nonzero": 0,
        "dre_null": 0,
        "min_rcv_time_ns": None,
        "max_rcv_time_ns": None,
        "rcv_x_min": None,
        "rcv_x_max": None,
        "rcv_y_min": None,
        "rcv_y_max": None,
        "receivers": {},
    }

    tmp_parquet = parquet_path.with_suffix(".parquet.part")
    writer = pq.ParquetWriter(
        tmp_parquet,
        STAGING_SCHEMA,
        compression=PARQUET_COMPRESSION,
        compression_level=PARQUET_COMPRESSION_LEVEL,
    )
    pending: list[pa.Table] = []
    pending_rows = 0

    def flush() -> None:
        nonlocal pending, pending_rows
        if not pending:
            return
        writer.write_table(pa.concat_tables(pending), row_group_size=PARQUET_ROW_GROUP)
        pending = []
        pending_rows = 0

    try:
        for source in task.files:
            table, z_nonzero = file_to_table(source.path, source.receiver_id, source.orig_split)
            if table is None:
                stats["receivers"].setdefault(source.receiver_id, 0)
                continue

            rows = table.num_rows
            stats["n_rows"] += rows
            stats["n_attacker"] += pc.sum(table["attacker"]).as_py() or 0
            stats["z_nonzero"] += z_nonzero
            stats["dre_null"] += table.column("snd_dist_road_edge").null_count
            stats["receivers"][source.receiver_id] = stats["receivers"].get(source.receiver_id, 0) + rows

            times = np.asarray(table.column("rcv_time_ns").combine_chunks(), dtype=np.int64)
            lo, hi = int(times.min()), int(times.max())
            stats["min_rcv_time_ns"] = lo if stats["min_rcv_time_ns"] is None else min(stats["min_rcv_time_ns"], lo)
            stats["max_rcv_time_ns"] = hi if stats["max_rcv_time_ns"] is None else max(stats["max_rcv_time_ns"], hi)

            for axis, key in (("rcv_pos_x", "rcv_x"), ("rcv_pos_y", "rcv_y")):
                vmin, vmax = _minmax(table.column(axis))
                cur_min, cur_max = stats[f"{key}_min"], stats[f"{key}_max"]
                stats[f"{key}_min"] = vmin if cur_min is None else min(cur_min, vmin)
                stats[f"{key}_max"] = vmax if cur_max is None else max(cur_max, vmax)

            pending.append(table)
            pending_rows += rows
            if pending_rows >= PARQUET_ROW_GROUP:
                flush()
        flush()
    finally:
        writer.close()

    os.replace(tmp_parquet, parquet_path)
    stats["bytes"] = parquet_path.stat().st_size
    atomic_write_json(stats_path, stats)
    return {"skipped": False, **stats}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--target-rows", type=int, default=500_000)
    parser.add_argument("--scenario", action="append", choices=SCENARIOS)
    parser.add_argument("--run", action="append", choices=RUNS)
    parser.add_argument("--limit", type=int, help="process at most N shards (smoke test)")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    files = load_source_files()
    if not files:
        parser.error("No receiver JSON logs found. Check VNX_RAW and the extracted dataset layout.")
    shards = plan_shards(files, args.target_rows)
    selected = filter_shards(shards, args.scenario, args.run)
    todo = [s for s in selected if not shard_done(s)]
    if args.limit:
        todo = todo[: args.limit]

    total_rows = sum(s.records for s in selected)
    done_rows = total_rows - sum(s.records for s in todo)
    print(
        f"planned {len(shards):,} shards over {len(files):,} files; selected {len(selected):,} "
        f"shards / {total_rows:,} rows; done {len(selected) - len(todo):,} "
        f"({done_rows / max(total_rows, 1):.1%} of rows); todo {len(todo):,}"
    )
    if args.verify_only:
        missing = [s for s in selected if not shard_done(s)]
        for shard in missing[:20]:
            print(f"  missing: {shard.relative_dir()}/{shard.stem()}")
        if len(missing) > 20:
            print(f"  ... and {len(missing) - 20:,} more")
        return 1 if missing else 0

    removed = clear_partials(STAGING_DIR)
    if removed:
        print(f"removed {removed} stale .part files")
    if not todo:
        print("nothing to do")
        return 0

    started = time.time()
    processed = 0
    todo_rows = sum(s.records for s in todo)
    with mp.get_context("fork").Pool(max(1, args.workers)) as pool:
        for index, result in enumerate(pool.imap_unordered(process_shard, todo, chunksize=1), 1):
            processed += result.get("n_rows", 0)
            elapsed = time.time() - started
            rate = processed / max(elapsed, 1e-9)
            eta = (todo_rows - processed) / rate if rate > 0 else 0
            print(
                f"[{index:>4}/{len(todo)}] {result['scenario']}/{result['run']} "
                f"shard {result['shard_id']:05d} rows={result.get('n_rows', 0):,} "
                f"| {processed:,} rows in {elapsed / 60:.1f} min "
                f"({rate:,.0f} rows/s, ETA {eta / 60:.1f} min)",
                flush=True,
            )
    print(f"done in {(time.time() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
