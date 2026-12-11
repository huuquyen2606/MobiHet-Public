"""Build dataset v2 from the VeReMi NextGen staging parquet. Design: docs/research/dataset-v2-pipeline.md.

Usage (env nckh, from repo root):
    python -m src.v2.build --out <dir> [--scenario highway_2 ...] [--passes 0 1 2 3 4]
Each pass is resumable: finished outputs are skipped.
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import common as C
from .ego import Track, save_track, vehicle
from .features import FEATURES, GROUPS, compute

META = ["scenario", "run", "receiver_id", "sender_id", "sender_alias", "message_id", "rcv_time_ns", "send_time_ns", "world"]
RAW_TOTALS = {"rows": 208_500_241, "attacker": 41_851_075, "files": 97_760, "archives": 64}


def pass0(out: Path) -> None:
    rows = attacker = files = 0
    archives = set()
    for path in glob.glob(f"{C.STAGING}/_meta/*/*/*.stats.json"):
        s = json.loads(Path(path).read_text())
        rows, attacker, files = rows + s["n_rows"], attacker + s["n_attacker"], files + s["n_files"]
        assert s["z_nonzero"] == 0
        archives.add((s["scenario"], s["run"]))
    got = {"rows": rows, "attacker": attacker, "files": files, "archives": len(archives)}
    assert got == RAW_TOTALS, got
    C.write_json(out / "pass0.json", got)


def pass1(out: Path, scenario: str) -> None:
    """Index `normal`; for each benign reception, the smallest world score among worlds where it is unmanipulated.

    Also saves the receivers' own trajectories (ego.save_track)."""
    save_track(out, scenario)
    target = out / "pass1" / f"{scenario}.npz"
    if target.exists():
        return
    keys, grid_a, grid_b = [], [], []
    for path in C.shards(scenario, "normal"):
        frame = C.with_run(pq.read_table(path, columns=[*C.KEY[1:], *C.CONTENT, "orig_split"]).to_pandas())
        keys.append(C.row_hash(frame, C.KEY))
        a, b = C.content_hashes(frame)
        grid_a.append(a)
        grid_b.append(b)
    key = np.concatenate(keys)
    order = np.argsort(key)
    key, grid_a, grid_b = key[order], np.concatenate(grid_a)[order], np.concatenate(grid_b)[order]
    assert (np.diff(key) > 0).all(), "normal reception key not unique"
    best = np.full(key.size, np.iinfo(np.uint64).max, np.uint64)
    stats = {}
    for world in C.WORLDS:
        counts = Counter()
        for path in C.shards(scenario, world):
            frame = C.with_run(pq.read_table(path, columns=[*C.KEY[1:], *C.CONTENT, "orig_split", "attacker"]).to_pandas())
            counts["attacker"] += int((frame.attacker == 1).sum())
            frame = frame[frame.attacker == 0]
            kh = C.row_hash(frame, C.KEY)
            a, b = C.content_hashes(frame)
            pos = np.minimum(np.searchsorted(key, kh), key.size - 1)
            found = key[pos] == kh
            clean = found & ((grid_a[pos] == a) | (grid_b[pos] == b))
            counts.update(benign_candidate=int(clean.sum()), ambiguous=int((found & ~clean).sum()), missing=int((~found).sum()))
            np.minimum.at(best, pos[clean], C.world_score(kh[clean], world))
        stats[world] = dict(counts)
    stats["normal_rows"] = int(key.size)
    stats["benign_without_clean_world"] = int((best == np.iinfo(np.uint64).max).sum())
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, key=key, best=best)
    C.write_json(target.with_suffix(".json"), stats)


def emitted(frame: pd.DataFrame, key: np.ndarray, best: np.ndarray, scenario: str, world: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Rows of one world shard that enter the dataset: attack rows and benign rows whose world score is the minimum."""
    emit = frame.attacker.to_numpy() == 1
    benign = ~emit
    kh = C.row_hash(frame[benign], C.KEY)
    pos = np.minimum(np.searchsorted(key, kh), key.size - 1)
    chosen = (key[pos] == kh) & (best[pos] == C.world_score(kh, world))
    emit[np.flatnonzero(benign)[chosen]] = True
    rows = frame.loc[emit].assign(scenario=scenario, world=world)
    rows["label"] = np.where(rows.attacker == 1, C.LABEL[world], 0).astype(np.int8)
    return emit, rows


def pass2(out: Path, scenario: str) -> None:
    """Features on each world timeline; emit attack rows and the selected benign copy.

    Rows received outside the receiver's lifetime are dropped first; receiver state comes from its trajectory (ego.py).
    """
    index = np.load(out / "pass1" / f"{scenario}.npz")
    key, best = index["key"], index["best"]
    track = Track(out, scenario)
    for world in C.WORLDS:
        for path in C.shards(scenario, world):
            target = out / "pass2" / f"scenario={scenario}" / f"world={world}" / Path(path).name
            if target.exists():
                continue
            frame, dropped = track.restrict(C.with_run(pq.read_table(path).to_pandas()))
            features = compute(frame)
            emit, rows = emitted(frame, key, best, scenario, world)
            C.write_json(target.with_suffix(".json"), {"emitted": int(emit.sum()), **dropped})
            table = pd.concat([rows[META + ["label"]], features.loc[emit]], axis=1)
            target.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(table, preserve_index=False), target.with_suffix(".tmp"), compression="zstd")
            target.with_suffix(".tmp").replace(target)


def _vehicle(frame: pd.DataFrame) -> np.ndarray:
    """(run, receiver) as one int64: receiver ids are `veh_<int>`; run test adds an offset."""
    return vehicle(frame["receiver_id"], frame["run"])


def pass3(out: Path, scenarios: list[str]) -> None:
    """Per-vehicle 80/20 time cut, val fold inside train, ≥ MIN_ROWS filter; write train/ and test/.

    Clients never cross scenarios, so each scenario is planned on its own to bound memory. Client ids are
    numbered over (scenario, run, receiver) of all requested scenarios.
    """
    plans = []
    for scenario in scenarios:
        files = sorted(glob.glob(f"{out}/pass2/scenario={scenario}/*/*.parquet"))
        vehicle, times = [], []
        for path in files:
            part = pq.read_table(path, columns=["run", "receiver_id", "rcv_time_ns"]).to_pandas()
            vehicle.append(_vehicle(part))
            times.append(part["rcv_time_ns"].to_numpy())
        vehicle, times = np.concatenate(vehicle), np.concatenate(times)
        order = np.lexsort((times, vehicle))
        vehicle, times = vehicle[order], times[order]
        starts = np.flatnonzero(np.r_[True, vehicle[1:] != vehicle[:-1]])
        for start, end in zip(starts, np.r_[starts[1:], vehicle.size]):
            t = times[start:end]
            if t.size < C.MIN_ROWS:
                continue
            test_from = t[int(C.TRAIN_FRACTION * t.size)]
            train = t[t < test_from]
            val_from = train[int((1 - C.VAL_FRACTION_OF_TRAIN) * train.size)] if train.size else test_from
            plans.append((scenario, int(vehicle[start]), test_from, val_from))
    plan = pd.DataFrame(plans, columns=["scenario", "vehicle", "test_from", "val_from"])
    plan = plan.sort_values(["scenario", "vehicle"], ignore_index=True)
    plan["run"] = np.where(plan.vehicle >= 1 << 32, "test", "trainval")
    plan["receiver_id"] = "veh_" + (plan.vehicle % (1 << 32)).astype(str)
    plan["client_id"] = np.arange(len(plan))
    plan.to_parquet(out / "clients.parquet", index=False)
    lookup = plan.set_index(["scenario", "vehicle"])
    for path in sorted(p for s in scenarios for p in glob.glob(f"{out}/pass2/scenario={s}/*/*.parquet")):
        rel = Path(path).relative_to(out / "pass2")
        table = pq.read_table(path).to_pandas()
        table["vehicle"] = _vehicle(table)
        table = table.join(lookup[["client_id", "test_from", "val_from"]], on=["scenario", "vehicle"], how="inner")
        table = table.drop(columns=["vehicle"])
        test = table.rcv_time_ns >= table.test_from
        table["fold"] = np.where(test, "test", np.where(table.rcv_time_ns >= table.val_from, "val", "train"))
        table = table.drop(columns=["test_from", "val_from"])
        for split, part in (("train", table[~test]), ("test", table[test])):
            target = out / split / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(part, preserve_index=False), target, compression="zstd")


def pass4(out: Path) -> None:
    cols = ["scenario", "run", "receiver_id", "sender_id", "message_id", "rcv_time_ns", "label", "client_id", "fold"]
    labels, folds, per_client, benign_keys, by_fold = Counter(), Counter(), Counter(), [], {}
    for path in glob.glob(f"{out}/train/scenario=*/*/*.parquet") + glob.glob(f"{out}/test/scenario=*/*/*.parquet"):
        frame = pq.read_table(path, columns=cols).to_pandas()
        labels.update(frame.label.tolist())
        for f, part in frame.groupby("fold"):
            by_fold.setdefault(f, Counter()).update(part.label.tolist())
        folds.update(frame.fold.tolist())
        per_client.update(zip(frame.client_id.tolist(), frame.fold.tolist()))
        benign_keys.append(C.row_hash(frame[frame.label == 0], cols[:6]))
    benign_keys = np.concatenate(benign_keys)
    per_client = pd.Series(per_client).unstack(fill_value=0)
    per_client["n"] = per_client.sum(axis=1)
    frac_train = (per_client["train"] + per_client["val"]) / per_client["n"]
    report = {
        "rows": sum(labels.values()), "clients": int(per_client.shape[0]),
        "label_counts": {C.CLASSES[k]: v for k, v in sorted(labels.items())},
        "fold_counts": dict(folds),
        "benign_rows": int(benign_keys.size),
        "benign_duplicate_receptions": int(benign_keys.size - np.unique(benign_keys).size),
        "clients_without_test": int((per_client["test"] == 0).sum()),
        "label_share_by_fold": {f: {C.CLASSES[k]: round(v / folds[f], 4) for k, v in sorted(by_fold[f].items())} for f in by_fold},
        "dropped_rows": dict(sum((Counter(json.loads(Path(p).read_text())) for p in glob.glob(f"{out}/pass2/scenario=*/*/*.json")), Counter())),
        "client_train_fraction_p1_p50_p99": np.percentile(frac_train, [1, 50, 99]).round(4).tolist(),
        "features": FEATURES, "groups": GROUPS,
    }
    C.write_json(out / "audit.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("features", "groups")}, indent=1, default=int))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenario", nargs="*", default=list(C.SCENARIOS))
    parser.add_argument("--passes", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for number in args.passes:
        start = time.time()
        if number == 0:
            pass0(args.out)
        elif number in (1, 2):
            for scenario in args.scenario:
                (pass1 if number == 1 else pass2)(args.out, scenario)
        elif number == 3:
            pass3(args.out, args.scenario)
        elif number == 4:
            pass4(args.out)
        print(f"pass {number} done in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
