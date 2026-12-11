"""Shared constants and helpers for the VeReMi NextGen multiclass pipeline.

Layout of the pipeline (all scripts live next to this one):

    build_staging.py    data/**.json                 -> centralized/_staging
    split_dataset.py    centralized/_staging         -> centralized/{train,test}
    preprocess_train.py centralized/train            -> centralized/train_processed
    export_samples.py   centralized/{train,test}     -> centralized/sample/*.csv

Every phase is restartable. Work is cut into shards; a shard is written to a
``.part`` file and renamed with ``os.replace`` only after it is complete, and it
counts as finished only when both its data file and its ``.stats.json`` sidecar
exist. Re-running a phase therefore skips whatever already landed.

Class design (see data_preprocessed.md section 2 for the evidence):

* 16 classes = ``benign`` + the 15 attack types.
* The benign class is taken **once**, from the ``attacker == 0`` rows of
  ``trafficCongestionSybil``. Those rows are byte-identical to the ``normal``
  run on all 26 payload columns in all 4 scenarios, they cover 100% of it, and
  unlike ``normal`` they carry ``sender.distance_to_road_edge``.
* An attack class is the ``attacker == 1`` rows of its own run. Rows that are
  falsified but labelled ``attacker == 0`` (3,338,358 of them) belong to
  neither class and are dropped.
"""

from __future__ import annotations

import json
import os
import sqlite3

import orjson
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("VNX_RAW", ROOT / "data"))
CACHE_DB = ROOT / "script" / ".cache" / "analysis.sqlite3"

CENTRALIZED_DIR = Path(os.environ.get("VNX_WORK", ROOT / "centralized"))
STAGING_DIR = CENTRALIZED_DIR / "_staging"
TRAIN_DIR = CENTRALIZED_DIR / "train"
TEST_DIR = CENTRALIZED_DIR / "test"
PROCESSED_DIR = CENTRALIZED_DIR / "train_processed"
SAMPLE_DIR = CENTRALIZED_DIR / "sample"
MANIFEST_DIR = CENTRALIZED_DIR / "manifest"

CONFIG_PATH = MANIFEST_DIR / "split_config.json"
TIME_SPLIT_PATH = MANIFEST_DIR / "time_split.json"
LABEL_MAP_PATH = MANIFEST_DIR / "label_mapping.json"
FEATURE_SCHEMA_PATH = MANIFEST_DIR / "feature_schema.json"
SCALER_PATH = MANIFEST_DIR / "scaler.json"

SCENARIOS = ("highway_2", "highway_7", "urban_2", "urban_7")
ORIG_SPLITS = ("Train", "Validation", "Test")
NORMAL_RUN = "normal"
ATTACK_RUNS = (
    "accelerationMultiplication",
    "constantPositionOffset",
    "constantSpeedOffset",
    "dataReplay",
    "dosAttack",
    "feignedBraking",
    "positionMirroring",
    "randomPositionOffset",
    "randomSpeedOffset",
    "reversedHeading",
    "suddenConstantSpeed",
    "suddenStop",
    "timeDelayAttack",
    "trafficCongestionSybil",
    "zeroSpeedReport",
)
RUNS = (NORMAL_RUN,) + ATTACK_RUNS

BENIGN_CLASS = "benign"
#: The run that donates the benign class. Its ``attacker == 0`` rows equal the
#: whole ``normal`` run, and unlike ``normal`` they carry distance_to_road_edge.
BENIGN_DONOR_RUN = "trafficCongestionSybil"

CLASSES = (BENIGN_CLASS,) + ATTACK_RUNS
LABELS = {name: index for index, name in enumerate(CLASSES)}

#: Fraction of each class (earliest messages by simulation time) used for train.
TRAIN_FRACTION = 0.80

PARQUET_COMPRESSION = "zstd"
PARQUET_COMPRESSION_LEVEL = 3
PARQUET_ROW_GROUP = 131_072

#: Never feed these to a model: they identify a record or key a partition.
ID_COLUMNS = (
    "receiver_id",
    "sender_id",
    "sender_alias",
    "message_id",
    "rcv_time_ns",
    "send_time_ns",
    "orig_split",
    "source_run",
    "t_rel_s",
)
LABEL_COLUMNS = ("label", "attack_type")


# --------------------------------------------------------------------------
# filesystem helpers
# --------------------------------------------------------------------------
def atomic_write_bytes(path: Path, payload: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "wb") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload) -> None:
    atomic_write_bytes(path, json.dumps(payload, indent=2, sort_keys=True).encode())


def read_json(path: Path):
    with open(path, "rb") as fh:
        return json.load(fh)


def clear_partials(directory: Path) -> int:
    """Delete ``*.part`` leftovers from a run that was interrupted mid-write."""
    if not directory.exists():
        return 0
    removed = 0
    for path in directory.rglob("*.part"):
        path.unlink()
        removed += 1
    return removed


def human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0:
            return f"{n:,.1f} {unit}"
        n /= 1024.0
    return f"{n:,.1f} PiB"


# --------------------------------------------------------------------------
# source file index and shard planning
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SourceFile:
    path: str
    scenario: str
    run: str
    orig_split: str
    receiver_id: str
    records: int
    size: int


@dataclass
class ShardTask:
    """One unit of Phase 1 work: a set of whole receiving vehicles.

    A receiver's three original-split files are always kept together in the
    same shard. That matters because the session and receive-rate features are
    computed per receiver, so a receiver must never be cut in half.
    """

    shard_id: int
    scenario: str
    run: str
    files: list[SourceFile] = field(default_factory=list)

    @property
    def records(self) -> int:
        return sum(f.records for f in self.files)

    def relative_dir(self) -> Path:
        return Path(f"scenario={self.scenario}") / f"run={self.run}"

    def stem(self) -> str:
        return f"part-{self.shard_id:05d}"


def load_source_files(cache_db: Path = CACHE_DB) -> list[SourceFile]:
    """Per-file record counts, from the analyze_dataset.py cache when present."""
    if cache_db.exists():
        con = sqlite3.connect(f"file:{cache_db}?mode=ro", uri=True)
        try:
            rows = con.execute(
                "SELECT path, scenario, subset, split, records, size "
                "FROM file_stats WHERE kind = 'archive'"
            ).fetchall()
        finally:
            con.close()
        files = [
            SourceFile(
                path=str(ROOT / path) if not os.path.isabs(path) else path,
                scenario=scenario,
                run=run,
                orig_split=orig_split,
                receiver_id=Path(path).stem,
                records=records,
                size=size,
            )
            for path, scenario, run, orig_split, records, size in rows
        ]
    else:
        files = []
        for scenario in SCENARIOS:
            for run in RUNS:
                for orig_split in ORIG_SPLITS:
                    directory = DATA_DIR / scenario / run / orig_split
                    if not directory.is_dir():
                        continue
                    for entry in os.scandir(directory):
                        if entry.name.endswith(".json"):
                            files.append(
                                SourceFile(
                                    path=entry.path,
                                    scenario=scenario,
                                    run=run,
                                    orig_split=orig_split,
                                    receiver_id=entry.name[:-5],
                                    records=len(orjson.loads(Path(entry.path).read_bytes())),
                                    size=entry.stat().st_size,
                                )
                            )
    files.sort(key=lambda f: (f.scenario, f.run, f.receiver_id, f.orig_split))
    return files


def plan_shards(
    files: Sequence[SourceFile],
    target_rows: int = 500_000,
    target_bytes: int = 512 * 1024 * 1024,
) -> list[ShardTask]:
    """Group files into shards of roughly ``target_rows``, receiver-atomic.

    Shard ids come from the sorted file list, so the plan is identical on every
    run and an interrupted phase resumes onto exactly the same shard boundaries.
    """
    by_receiver: dict[tuple[str, str, str], list[SourceFile]] = {}
    for source in files:
        by_receiver.setdefault((source.scenario, source.run, source.receiver_id), []).append(source)

    shards: list[ShardTask] = []
    current: ShardTask | None = None
    key = None
    rows = 0
    nbytes = 0
    for (scenario, run, _receiver), group in sorted(by_receiver.items()):
        group_rows = sum(f.records for f in group)
        group_bytes = sum(f.size for f in group)
        run_key = (scenario, run)
        full = current is not None and (rows >= target_rows or nbytes >= target_bytes)
        if current is None or run_key != key or full:
            current = ShardTask(len(shards), scenario, run)
            shards.append(current)
            key = run_key
            rows = 0
            nbytes = 0
        current.files.extend(group)
        rows += group_rows
        nbytes += group_bytes
    return shards


def filter_shards(
    shards: Iterable[ShardTask],
    scenarios: Sequence[str] | None = None,
    runs: Sequence[str] | None = None,
) -> list[ShardTask]:
    result = []
    for shard in shards:
        if scenarios and shard.scenario not in scenarios:
            continue
        if runs and shard.run not in runs:
            continue
        result.append(shard)
    return result


# --------------------------------------------------------------------------
# per-scenario origins for relative time / relative position
# --------------------------------------------------------------------------
def build_config(cache_db: Path = CACHE_DB) -> dict:
    con = sqlite3.connect(f"file:{cache_db}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT scenario, MIN(min_rcv), MAX(max_rcv), MIN(min_x), MAX(max_x), "
            "       MIN(min_y), MAX(max_y), SUM(records) "
            "FROM file_stats WHERE kind = 'archive' GROUP BY scenario"
        ).fetchall()
    finally:
        con.close()
    scenarios = {}
    for scenario, t_min, t_max, x_min, x_max, y_min, y_max, records in rows:
        scenarios[scenario] = {
            "t0_ns": int(t_min),
            "t_min_ns": int(t_min),
            "t_max_ns": int(t_max),
            # floored well below the observed extent so the origin is stable
            "x0": float(int(x_min // 1000) * 1000),
            "y0": float(int(y_min // 1000) * 1000),
            "x_min": float(x_min),
            "x_max": float(x_max),
            "y_min": float(y_min),
            "y_max": float(y_max),
            "records": int(records),
        }
    return {
        "train_fraction": TRAIN_FRACTION,
        "benign_donor_run": BENIGN_DONOR_RUN,
        "scenarios": scenarios,
    }


def load_config(path: Path = CONFIG_PATH) -> dict:
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run build_staging.py first.")
    return read_json(path)


def class_source(name: str) -> tuple[str, int]:
    """``(run that donates this class, value of ``attacker`` that selects it)``.

    ``trafficCongestionSybil`` donates **two** classes: its ``attacker == 0``
    rows are the benign class, its ``attacker == 1`` rows are the Sybil class.
    """
    if name == BENIGN_CLASS:
        return BENIGN_DONOR_RUN, 0
    return name, 1


def classes_of(run: str) -> tuple[str, ...]:
    """Which classes does ``run`` contribute rows to?"""
    if run == BENIGN_DONOR_RUN:
        return (BENIGN_CLASS, BENIGN_DONOR_RUN)
    return (run,)
