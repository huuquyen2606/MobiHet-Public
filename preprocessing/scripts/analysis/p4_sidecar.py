"""P4 summaries (src/v2/p4.py) for every row of a built dataset, as a row-aligned sidecar; the dataset itself is not rewritten.

Usage: python scripts/analysis/p4_sidecar.py <dataset dir> <out dir> [--scenario highway_2 ...]
Replays pass 2 (receiver lifetime, ego state, features on each world timeline, emitted rows) from the staging parquet and
pass 3's client filter / fold cut from `<dataset>/clients.parquet`, then writes `<out>/{train,test}/scenario=*/world=*/<shard>`
after checking the reception key of each row equals the dataset file's row at the same position.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, ".")
from src.v2 import common as C  # noqa: E402
from src.v2.build import _vehicle, emitted  # noqa: E402
from src.v2.ego import Track  # noqa: E402
from src.v2.features import compute  # noqa: E402
from src.v2.p4 import summarize  # noqa: E402

KEY = ["receiver_id", "sender_id", "message_id", "rcv_time_ns"]
parser = argparse.ArgumentParser()
parser.add_argument("dataset", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--scenario", nargs="*", default=list(C.SCENARIOS))
args = parser.parse_args()
clients = pq.read_table(args.dataset / "clients.parquet").to_pandas().set_index(["scenario", "vehicle"])
for scenario in args.scenario:
    index = np.load(args.dataset / "pass1" / f"{scenario}.npz")
    key, best = index["key"], index["best"]
    track = Track(args.dataset, scenario)
    rows_done = 0
    for world in C.WORLDS:
        for path in C.shards(scenario, world):
            rel = Path(f"scenario={scenario}", f"world={world}", Path(path).name)
            if all((args.out / split / rel).exists() for split in ("train", "test")):
                continue
            frame, _ = track.restrict(C.with_run(pq.read_table(path).to_pandas()))
            summary = summarize(frame, compute(frame))
            emit, rows = emitted(frame, key, best, scenario, world)
            rows = rows[KEY + ["run"]].assign(scenario=scenario, vehicle=lambda r: _vehicle(r))
            rows = rows.join(clients[["test_from"]], on=["scenario", "vehicle"], how="inner")
            summary = summary.loc[rows.index]
            test = (rows.rcv_time_ns >= rows.test_from).to_numpy()
            for split, mask in (("train", ~test), ("test", test)):
                reference = pq.read_table(args.dataset / split / rel, columns=KEY)
                assert pa.Table.from_pandas(rows.loc[mask, KEY], preserve_index=False).equals(reference), f"row keys differ: {split}/{rel}"
                target = args.out / split / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.Table.from_pandas(summary.loc[mask], preserve_index=False), target.with_suffix(".tmp"),
                               compression="zstd")
                target.with_suffix(".tmp").replace(target)
            rows_done += len(rows)
        print(f"{scenario} {world} rows {rows_done}", flush=True)
