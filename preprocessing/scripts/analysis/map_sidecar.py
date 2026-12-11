"""Map features (src/v2/map.py) for every row of the split dataset, written as a row-aligned sidecar of the feature dataset.

Usage: python scripts/analysis/map_sidecar.py <raw split dir> <feature dataset dir> <net.xml> <out dir>
Reads `<raw>/{train,test}/<scenario>/<world>/part-*.parquet` (claimed sender position/heading) and writes the map columns to
`<out>/{train,test}/scenario=<scenario>/world=<world>/part-*.parquet`, after checking the reception key of each row equals
the feature file's row at the same position.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, ".")
from src.v2.map import Map  # noqa: E402

RAW, FEAT, NET, OUT = (Path(a) for a in sys.argv[1:5])
KEY = ["receiver_id", "sender_id", "message_id", "rcv_time_ns"]
world_map = Map(str(NET))
total = 0
for raw in sorted(glob.glob(f"{RAW}/*/*/*/part-*.parquet")):
    fold, scenario, world, name = Path(raw).relative_to(RAW).parts
    rel = Path(fold, f"scenario={scenario}", f"world={world}", name)
    target = OUT / rel
    if target.exists():
        continue
    t = pq.read_table(raw, columns=KEY + ["snd_pos_x", "snd_pos_y", "snd_hed"])
    f = pq.read_table(FEAT / rel, columns=KEY)
    assert t.select(KEY).equals(f), f"row keys differ: {rel}"
    cols = world_map.features(*(t.column(c).to_numpy().astype(np.float64) for c in ("snd_pos_x", "snd_pos_y", "snd_hed")))
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({k: v.astype(np.float32) for k, v in cols.items()}), target.with_suffix(".tmp"), compression="zstd")
    target.with_suffix(".tmp").replace(target)
    total += t.num_rows
print("rows written", total)
