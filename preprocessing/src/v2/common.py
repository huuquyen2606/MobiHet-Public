"""Constants and helpers shared by the v2 dataset passes."""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

STAGING = Path(os.environ.get("VNX_STAGING", "centralized/_staging"))
SCENARIOS = ("highway_2", "highway_7", "urban_2", "urban_7")
CLASSES = (
    "benign", "accelerationMultiplication", "constantPositionOffset", "constantSpeedOffset",
    "dataReplay", "dosAttack", "feignedBraking", "positionMirroring", "randomPositionOffset",
    "randomSpeedOffset", "reversedHeading", "suddenConstantSpeed", "suddenStop",
    "timeDelayAttack", "trafficCongestionSybil", "zeroSpeedReport",
)
WORLDS = CLASSES[1:]
LABEL = {name: index for index, name in enumerate(CLASSES)}
RUN_OF_SPLIT = {"Train": "trainval", "Validation": "trainval", "Test": "test"}
# One benign reception; rcv_time disambiguates repeated message ids.
KEY = ["run", "receiver_id", "sender_id", "message_id", "rcv_time_ns"]
# Payload of a reception; equal to `normal` means the row was not manipulated.
CONTENT = ["sender_alias", "send_time_ns", "snd_pos_x", "snd_pos_y", "snd_pos_noise_x", "snd_pos_noise_y",
           "snd_spd", "snd_spd_noise", "snd_acl", "snd_acl_noise", "snd_hed", "snd_hed_noise", "snd_profile"]
SEED = 20261028
MIN_ROWS = 100
TRAIN_FRACTION = 0.8
VAL_FRACTION_OF_TRAIN = 0.125


def shards(scenario: str, world: str) -> list[str]:
    return sorted(glob.glob(f"{STAGING}/scenario={scenario}/run={world}/*.parquet"))


def with_run(frame: pd.DataFrame) -> pd.DataFrame:
    frame["run"] = frame["orig_split"].map(RUN_OF_SPLIT)
    assert frame["run"].notna().all()
    return frame


def row_hash(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return pd.util.hash_pandas_object(frame[columns], index=False).to_numpy(np.uint64)


def content_hashes(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Two hashes of CONTENT on float grids 8 ulps wide, offset by 4 ulps.

    `normal` stores numbers as text, so an untouched value can differ from the attack-world copy in the last
    1-2 ulps. Two values less than 4 ulps apart share a cell on at least one grid.
    """
    hashes = []
    for offset in (0, 4):
        cells = {}
        for column in CONTENT:
            values = frame[column].to_numpy()
            if values.dtype.kind == "f":
                bits = values.view(np.int32 if values.dtype == np.float32 else np.int64)
                values = (bits + offset) >> 3
            cells[column] = values
        hashes.append(row_hash(pd.DataFrame(cells), CONTENT))
    return hashes[0], hashes[1]


def world_score(key_hash: np.ndarray, world: str) -> np.ndarray:
    """Deterministic pseudo-random score of a reception in a world (splitmix64 finaliser)."""
    x = key_hash ^ np.uint64((SEED * 1_000_003 + LABEL[world]) & 0xFFFFFFFFFFFFFFFF)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True, default=int) + "\n")
    tmp.replace(path)
