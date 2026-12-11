"""v4 parquet -> resident arrays sorted by client: X (N, 77) fp16, Y (N,) int8, off (K+1,), ids (K,) global client_id.

Files are read with pq.ParquetFile (never read_table/dataset: those infer the hive partition from the path and clash
with the large_string columns, on Kaggle's pyarrow even for a single file). Two passes over the 410 files of a split (pass 1: client_id only -> offsets; pass 2: scatter each file's rows into a
preallocated array) so peak RAM is one copy of X. Within a client, rows keep file order (not time order): training
shuffles and evaluation sums confusion matrices, so neither depends on it. Train split = fold train + val (owner 29/10).
"""
import glob
import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = json.load(open(os.path.join(HERE, "..", "knowledge", "input_order.json")))["inputs"]
CONTRACT = json.load(open(os.path.join(HERE, "..", "knowledge", "dataset_contract.json")))
CONTRACT_SHA256 = '9aa409ba25dc28722eff73c7acd5cb4e6b3128ea6649f5fa5aea60e3931a4e9c'
N_IN, N_CLS, N_CLIENTS = CONTRACT["feature_count"], CONTRACT["class_count"], CONTRACT["client_count"]


def validate_root(root):
    """Reject an old/wrong mount before reading multi-GB parquet arrays."""
    for name, expected in CONTRACT["sidecar_sha256"].items():
        with open(os.path.join(root, name), "rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if name == "split.json" and actual != expected:
            path = os.path.join(root, name)
            with open(path, "rb") as f:
                split = f.read()
            # The official digest includes the original input directory name.
            split = split.replace(b'"source": "data/veremi-nextgen-5k"', b'"source": "data/v4-scaled"')
            actual = hashlib.sha256(split).hexdigest()
        if actual != expected:
            raise ValueError(f"Dataset identity mismatch: {name}")
    return root


def validate_npy(npy):
    marker = json.load(open(os.path.join(npy, "done")))
    if not isinstance(marker, dict) or marker.get("dataset_sha256") != CONTRACT_SHA256:
        raise ValueError("NPY cache belongs to a different/unverified dataset; rebuild it")


def find_root(start="/kaggle/input"):
    """Dataset root = directory holding train/ test/ label_mapping.json (Kaggle mount paths vary)."""
    explicit = os.environ.get("V4_ROOT", "")
    if explicit:
        return validate_root(explicit)
    matches = []
    for p in glob.glob(os.path.join(start, "**", "label_mapping.json"), recursive=True):
        d = os.path.dirname(p)
        if os.path.isdir(os.path.join(d, "train")) and os.path.isdir(os.path.join(d, "test")):
            try:
                validate_root(d)
            except (OSError, ValueError):
                continue
            matches.append(d)
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one verified 10003-client mount; found {len(matches)}")
    return matches[0]


@dataclass
class Split:
    X: object
    Y: object
    off: object
    ids: object
    F: object = None                                                 # fold code per row (build_npy only)

    @property
    def sizes(self):
        o = self.off.cpu().numpy() if torch.is_tensor(self.off) else self.off
        return np.diff(o)

    def to(self, device):
        t = lambda a: a.to(device) if torch.is_tensor(a) else torch.from_numpy(np.ascontiguousarray(a)).to(device)
        return Split(t(self.X), t(self.Y), t(self.off), t(self.ids))


def files(root, split):
    fs = sorted(glob.glob(os.path.join(root, split, "**", "*.parquet"), recursive=True))
    assert fs, (root, split)
    return fs


FOLD = {"train": 0, "val": 1, "test": 2}


def build_npy(root, out, clients=None, splits=("train", "test")):
    """One-time parquet -> npy (all clients, train with per-row fold code, test) in `out`; then load() reads from it via
    V4_NPY=out, each process memmapping the arrays and gathering only its clients (Kaggle: one reader, not one per rank)."""
    validate_root(root)
    os.makedirs(out, exist_ok=True)
    for split in splits:
        assert split in ("train", "test"), split
        s = load(root, split, clients, with_fold=True)
        if clients is None:
            if len(s.Y) != CONTRACT["split_rows"][split] or not np.array_equal(s.ids, np.arange(N_CLIENTS)):
                raise ValueError(f"Incomplete {split} data: client coverage/row count changed")
            expected = [CONTRACT["fold_rows"]["train"], CONTRACT["fold_rows"]["val"], 0] if split == "train" \
                else [0, 0, CONTRACT["fold_rows"]["test"]]
            if np.bincount(s.F, minlength=3).tolist() != expected:
                raise ValueError(f"Unexpected {split} fold counts")
        for k in ("X", "Y", "off", "ids", "F"):
            np.save(os.path.join(out, f"{split}_{k}.npy"), getattr(s, k))
    open(os.path.join(out, "done"), "w").write(json.dumps({"splits": list(splits),
        "dataset_sha256": CONTRACT_SHA256}))


def load_npy(npy, split, clients=None, folds=None):
    validate_npy(npy)
    X = np.load(os.path.join(npy, f"{split}_X.npy"), mmap_mode="r")
    Y, off, ids, F = (np.load(os.path.join(npy, f"{split}_{k}.npy")) for k in ("Y", "off", "ids", "F"))
    sel = np.arange(len(ids)) if clients is None else np.nonzero(np.isin(ids, list(clients)))[0]
    rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in sel])
    if folds:
        rows = rows[np.isin(F[rows], [FOLD[f] for f in folds])]
    client = np.repeat(np.arange(len(ids)), np.diff(off))[rows]
    counts = np.bincount(client, minlength=len(ids))[sel]
    keep = counts > 0
    return Split(np.ascontiguousarray(X[rows]), Y[rows], np.concatenate([[0], np.cumsum(counts[keep])]), ids[sel][keep])


def load(root, split, clients=None, cache=None, folds=None, with_fold=False):
    """split in {'train', 'test'}; clients = iterable of global client_id to keep (None = all); folds = subset of
    {'train', 'val'} inside train/ (None = every row: FL and final runs train on train + val)."""
    npy = os.environ.get("V4_NPY")
    if (npy and os.path.exists(os.path.join(npy, "done"))
            and os.path.exists(os.path.join(npy, f"{split}_X.npy")) and not with_fold):
        return load_npy(npy, split, clients, folds)
    tag = "all" if clients is None else f"sub{len(set(clients))}_{abs(hash(tuple(sorted(set(clients))))) % 10**8}"
    if folds:
        tag += "_" + "+".join(sorted(folds))
    tag = CONTRACT_SHA256[:16] + "_" + tag
    if cache:
        base = os.path.join(cache, f"{split}_{tag}")
        if os.path.exists(base + ".done"):
            return Split(np.load(base + "_X.npy", mmap_mode="r"), np.load(base + "_Y.npy"),
                         np.load(base + "_off.npy"), np.load(base + "_ids.npy"))
    fs = files(root, split)
    keep = np.ones(N_CLIENTS + 1, bool) if clients is None else np.isin(np.arange(N_CLIENTS + 1), list(clients))
    keep[-1] = False                                                   # index -1: row outside the requested folds
    cid, fcode = [], []
    for f in fs:
        t = pq.ParquetFile(f).read(columns=["client_id", "fold"])
        c = t.column("client_id").to_numpy().copy()
        if len(c) and (c.min() < 0 or c.max() >= N_CLIENTS):
            raise ValueError("client_id outside the locked dataset range")
        fo = t.column("fold").to_numpy(zero_copy_only=False)
        if folds:
            c[~np.isin(fo, list(folds))] = -1
        cid.append(c)
        fcode.append(np.where(fo == "val", 1, np.where(fo == "test", 2, 0)).astype(np.int8) if with_fold else None)
    counts = np.zeros(N_CLIENTS, np.int64)
    for c in cid:
        counts += np.bincount(c[c >= 0], minlength=N_CLIENTS)
    counts[~keep[:-1]] = 0
    ids = np.nonzero(counts)[0]
    off_all = np.concatenate([[0], np.cumsum(counts)])
    N = int(off_all[-1])
    X = np.empty((N, N_IN), np.float16)
    Y = np.empty(N, np.int8)
    Fo = np.empty(N, np.int8) if with_fold else None
    cur = off_all[:-1].copy()
    for f, c, fc in zip(fs, cid, fcode):
        sel = keep[c]
        if not sel.any():
            continue
        t = pq.ParquetFile(f).read(columns=ORDER + ["label"])
        x = np.stack([t.column(k).to_numpy().astype(np.float16) for k in ORDER], axis=1)[sel]
        y = t.column("label").to_numpy()[sel]
        c = c[sel]
        o = np.argsort(c, kind="stable")
        c, x, y = c[o], x[o], y[o]
        fc = fc[sel][o] if with_fold else None
        u, first, cnt = np.unique(c, return_index=True, return_counts=True)
        for k, i0, m in zip(u, first, cnt):
            X[cur[k]:cur[k] + m] = x[i0:i0 + m]
            Y[cur[k]:cur[k] + m] = y[i0:i0 + m]
            if with_fold:
                Fo[cur[k]:cur[k] + m] = fc[i0:i0 + m]
            cur[k] += m
    assert (cur == off_all[1:]).all()
    off = np.concatenate([[0], np.cumsum(counts[ids])])
    assert np.isfinite(X).all() and np.abs(X).max() < 4.0
    out = Split(X, Y, off, ids, Fo)
    if cache:
        os.makedirs(cache, exist_ok=True)
        for k in ("X", "Y", "off", "ids"):
            np.save(f"{base}_{k}.npy", getattr(out, k))
        open(base + ".done", "w").write("ok")
    return out
