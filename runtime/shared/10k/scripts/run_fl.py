"""Run one FL method under the shared protocol (docs/research/protocol.md).

    torchrun --nproc_per_node=2 scripts/run_fl.py --method fedavg --out runs/fedavg            # Kaggle 2xT4
    python scripts/run_fl.py --method fedavg --subset 400 --rounds 3 --out runs/smoke             # local probe

Per round: train every client one local epoch, aggregate, evaluate each model view, append rounds.jsonl, save the
confusion matrices (cms_rXXX.npz) and the round's small server-side tensors (models/rXXX.pt: global model / proxy /
prototypes / control variates — every tensor of M.state() under 10 M elements, i.e. not the per-client banks). Resume state at a
budget stop, at the last round (the full state incl. per-client banks, for later tests), and every --save-every rounds if set: each rank writes
its own (state.pt on rank 0 with the round and RNG states, state_rank<r>.pt on rank r > 0: per-client banks differ per
rank), atomically. Per-client banks are GBs at W = 1, and /kaggle/working holds ~20 GB: a resumed run deletes the copied-in
state once loaded, so the disk never holds two copies.
"""
import argparse
import importlib
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from core import data, fl, grouped, local, metrics  # noqa: E402
from core.dagsnet import width  # noqa: E402
from core.sae import fl_config as sae_config  # noqa: E402
from core.tabm import config as tabm_config  # noqa: E402
from core.mlp import config as mlp_config
from core.cnn_bigru_attention import config as bigru_config

PROTOCOL = {"rounds": 50, "batch": 64, "lr_max": 1e-3, "lr_min": 1e-5, "weight_decay": 1e-4, "clip": 1.0, "seed": 42,
            "group_rows": 8192, "amp": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--backbone", choices=["dagsnet", "tabm", "sae", "mlp", "cnn-bigru-attention"], default="dagsnet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=float, default=float(os.environ.get("DAGS_WIDTH", 1.0)))
    ap.add_argument("--rounds", type=int, default=PROTOCOL["rounds"])
    ap.add_argument("--subset", type=int, default=0, help="local probes: N random clients (seed 7)")
    ap.add_argument("--cache", default=os.environ.get("V4_CACHE", "cache"))
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--wandb", default="", help="W&B project; empty = off")
    ap.add_argument("--max-hours", type=float, default=0, help="stop before a round would cross this budget")
    ap.add_argument("--set", nargs="*", default=[], help="method hyperparameters k=v (paper values are the defaults)")
    ap.add_argument("--save-every", type=int, default=0, help="also save resume state every N rounds (0: only at a budget stop)")
    ap.add_argument("--stop-after", type=int, default=0, help="stop at this round, preserving the full cosine horizon")
    ap.add_argument("--eval-only", action="store_true", help="load a checkpoint, write every evaluation view, then exit")
    ap.add_argument("--train-fold", choices=["train", "val"], default="",
                    help="diagnostic only: train on one fold inside train/")
    ap.add_argument("--eval-fold", choices=["train", "val"], default="",
                    help="diagnostic only: evaluate on one fold inside train/ instead of official test")
    a = ap.parse_args()
    T0 = time.monotonic()

    hp = dict(PROTOCOL, rounds=a.rounds)
    def _val(v):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v                                                   # bare string, e.g. arm=none (MobiHet hp, as ../experiment)
    mhp = {k: _val(v) for k, v in (s.split("=", 1) for s in a.set)}
    hp.update(mhp)
    if bool(a.train_fold) != bool(a.eval_fold) or (a.train_fold and a.train_fold == a.eval_fold):
        raise ValueError("--train-fold and --eval-fold must be distinct and supplied together")
    if a.train_fold:
        hp.update(train_fold=a.train_fold, eval_fold=a.eval_fold)
    rank = int(os.environ.get("RANK", 0))
    widths = hp.get("rank_widths")
    if widths and a.backbone != "dagsnet":
        raise ValueError("rank_widths is DAGSNet-only")
    cfg = {"tabm": tabm_config, "sae": sae_config, "mlp": mlp_config,
           "cnn-bigru-attention": bigru_config}[a.backbone]() if a.backbone != "dagsnet" else \
        width(widths[rank] if widths else a.width)
    clients = None
    if a.subset:
        clients = np.sort(np.random.default_rng(7).choice(data.N_CLIENTS, a.subset, replace=False)).tolist()
    env = fl.Env(cfg, hp, clients=clients, cache=a.cache or None)
    M = importlib.import_module(f"methods.{a.method}").Method(env)
    cfg = env.cfg                                                     # a method may change the model (LwFedNIDS prunes it)
    backend = "eager"
    if a.compile:
        grouped.compile_all()
        ok, rep = local.compile_gate(env.lay, env.train, env.cfg, hp, torch.Generator(device=env.dev).manual_seed(0))
        print(f"compile gate rank{env.rank}: {'PASS' if ok else 'FAIL -> eager'} {rep}", flush=True)
        if ok:
            backend = "compiled"
        else:
            grouped.TRAIN = grouped.EVAL = grouped.forward
            from core import optim
            optim.UPDATE = optim._update
    main_rank = env.rank == 0
    os.makedirs(a.out, exist_ok=True)
    state_p = os.path.join(a.out, "state.pt")
    my_state = state_p if env.rank == 0 else os.path.join(a.out, f"state_rank{env.rank}.pt")
    start = 1
    if os.path.exists(state_p):
        check_v2x_space = a.method == "v2x_htfl" and env.dev.type == "cuda" and sys.platform == "linux"
        if check_v2x_space:
            state_paths = [state_p] + [os.path.join(a.out, f"state_rank{rank}.pt")
                                       for rank in range(1, env.world)]
            state_bytes = sum(os.path.getsize(path) for path in state_paths)
        s = torch.load(state_p, map_location="cpu", weights_only=True, mmap=env.dev.type == "cuda")
        assert s.get("dataset_sha256") == data.CONTRACT_SHA256, "resume dataset changed"
        expected_cfg = width(widths[0]) if widths else cfg
        assert s["cfg"] == expected_cfg and s["method"] == a.method and s["hp"] == hp, "resume with a different config"
        if env.rank:
            mine = torch.load(my_state, map_location="cpu", weights_only=True, mmap=env.dev.type == "cuda")
            assert mine["round"] == s["round"], f"rank {env.rank} state is round {mine['round']}, rank 0 {s['round']}"
            s["method_state"] = mine["method_state"]
            s["torch_rng"] = mine.get("torch_rng")
            s["cuda_rng"] = mine.get("cuda_rng")
        sidecars = []
        if "external_tensors" in s["method_state"]:
            sidecars = M.read_checkpoint_state(s["method_state"], my_state)
        else:
            M.load_state(s["method_state"])
        env.gen.set_state(s["gen"][env.rank])
        if s.get("torch_rng") is not None:
            torch.set_rng_state(s["torch_rng"])
            if env.dev.type == "cuda":
                torch.cuda.set_rng_state(s["cuda_rng"], env.dev)
        else:
            print("legacy checkpoint: global RNG absent; resume is not exact", flush=True)
        start = s["round"] + 1
        del s
        if env.rank:
            del mine
        if env.world > 1:
            torch.distributed.barrier()                              # every rank has loaded before any file goes
        os.remove(my_state)
        for sidecar in sidecars:
            os.remove(sidecar)
        if check_v2x_space:
            with open("/proc/self/maps") as maps:
                mapped = maps.read()
            assert not any(os.path.abspath(path) + " (deleted)" in mapped for path in state_paths), (
                "Restored V2X checkpoint is still mapped after unlink")
            if env.world > 1:
                torch.distributed.barrier()
            free = shutil.disk_usage(a.out).free
            assert free >= state_bytes + (512 << 20), (
                f"Not enough disk for both V2X rank checkpoints: free={free}, prior={state_bytes}")
            if main_rank:
                print(f"V2X SAVE SPACE PASS free={free} previous_pair_bytes={state_bytes}", flush=True)
    run = None
    if a.wandb and main_rank:
        import wandb
        run = wandb.init(project=a.wandb, name=os.path.basename(a.out.rstrip("/")), id=os.path.basename(a.out.rstrip("/")),
                         resume="allow", config={"method": a.method, "cfg": cfg, "hp": hp, "n_params": env.lay.P,
                                                 "clients": len(env.all_ids), "world": env.world, "backend": backend})
    if main_rank:
        json.dump({"dataset": data.CONTRACT["dataset"], "dataset_sha256": data.CONTRACT_SHA256,
                   "method": a.method, "cfg": cfg, "hp": hp, "n_params": env.lay.P, "n_buffers": env.lay.B,
                   "clients": len(env.all_ids), "payload_bytes": M.payload_bytes(), "backend": backend},
                  open(os.path.join(a.out, "config.json"), "w"), indent=1)

    if a.eval_only:
        if start == 1:
            raise RuntimeError("--eval-only requires state.pt")
        views = M.evaluate()
        row = {"round": start - 1}
        for v, cms in views.items():
            s = metrics.summary(cms)
            row.update({f"{v}/{k}": s[k] for k in metrics.TEN + ["client_f1_macro_mean", "client_f1_macro_p10",
                                                                  "client_f1_macro_median", "client_f1_macro_min"]})
            row[f"{v}/f1_per_class"] = s["f1_per_class"]
        if main_rank:
            np.savez_compressed(os.path.join(a.out, f"cms_eval_r{start - 1:03d}.npz"), ids=env.all_ids, **views)
            with open(os.path.join(a.out, f"eval_r{start - 1:03d}.json"), "w") as f:
                json.dump(row, f, indent=1)
            print(json.dumps(row), flush=True)
        return

    def save(r):
        gens = [None] * env.world
        g = env.gen.get_state()
        if env.world > 1:
            torch.distributed.all_gather_object(gens, g)
        else:
            gens = [g]
        # Serialize ranks in turn so large CPU checkpoint copies do not coexist.
        for writer in range(env.world):
            if env.rank == writer:
                method_state = (M.write_checkpoint_state(my_state)
                                if hasattr(M, "write_checkpoint_state") else M.state())
                body = {"round": r, "method_state": method_state, "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(env.dev) if env.dev.type == "cuda" else None}
                if main_rank:
                    body.update(cfg=cfg, hp=hp, method=a.method, gen=gens, dataset_sha256=data.CONTRACT_SHA256)
                tmp = my_state + ".tmp"
                torch.save(body, tmp)
                os.replace(tmp, my_state)
                del body
            if env.world > 1:
                torch.distributed.barrier()

    worst, saved, r_done, stopped = 0.0, start - 1, start - 1, False
    for r in range(start, hp["rounds"] + 1):
        if a.stop_after and r > a.stop_after:
            stopped = True
            break
        stop = torch.tensor(float(bool(a.max_hours) and time.monotonic() - T0 + 1.15 * worst > a.max_hours * 3600),
                            device=env.dev)
        if env.world > 1:
            torch.distributed.all_reduce(stop, op=torch.distributed.ReduceOp.MAX)   # every rank stops at the same round
        if stop.item():
            print(f"budget stop before round {r}", flush=True)
            stopped = True
            break
        t = time.monotonic()
        lr = fl.cosine_lr(r, hp["rounds"], hp["lr_max"], hp["lr_min"])
        local.begin_round()
        info = M.round(r, lr)
        info.update(local.finish_round(env))
        if not math.isfinite(info.get("train_loss", 0)):
            raise RuntimeError(f"non-finite training loss at round {r}")
        if info.get("skipped_frac", 0) > 0.01:
            print(f"WARNING r{r}: {info['skipped_frac']:.1%} of client steps skipped (non-finite gradients)", flush=True)
        t_train = time.monotonic() - t
        views = M.evaluate()
        t_eval = time.monotonic() - t - t_train
        row = {"round": r, "lr": lr, "t_train": t_train, "t_eval": t_eval, **info}
        for v, cms in views.items():
            s = metrics.summary(cms)
            row.update({f"{v}/{k}": s[k] for k in metrics.TEN + ["client_f1_macro_mean", "client_f1_macro_p10",
                                                                  "client_f1_macro_median", "client_f1_macro_min"]})
            row[f"{v}/f1_per_class"] = s["f1_per_class"]
        if main_rank:
            np.savez_compressed(os.path.join(a.out, f"cms_r{r:03d}.npz"), ids=env.all_ids, **views)
            with open(os.path.join(a.out, "rounds.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")
            heads = {k: round(v, 4) for k, v in row.items() if k.endswith("/f1_macro") or k.endswith("client_f1_macro_mean")}
            print(f"r{r:02d} lr={lr:.2e} train {t_train:.0f}s eval {t_eval:.0f}s loss {info.get('train_loss', 0):.4f} {heads}",
                  flush=True)
            if run:
                run.log({k: v for k, v in row.items() if not isinstance(v, list)}, step=r)
        r_done = r
        if main_rank:
            state = M.small_state() if hasattr(M, "small_state") else M.state()
            snap = {k: v for k, v in state.items() if torch.is_tensor(v) and v.numel() < 10_000_000}
            del state
            os.makedirs(os.path.join(a.out, "models"), exist_ok=True)
            torch.save(snap, os.path.join(a.out, "models", f"r{r:03d}.pt"))
        if (a.save_every and r % a.save_every == 0) or r == hp["rounds"]:
            save(r); saved = r
        worst = max(worst, time.monotonic() - t)
    if stopped and r_done > saved:
        save(r_done)
    if run:
        run.finish()


if __name__ == "__main__":
    main()
