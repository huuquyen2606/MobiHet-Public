"""Run one FL method under the shared protocol (docs/research/protocol.md).

    torchrun --nproc_per_node=2 scripts/run_fl.py --method fedavg --out runs/fedavg            # Kaggle 2xT4
    python scripts/run_fl.py --method fedavg --subset 400 --rounds 3 --out runs/smoke             # local probe

Per round: train every client one local epoch, aggregate, evaluate each model view, append rounds.jsonl, save the
confusion matrices (cms_rXXX.npz) and the round's small server-side tensors (models/rXXX.pt: global model / proxy /
prototypes / control variates — every tensor of M.state() under 10 M elements, i.e. not the per-client banks). Resume state at a
budget stop, at the last round (the full state incl. per-client banks, for later tests), and every --save-every rounds if set: each rank writes
its own (state.pt on rank 0 with the round and RNG states, state_rank<r>.pt on rank r > 0: per-client banks differ per
rank), atomically. Per-client banks are GBs at W = 1, and /kaggle/working holds ~20 GB: a resumed run deletes the copied-in
state once loaded, and a save removes the rank's previous state before writing the new one, so the disk never holds two
copies (--save-every 1 at W = 1: 8.5 GB per round). Resume drops *.jsonl rows of rounds after the saved one (a crash between
a round's rows and its state save), so history never holds a round twice.
"""
import argparse
import glob
import importlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import core
from core import local_training
core.local = local_training
sys.modules["core.local"] = local_training
from core import data, fl, grouped, local, metrics  # noqa: E402
from core.bert import cfg_full

def width(w):
    assert w == 1
    return cfg_full()  # noqa: E402

PROTOCOL = {"rounds": 50, "batch": 64, "lr_max": 1e-3, "lr_min": 1e-5, "weight_decay": 1e-4, "clip": 1.0, "seed": 42,
            "group_rows": 8192, "amp": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=float, default=float(os.environ.get("DAGS_WIDTH", 1.0)))
    ap.add_argument("--rounds", type=int, default=PROTOCOL["rounds"])
    ap.add_argument("--subset", type=int, default=0, help="local probes: N random clients (seed 7)")
    ap.add_argument("--clients", default="", help="local probes: comma-separated client ids (overrides --subset)")
    ap.add_argument("--cache", default=os.environ.get("V4_CACHE", "cache"))
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--wandb", default="", help="W&B project; empty = off")
    ap.add_argument("--max-hours", type=float, default=0, help="stop before a round would cross this budget")
    ap.add_argument("--set", nargs="*", default=[], help="method hyperparameters k=v (paper values are the defaults)")
    ap.add_argument("--until", type=int, default=0, help="screening: run rounds 1..until of the --rounds LR schedule, then save")
    ap.add_argument("--save-every", type=int, default=0, help="also save resume state every N rounds (0: only at a budget stop)")
    a = ap.parse_args()
    os.environ["MOBIHET_RECOVERY_DIR"] = os.path.join(a.out, "recovery")
    T0 = time.monotonic()

    hp = dict(PROTOCOL, rounds=a.rounds)
    def _val(v):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v                                                   # bare string, e.g. arm=srv (shell strips quotes)
    mhp = {k: _val(v) for k, v in (s.split("=", 1) for s in a.set)}
    hp.update(mhp)
    cfg = width(a.width)
    clients = None
    if a.subset:
        clients = np.sort(np.random.default_rng(7).choice(data.N_CLIENTS, a.subset, replace=False)).tolist()
    if a.clients:
        clients = sorted(int(c) for c in a.clients.split(","))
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
        s = torch.load(state_p, map_location="cpu", weights_only=True)
        assert s["cfg"] == cfg and s["method"] == a.method and s["hp"] == hp, "resume with a different config"
        if env.rank:
            mine = torch.load(my_state, map_location="cpu", weights_only=True)
            assert mine["round"] == s["round"], f"rank {env.rank} state is round {mine['round']}, rank 0 {s['round']}"
            s["method_state"] = mine["method_state"]
        own = mine if env.rank else s
        M.load_state(s["method_state"])
        env.gen.set_state(s["gen"][env.rank])
        if "rng_cpu" in own:                                         # global RNG (dropout): exact continuation
            torch.set_rng_state(own["rng_cpu"])
            if env.dev.type == "cuda":
                torch.cuda.set_rng_state(own["rng_cuda"], env.dev)
        start = s["round"] + 1
        del s, own                                                   # drop the host copy of the private bank
        if env.rank:
            del mine
        if main_rank:                                                # rows past the saved round are redone below
            for f in [*glob.glob(os.path.join(a.out, "*.jsonl")), *glob.glob(os.path.join(a.out, "recovery", "*.jsonl"))]:
                rows = open(f).read().splitlines()
                keep = [x for x in rows if json.loads(x).get("round", 0) < start]
                if len(keep) < len(rows):
                    print(f"resume: dropped {len(rows) - len(keep)} rows past round {start - 1} from {f}", flush=True)
                    with open(f + ".tmp", "w") as h:
                        h.write("".join(x + "\n" for x in keep))
                    os.replace(f + ".tmp", f)
        print(f"resumed rank{env.rank} at round {start}", flush=True)
        if env.world > 1:
            torch.distributed.barrier()                              # every rank has loaded before any file goes
        os.remove(my_state)
    run = None
    if a.wandb and main_rank:
        import wandb
        run = wandb.init(project=a.wandb, name=os.path.basename(a.out.rstrip("/")), id=os.path.basename(a.out.rstrip("/")),
                         resume="allow", config={"method": a.method, "cfg": cfg, "hp": hp, "n_params": env.lay.P,
                                                 "dataset_sha256": data.CONTRACT_SHA256, "clients": len(env.all_ids), "world": env.world, "backend": backend})
    if main_rank:
        json.dump({"method": a.method, "cfg": cfg, "hp": hp, "n_params": env.lay.P, "n_buffers": env.lay.B,
                   "dataset_sha256": data.CONTRACT_SHA256, "clients": len(env.all_ids), "payload_bytes": M.payload_bytes(), "backend": backend},
                  open(os.path.join(a.out, "config.json"), "w"), indent=1)

    def save(r):
        gens = [None] * env.world
        g = env.gen.get_state()
        if env.world > 1:
            torch.distributed.all_gather_object(gens, g)
        else:
            gens = [g]
        body = {"round": r, "method_state": M.state(), "rng_cpu": torch.get_rng_state()}
        if env.dev.type == "cuda":
            body["rng_cuda"] = torch.cuda.get_rng_state(env.dev)
        if main_rank:
            body.update(cfg=cfg, hp=hp, method=a.method, gen=gens)
        tmp = my_state + ".tmp"
        if os.path.exists(my_state):                                 # one copy on disk (see module docstring)
            os.remove(my_state)
        torch.save(body, tmp)
        os.replace(tmp, my_state)
        if env.world > 1:
            torch.distributed.barrier()

    worst, saved, r_done, stopped = 0.0, start - 1, start - 1, False
    last = min(hp["rounds"], a.until) if a.until else hp["rounds"]
    for r in range(start, last + 1):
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
        teacher_before = M.Q if hp.get("diagnostics", False) else None
        info = M.round(r, lr)
        if info.get("skipped_frac", 0) > 0.01:
            print(f"WARNING r{r}: {info['skipped_frac']:.1%} of client steps skipped (non-finite gradients)", flush=True)
        t_train = time.monotonic() - t
        views = M.evaluate()
        t_eval = time.monotonic() - t - t_train
        row = {"round": r, "lr": lr, "t_train": t_train, "t_eval": t_eval, **info}
        if hp.get("diagnostics", False):
            t_probe = time.monotonic()
            if hasattr(M, "diagnostics"):
                row.update(M.diagnostics(r, a.out))
            else:
                from methods import mobihet_diagnostics
                row.update(mobihet_diagnostics.run(M, r, teacher_before, a.out))
            row["t_diagnostics"] = time.monotonic() - t_probe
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
            snap = {k: v for k, v in M.state().items() if torch.is_tensor(v) and v.numel() < 10_000_000}
            os.makedirs(os.path.join(a.out, "models"), exist_ok=True)
            torch.save(snap, os.path.join(a.out, "models", f"r{r:03d}.pt"))
        if (a.save_every and r % a.save_every == 0) or r == last:
            save(r); saved = r
        worst = max(worst, time.monotonic() - t)
    if stopped and r_done > saved:
        save(r_done)
    if run:
        run.finish()


if __name__ == "__main__":
    main()
