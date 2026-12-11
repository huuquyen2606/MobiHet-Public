"""Train a mixed-model method using the same frozen client-to-backbone assignment."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from core import data, fl, local, grouped, metrics
from core.dagsnet import width
from core.model_assignment import CASES, load_assignment, sha256
from methods.mixed import Method as Baseline
from scripts.build_10k_plan import MIXED_METHODS
from scripts.mixed_10k_communication import communication, support_counts


L4_HP = [
    "arm=none", "group_rows=4096", "synth=copula", "synth_rows=64", "q_codec=mean_fp16", "kd_weight=fixed",
    "diagnostic_ids=[506,0,1571,929,3303,2048,4752,4269,504,1,1587,935,3304,2043,4754,4266,512,29,1566,904,3306,2052,4757,4267,"
    "1547,885,3318,2357,4748,4265,1548,886,4747,4279]",
    "diagnostic_rounds=[1,2,5,10,15,20]", "q_collect=online", "q_agg=count", "kd_support=off", "synth_target=soft",
    "anchor=off", "kd_bins=1", "no_kd=false", "study_mode=class", "teacher_rows=1024", "proxy_steps=200", "real_kd=false",
    "real_kd_gate=false", "next_mode=stream", "r_kind=live", "synth_step_floor=16", "w_boot=compact", "diagnostics=false",
    "teacher_diagnostics=false", "external_diagnostics=false", "cop_kmeans_w0=0.5", "cop_kmeans_q=int8", "q_bits=8",
    "synth_tier_min=[4096,16384]", "synth_late_from=25", "cop_kmeans_lite=0", "km_bytes=false", "km2=true", "cop_kmeans=6",
    "cop_bins=64", "km2_frac=0.25", "km2_tau=16", "km2_bits=6", "synth_tier_rows=[[64,64],[16,16],[16,16]]",
    "real_tier_rows=[64,37,37]", "real_select=top", "compact=true"]
MOBIHET_HP = [*L4_HP, "la_mode=off"]   # MobiHet = L4 without logit adjustment (owner 24/11, as ../experiment)


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def source_hash():
    files = [p for folder in ("core", "methods") for p in (ROOT/folder).glob("*.py")]
    files += [Path(__file__), ROOT/"scripts/run_p21_recovery.py",
              ROOT/"scripts/build_10k_plan.py", ROOT/"scripts/mixed_10k_communication.py"]
    h = hashlib.sha256()
    for p in sorted(files):
        h.update(p.relative_to(ROOT).as_posix().encode()); h.update(p.read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", choices=CASES, required=True)
    ap.add_argument("--method", choices=MIXED_METHODS, required=True)
    ap.add_argument("--seed", type=int, choices=(41, 42, 43), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--assignment-dir", type=Path, default=ROOT/"results/mixed-model-10k-v1")
    ap.add_argument("--clients", help="Explicit client panel for diagnostics and FLOP counting")
    ap.add_argument("--group-rows", type=int, default=0, help="Override baseline packing for FLOP counting")
    ap.add_argument("--smoke-clients", type=int, default=0)
    ap.add_argument("--smoke-rows", type=int, default=0, help="Diagnostic only: cap each client's train/test rows")
    ap.add_argument("--stop-after", type=int, default=50)
    ap.add_argument("--max-hours", type=float, default=10.)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--require-resume", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--cnn-loss-scale", type=float, choices=(512, 1024))
    ap.add_argument("--mobihet-arm", choices=("dt", "g0", "nb", "nc"), default="dt")
    args = ap.parse_args()
    started = time.monotonic()
    mapping = load_assignment(args.assignment_dir, args.case)
    models = list(dict(CASES[args.case]))
    if args.cnn_loss_scale is not None and (
        args.method != "v2x_htfl" or "cnn-bigru-attention" not in models
    ):
        ap.error("--cnn-loss-scale requires a V2X-HtFL case with CNN-BiGRU-Attention")
    clients = None
    is_mobihet = args.method == "mobihet"
    if is_mobihet:
        os.environ.setdefault("MOBIHET_RECOVERY_DIR", str(args.out/"recovery"))
    if args.clients:
        clients = sorted(int(c) for c in args.clients.split(","))
        if len(set(clients)) != len(clients) or any(c not in mapping for c in clients):
            ap.error("--clients must contain unique IDs from the locked assignment")
    elif args.smoke_clients:
        if args.smoke_clients < 2*len(models):
            raise ValueError("Smoke must include at least two clients per backbone")
        rng = np.random.default_rng(7)
        clients = []
        for i, model in enumerate(models):
            ids = [cid for cid, name in mapping.items() if name == model]
            count = args.smoke_clients//len(models) + (i < args.smoke_clients%len(models))
            clients.extend(rng.choice(ids, count, replace=False).tolist())
        clients.sort()
    if clients is not None and any(sum(mapping[c] == m for c in clients) < 2 for m in models):
        ap.error("The panel must include at least two clients per backbone")
    hp = dict(rounds=50, seed=args.seed, batch=64, lr_max=1e-3, lr_min=1e-5,
              weight_decay=1e-4, clip=1., group_rows=8192, eval_rows=32768, amp=True)
    if is_mobihet:
        from methods.mobihet_dtabl import HP as ablation_hp
        from methods.mobihet_gen import HP as proposed_hp

        extra = proposed_hp["DT"] if args.mobihet_arm == "dt" else ablation_hp[args.mobihet_arm]
        for item in [*MOBIHET_HP, *extra]:
            key, value = item.split("=", 1)
            try:
                hp[key] = json.loads(value)
            except json.JSONDecodeError:
                hp[key] = value
    if args.group_rows:
        if clients is None or is_mobihet:
            ap.error("--group-rows is a baseline panel option")
        hp["group_rows"] = args.group_rows
    env = fl.Env(width(1), hp, clients=clients, cache=None)
    if args.smoke_rows:
        if clients is None or is_mobihet or args.smoke_rows < 1:
            raise ValueError("Row cap requires an explicit diagnostic client subset")
        from core.data import Split
        def capped(split):
            rows = torch.cat([torch.arange(int(split.off[i]), min(int(split.off[i+1]), int(split.off[i])+args.smoke_rows),
                                           device=env.dev) for i in range(env.K)])
            counts = (split.off[1:]-split.off[:-1]).clamp_max(args.smoke_rows)
            off = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
            return Split(split.X[rows], split.Y[rows], off, split.ids)
        env.train, env.test = capped(env.train), capped(env.test)
        env.n = torch.as_tensor(env.train.sizes, dtype=torch.float32, device=env.dev)
    if not np.array_equal(env.all_ids, np.arange(data.N_CLIENTS) if clients is None else clients):
        raise ValueError("Client coverage differs from the expected assignment scope")
    if clients is None:
        assert set(env.all_ids.tolist()) == set(mapping)
        assert int(env.allreduce(env.n.double().sum())) == data.CONTRACT["split_rows"]["train"]
        ntest = torch.tensor(len(env.test.Y), dtype=torch.int64, device=env.dev)
        assert int(env.allreduce(ntest)) == data.CONTRACT["split_rows"]["test"]
    support = support_counts(env, args.method, mapping, models)
    if is_mobihet:
        if args.mobihet_arm == "dt":
            from methods.mobihet_gen_mixed import Method as MobiHet
        else:
            from methods.mobihet_dtabl_mixed import Method as MobiHet
        method = MobiHet(env, mapping, models)
    else:
        method = Baseline(env, args.method, mapping, models)
    if args.cnn_loss_scale is not None:
        cnn = next(group for group in method.groups if group.name == "cnn-bigru-attention")
        cnn.hp["loss_scale"] = args.cnn_loss_scale
    backend = "eager"
    if args.compile:
        grouped.compile_all()
        # Preserve RNG; each model gate uses dropout-free cfg and only local data.
        rng, gen = torch.get_rng_state(), env.gen.get_state()
        cuda_rng = torch.cuda.get_rng_state(env.dev) if env.dev.type == "cuda" else None
        compile_groups = (
            [(g.model, g.cfg, g.lay, g.hp, g.train, min(4, g.K) * hp["batch"]) for g in method.envs]
            if is_mobihet else
            [(g.name, g.cfg, g.lay, g.hp, env.train, 256) for g in method.groups if len(g.indices)]
        )
        for name, cfg, layout, group_hp, train, gate_rows in compile_groups:
            gcfg = dict(cfg, dropout=0.)
            if "base" in gcfg:
                gcfg["base"] = dict(gcfg["base"], dropout=0.)
            gate_hp = dict(group_hp, group_rows=min(group_hp["group_rows"], gate_rows))
            ok, report = local.compile_gate(layout, train, gcfg, gate_hp,
                                            torch.Generator(device=env.dev).manual_seed(0))
            print("compile", name, ok, report, flush=True)
            if not ok:
                raise RuntimeError(f"Mixed compile gate failed for {name}")
        torch.set_rng_state(rng); env.gen.set_state(gen)
        if cuda_rng is not None: torch.cuda.set_rng_state(cuda_rng, env.dev)
        backend = "compiled"
    args.out.mkdir(parents=True, exist_ok=True)
    groups = (dict((g.model, g) for g in method.envs) if is_mobihet else
              dict((g.name, g) for g in method.groups))
    config = dict(dataset=data.CONTRACT["dataset"], dataset_sha256=data.CONTRACT_SHA256, method=args.method, case=args.case, hp=hp, world=env.world,
                  clients=env.all_ids.tolist(), smoke_rows=args.smoke_rows,
                  assignment_sha256=sha256((args.assignment_dir/f"{args.case}.csv").read_bytes()),
                  source_sha256=source_hash(), backend=backend, payload_bytes=method.payload_bytes(),
                  class_support=support, groups={
                      name: dict(cfg=g.cfg, stored_parameters=g.lay.P, buffers=g.lay.B,
                                 train_amp=g.hp.get("amp", True), group_rows=g.hp["group_rows"])
                      for name, g in groups.items()})
    if args.cnn_loss_scale is not None:
        config["groups"]["cnn-bigru-attention"]["loss_scale"] = cnn.hp["loss_scale"]
    config_hash = sha256(json.dumps(config, sort_keys=True).encode())
    cp = args.out/"checkpoint.json"
    begin = 1
    if cp.exists():
        receipt = json.loads(cp.read_text())
        assert receipt["config_sha256"] == config_hash, "Resume config/source/assignment changed"
        round_no = int(receipt["round"])
        path = args.out/f"checkpoint-r{round_no:03d}"/f"state_rank{env.rank}.pt"
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == receipt["rank_sha256"][path.name]
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert state["round"] == round_no and state["config_sha256"] == config_hash
        method.load_state(state["method"])
        torch.set_rng_state(state["torch_rng"]); env.gen.set_state(state["gen"])
        if state["cuda_rng"] is not None: torch.cuda.set_rng_state(state["cuda_rng"], env.dev)
        del state
        begin = round_no+1
        if env.rank == 0:
            history = args.out/"rounds.jsonl"
            rows = [json.loads(line) for line in history.read_text().splitlines()]
            committed = [row for row in rows if row["round"] <= round_no]
            assert [row["round"] for row in committed] == list(range(1, round_no+1))
            history.write_text("".join(json.dumps(row)+"\n" for row in committed))
    elif args.require_resume or (args.out/"rounds.jsonl").exists():
        raise RuntimeError("History exists without committed checkpoint; refusing fresh restart")
    if env.rank == 0:
        atomic_json(args.out/"config.json", config)
    if env.world > 1: torch.distributed.barrier()

    def save(r):
        folder = args.out/f"checkpoint-r{r:03d}"
        folder.mkdir(exist_ok=True)
        path = folder/f"state_rank{env.rank}.pt"
        body = dict(round=r, config_sha256=config_hash, method=method.state(), gen=env.gen.get_state(),
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(env.dev) if env.dev.type == "cuda" else None)
        torch.save(body, str(path)+".tmp"); os.replace(str(path)+".tmp", path)
        del body
        if env.world > 1: torch.distributed.barrier()
        if env.rank == 0:
            previous = json.loads(cp.read_text())["round"] if cp.exists() else None
            hashes = {}
            for rank in range(env.world):
                name = f"state_rank{rank}.pt"
                with (folder/name).open("rb") as stream:
                    hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
            atomic_json(cp, dict(round=r, config_sha256=config_hash, rank_sha256=hashes))
            if previous is not None and previous != r:
                old = args.out/f"checkpoint-r{int(previous):03d}"
                for rank in range(env.world): (old/f"state_rank{rank}.pt").unlink()
                old.rmdir()
        if env.world > 1: torch.distributed.barrier()

    model_masks = {m: np.array([mapping[int(cid)] == m for cid in env.all_ids]) for m in models}
    saved, last, worst = begin-1, begin-1, 0.
    for r in range(begin, min(50, args.stop_after)+1):
        stop = torch.tensor(float(args.max_hours > 0 and time.monotonic()-started+1.2*worst > args.max_hours*3600), device=env.dev)
        if env.world > 1: torch.distributed.all_reduce(stop, op=torch.distributed.ReduceOp.MAX)
        if stop.item(): break
        t = time.monotonic()
        lr = fl.cosine_lr(r, 50, 1e-3, 1e-5)
        local.begin_round()
        info = method.round(r, lr)
        info.update(local.finish_round(env))
        # Owner 28/11: the eager FLOP count (total_compute.py count) exempts only the AMP skip-fraction rule;
        # skipped steps still run forward/backward. Finite loss and applied steps stay enforced.
        count_mode = os.environ.get("TOTAL_COMPUTE_COUNT") == "1"
        unhealthy = [m for m in models if not (
            info.get(f"health/{m}/finite", True)
            and (count_mode or info.get(f"health/{m}/skipped_frac", 0) < .01)
            and info.get(f"health/{m}/applied_steps", 1) > 0
        )]
        if (not math.isfinite(info["train_loss"]) or (not count_mode and info["skipped_frac"] >= .01)
                or info["applied_steps"] <= 0 or unhealthy):
            raise RuntimeError(f"Training health gate failed: {unhealthy} {info}")
        if count_mode and (info["skipped_frac"] >= .01 or any(
                info.get(f"health/{m}/skipped_frac", 0) >= .01 for m in models)):
            print("COUNT_MODE_SKIP_GATE_EXEMPT", r, {m: info.get(f"health/{m}/skipped_frac") for m in models}, flush=True)
        info.update(communication(config, info, r))
        train_seconds = time.monotonic()-t
        views = method.evaluate() if is_mobihet else method.evaluate(args.out/"predictions"/f"r{r:03d}")
        row = dict(round=r, lr=lr, t_train=train_seconds, t_eval=time.monotonic()-t-train_seconds, **info)
        for view, cms in views.items():
            stat = metrics.summary(cms)
            for key, value in stat.items(): row[f"{view}/{key}"] = value
            for model in models:
                stat = metrics.summary(cms[model_masks[model]])
                for key, value in stat.items(): row[f"model/{model}/{view}/{key}"] = value
        if env.rank == 0:
            np.savez_compressed(args.out/f"cms_r{r:03d}.npz", ids=env.all_ids, **views)
            atomic_json(args.out/f"round_r{r:03d}.json", row)
            with (args.out/"rounds.jsonl").open("a") as handle: handle.write(json.dumps(row)+"\n")
            history = [json.loads(line) for line in (args.out/"rounds.jsonl").read_text().splitlines()]
            with (args.out/"rounds.csv.tmp").open("w", newline="") as handle:
                columns = [k for k, v in row.items() if not isinstance(v, list)]
                writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
                writer.writeheader(); writer.writerows(history)
            os.replace(args.out/"rounds.csv.tmp", args.out/"rounds.csv")
            print(json.dumps({k: v for k, v in row.items() if k in ("round", "t_train", "t_eval", "skipped_frac", "client/f1_macro", "client_proto/f1_macro")}), flush=True)
        last = r
        if r % args.save_every == 0 or r == min(50, args.stop_after): save(r); saved = r
        worst = max(worst, time.monotonic()-t)
    if last > saved: save(last)
    if env.rank == 0:
        atomic_json(args.out/"RUN_STATUS.json", dict(method=args.method, case=args.case, seed=args.seed,
            last_round=last, target_round=50, complete=last == 50, config_sha256=config_hash))
    if env.world > 1: torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
