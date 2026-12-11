"""Dispatch isolated experiment jobs to their scale-specific runtime."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
BASELINES = ("fedavg", "fedprox", "afpha", "fd_ids", "apfed", "lwfednids", "canperfl",
             "tinyproto", "pfedes", "nilm", "fedtgp", "perfedskd", "fedproto", "v2x_htfl")
MIXED_BASELINES = ("fedproto", "fedtgp", "tinyproto", "pfedes", "v2x_htfl")
SCENARIOS = ("dagsnet", "bert", "mlp", "sae", "tabm", "cnn-bigru",
             "mixed-case1", "mixed-case2", "mixed-case3")


def main(component, *, configuration=None, argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    if configuration is None:
        parser.add_argument("--scale", choices=("5k", "10k"), required=True)
        parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    else:
        scale, scenario = configuration.get("scale"), configuration.get("scenario")
        if scale not in ("5k", "10k") or scenario not in SCENARIOS:
            parser.error("Configuration must identify a supported scale and scenario")
        parser.set_defaults(scale=scale, scenario=scenario)
        parser.description = f"{component} experiment for {scale}/{scenario}"
    parser.add_argument("--seed", type=int, choices=(41, 42, 43), required=True)
    parser.add_argument("--out", type=Path, required=True)
    if component == "baseline":
        parser.add_argument("--method", choices=(*BASELINES, "centralized"), required=True)
        parser.add_argument("--fedavg-state", type=Path)
    if component == "ablation":
        parser.add_argument("--arm", choices=("g0", "nb", "nc"), required=True)
    args, options = parser.parse_known_args(argv)
    if configuration is not None and any(
        value.split("=", 1)[0] in ("--scale", "--scenario") for value in options
    ):
        parser.error("Scale and scenario are fixed by the selected configuration")
    if "--set" in options:
        parser.error("Use the named experiment options to preserve the reported hyperparameters")
    if "--cache" in options:
        index = options.index("--cache") + 1
        if index < len(options) and options[index] and not options[index].startswith("-"):
            options[index] = str(Path(options[index]).resolve())
    cwd = ROOT / "shared" / args.scale
    runner = "run_fl"
    hp = [f"seed={args.seed}"]
    flags = ["--out", str(args.out.resolve())]
    backbone = "cnn-bigru-attention" if args.scenario == "cnn-bigru" else args.scenario
    mixed = backbone.startswith("mixed-")
    if backbone == "bert":
        featurebert_runtime = ROOT / "engines" / args.scale / args.scenario / "implementation"

    if component == "baseline":
        method = args.method
        if method == "centralized":
            if mixed or args.scale == "10k":
                parser.error("Published centralized results are available only for the 5k single-backbone scenarios")
            runner = "run_central_backbones"
            model = "sae-ce" if backbone == "sae" else backbone
            flags += ["--model", model, "--seed", str(args.seed)]
        elif mixed:
            if method not in MIXED_BASELINES:
                parser.error("This baseline requires a uniform backbone")
            runner = "run_mixed_fl"
            flags += ["--method", method]
        else:
            flags += ["--method", method]
            if method == "tinyproto":
                hp.append("mu=0.00015")
            if method == "canperfl":
                if args.fedavg_state is None:
                    parser.error("CANPerFL requires --fedavg-state pointing to its FedAvg R50 input")
                hp.append(f"init={args.fedavg_state.resolve()}")
                flags += ["--rounds", "10"]
    elif mixed:
        if args.scale == "10k":
            runner = "run_mixed_fl"
            arm = args.arm if component == "ablation" else "dt"
            flags += ["--method", "mobihet", "--mobihet-arm", arm]
        elif component == "proposed":
            runner = "run_mixed_proposed"
            flags += ["--gen", "DT"]
        else:
            runner = "run_mixed_ablation"
            flags += ["--dtabl", args.arm]
    else:
        method = "mobihet_gen" if component == "proposed" else "mobihet_dtabl"
        if backbone == "bert":
            cwd = featurebert_runtime
            runner = "run_featurebert"
        sys.path.insert(0, str(cwd))
        if backbone == "bert":
            import core
            from core import local_training

            core.local = local_training
            sys.modules["core.local"] = local_training
        module = __import__(f"methods.{method}", fromlist=["HP"])
        arm = "DT" if component == "proposed" else args.arm
        hp += json.loads((ROOT / "mobihet_hparams.json").read_text()) + module.HP[arm]
        flags += ["--method", method]

    if mixed:
        flags += ["--case", backbone.removeprefix("mixed-"), "--seed", str(args.seed)]
    elif runner != "run_central_backbones":
        if backbone == "bert" and component == "baseline":
            cwd = featurebert_runtime
        elif backbone != "bert":
            flags += ["--backbone", backbone]
        options += ["--set", *hp]

    if os.environ.get("MOBIHET_DATA_ROOT"):
        os.environ["V4_ROOT"] = os.environ["MOBIHET_DATA_ROOT"]
    for variable in ("V4_ROOT", "V4_NPY"):
        if os.environ.get(variable):
            os.environ[variable] = str(Path(os.environ[variable]).resolve())
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("MOBIHET_RECOVERY_DIR", str(args.out.resolve() / "recovery"))
    os.chdir(cwd)
    sys.path.insert(0, str(cwd))
    path = cwd / "scripts" / f"{runner}.py"
    sys.argv = [str(path), *flags, *options]
    runpy.run_path(str(path), run_name="__main__")
