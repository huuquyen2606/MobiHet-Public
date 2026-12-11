"""Generate and validate the locked 10,003-client experiment matrix."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("dagsnet", "bert", "cnn-bigru-attention", "mlp", "tabm", "sae")
METHODS = ("fedavg", "fedprox", "afpha", "fd_ids", "apfed", "lwfednids", "canperfl",
           "tinyproto", "pfedes", "nilm", "fedtgp", "perfedskd", "fedproto", "v2x_htfl")
MIXED_METHODS = ("fedproto", "fedtgp", "tinyproto", "v2x_htfl", "pfedes", "mobihet")
CASES = ("case1", "case2", "case3")
SEEDS = (41, 42, 43)


def build_plan():
    rows = []
    for model in MODELS:
        for seed in SEEDS:
            run_id = f"central-10k-{model}-e50" + ("" if seed == 42 else f"-s{seed}")
            rows.append({"id": run_id, "kind": "centralized", "model": model,
                         "seed": seed, "epochs": 50, "builder": "scripts/build_central_backbones.py",
                         "phase": "centralized", "depends_on": []})
    for model in MODELS:
        builder = ("scripts/gen_notebook.py" if model == "dagsnet" else
                   "bert/scripts/gen_notebook.py" if model == "bert" else
                   "scripts/build_tabm_fl.py")
        for method in METHODS:
            for seed in SEEDS:
                run_id = f"{model}-10k-fl-{method.replace('_', '-')}-s{seed}"
                parent = f"{model}-10k-fl-fedavg-s{seed}" if method == "canperfl" else None
                rows.append({"id": run_id, "kind": "single", "model": model, "method": method,
                             "seed": seed, "rounds": 10 if method == "canperfl" else 50,
                             "builder": builder, "phase": "single-canperfl" if parent else "single-main",
                             "depends_on": [parent] if parent else []})
    for case in CASES:
        for method in MIXED_METHODS:
            for seed in SEEDS:
                revision = "a3"
                run_id = f"mix128-10k-{case}-{method.replace('_', '-')}-s{seed}-{revision}"
                rows.append({"id": run_id, "kind": "mixed", "case": case, "method": method,
                             "seed": seed, "rounds": 50, "builder": "scripts/build_mixed_fl.py",
                             "phase": "mixed", "revision": revision, "depends_on": []})
    return rows


def validate(rows):
    ids = [row["id"] for row in rows]
    assert len(rows) == 324 and len(set(ids)) == 324
    assert sum(row["kind"] == "centralized" for row in rows) == 18
    assert sum(row["kind"] == "single" for row in rows) == 252
    assert sum(row["kind"] == "mixed" for row in rows) == 54
    known = set(ids)
    for row in rows:
        assert set(row["depends_on"]) <= known
    assert sum(bool(row["depends_on"]) for row in rows) == len(MODELS) * len(SEEDS)


def main():
    rows = build_plan()
    validate(rows)
    out = ROOT / "results" / "10k-experiment-plan.json"
    out.write_text(json.dumps({"dataset": "veremi-nextgen-v4-scaled-10k-clients",
                               "client_count": 10003, "total_runs": len(rows), "runs": rows},
                              indent=2) + "\n", encoding="utf-8")
    print(out)
    print("centralized=18 single=252 mixed=54 total=324")


if __name__ == "__main__":
    main()
