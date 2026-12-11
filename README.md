# MobiHet

MobiHet is a federated learning method for multiclass misbehavior detection in vehicle-to-everything communication. It supports heterogeneous client backbones. Each client retains a personalized model, exchanges compressed distribution statistics during bootstrap, and shares class-level predictions during training.

## Dataset

The experiments use **VeReMi NextGen**, a dataset of simulated cooperative awareness messages with 15 attack types and benign traffic. The preprocessing pipeline produces 77 input features. The first partition contains 5,343 receiving vehicles. The second subdivides selected vehicles within the existing folds to obtain 10,003 clients. Each partition contains 37,361,273 training and validation examples and 9,347,679 held-out test examples.

Artur Hermann, Jan-Niklas Remmers, Dennis Eisermann, Benjamin Erb, and Frank Kargl. 2026. *VeReMi NextGen: A Dataset for Evaluating Misbehavior Detection Systems in VANETs*. IEEE Vehicular Networking Conference (VNC). [Dataset download on Zenodo](https://doi.org/10.5281/zenodo.19665762) · [Dataset documentation](https://veremi-dataset.github.io/veremi-nextgen).

## Repository

| Directory | Contents |
| --- | --- |
| `preprocessing/` | Raw-log conversion, chronological splitting, feature extraction, scaling, and subclient partitioning |
| `proposed/` | MobiHet experiment entry point |
| `baseline/` | Federated and centralized baseline entry point |
| `ablation/` | G0 removes generated data, NB removes row budgeting, and NC removes compression |
| `experiments/run.py` | Shared launcher for all scenarios and methods |
| `runtime/scenarios/` | 18 scenario configurations and the fixed mixed-backbone assignments |
| `runtime/engines/` | Training and model code used by the launcher |

## Experimental protocol

The study evaluates six single-backbone scenarios and three mixed-backbone scenarios at both client scales. FeatureBERT is a single-backbone scenario. In mixed scenarios, FeatureBERT uses the shared mixed-backbone runtime and the method's configured adapter. The standard federated schedule uses 50 rounds, one local epoch per round, and seeds 41, 42, and 43. CANPerFL uses a FedAvg model trained for 50 rounds, followed by 10 fine-tuning rounds. Global models are evaluated on the full test set. Personalized model results pool the confusion matrices from each client's held-out partition.

## Running the code

Create the environment with `conda env create -f environment.yml` and activate it with `conda activate mobihet`. Production training used two NVIDIA T4 GPUs.

Set `VNX_RAW` to the extracted logs, organized as `scenario/world/split/receiver.json`. Set `VNX_WORK` to a writable staging directory and `INTAS_NET` to the original `ingolstadt.net.xml` from the upstream simulator source.

```bash
cd preprocessing
export VNX_STAGING="$VNX_WORK/_staging"
python src/legacy_vnx/build_staging.py
python -m src.v2.build --out data/v2
python -m src.v2.raw --v2 data/v2 --out data/raw-split
python scripts/analysis/map_sidecar.py data/raw-split data/v2 "$INTAS_NET" data/map
python scripts/analysis/p4_sidecar.py data/v2 data/p4
python -m src.v2.scale fit --data data/v2 --extra data/map data/p4 --features configs/veremi-nextgen-features.json --out data/scaler.json
python -m src.v2.scale apply --data data/v2 --extra data/map data/p4 --scaler data/scaler.json --out data/veremi-nextgen-5k
cp data/v2/clients.parquet data/veremi-nextgen-5k/
cp ../runtime/engines/5k/knowledge/label_mapping.json data/veremi-nextgen-5k/
python -m src.v2.subclients --data data/veremi-nextgen-5k --out data/veremi-nextgen-10k
cd ..
```

Select one directory under `runtime/scenarios/5k/` or `runtime/scenarios/10k/` and set `MOBIHET_DATA_ROOT` to the absolute path of the corresponding processed dataset. Each directory fixes the scale and scenario, including FeatureBERT. Select the experiment component on the command line. Run the following examples from the repository root.

```bash
torchrun --standalone --nproc-per-node=2 experiments/run.py runtime/scenarios/5k/mlp proposed --seed 42 --out outputs/mobihet --compile
torchrun --standalone --nproc-per-node=2 experiments/run.py runtime/scenarios/5k/mlp baseline --method fedavg --seed 42 --out outputs/fedavg --compile
torchrun --standalone --nproc-per-node=2 experiments/run.py runtime/scenarios/5k/mlp ablation --arm g0 --seed 42 --out outputs/g0 --compile
```

Run `python experiments/run.py runtime/scenarios/5k/bert proposed --help` to inspect the options for a specific configuration and component. For a short installation check with processed data, run the baseline example with `python` in place of `torchrun --standalone --nproc-per-node=2`, omit `--compile`, and append `--clients 0,1 --rounds 1`.

A successful smoke run writes one round to `outputs/fedavg/rounds.jsonl`. Full runs write round-level metrics to their output directories.

For CANPerFL, first train FedAvg with the same scale, backbone, and seed. Pass its round-50 state to the baseline entry point using `--fedavg-state`. For a 5k centralized baseline, build the cache with `python runtime/engines/5k/scripts/prepare_central_cache.py --cache cache/central`, then select `baseline --method centralized` and pass `--cache cache/central`.
