"""Run an experiment using the selected scenario directory."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.launch import main as launch


def main(directory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if directory is None:
        parser.add_argument("configuration", type=Path, help="experiment directory containing config.json")
    parser.add_argument("component", choices=("proposed", "baseline", "ablation"))
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if directory is None:
        directory = args.configuration
    if not directory.exists() and directory.resolve().is_relative_to(ROOT / "experiments"):
        directory = ROOT / "runtime" / "scenarios" / directory.resolve().relative_to(ROOT / "experiments")
    try:
        configuration = json.loads((directory / "config.json").read_text())
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not isinstance(configuration, dict):
        parser.error("config.json must contain a JSON object")
    launch(args.component, configuration=configuration, argv=args.options)


if __name__ == "__main__":
    main()
