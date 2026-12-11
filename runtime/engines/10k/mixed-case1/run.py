"""Run this scenario with a selected experiment component."""
from pathlib import Path
import sys

DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY.parents[3]))
from experiments.run import main

if __name__ == "__main__":
    main(DIRECTORY)
