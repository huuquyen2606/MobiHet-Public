"""MobiHet DT ablation on one mixed-model case (owner 02/12/2026): scripts/run_mixed_l4.py
unchanged, with methods/mobihet_dtabl_mixed.py and the arm's hp (methods/mobihet_dtabl.HP) on top of MOBIHET_HP. Same CLI plus --dtabl.

    torchrun --standalone --nproc_per_node=2 scripts/run_mixed_dtabl.py --dtabl g0 --case case2 --seed 42 --out runs/x --compile
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from methods.mobihet_dtabl import HP as DTABL_HP
from methods.mobihet_dtabl_mixed import Method
from scripts import run_mixed_l4 as R


def main():
    argv = sys.argv[1:]
    assert argv.count("--dtabl") == 1, "--dtabl <none|g0|nb|nc> is required"
    i = argv.index("--dtabl")
    arm = argv[i + 1]
    assert arm in DTABL_HP, arm
    del argv[i:i + 2]
    l4_hp = R.l4_hp
    R.l4_hp = lambda seed, overrides=(): l4_hp(seed, [*DTABL_HP[arm], *overrides])
    R.Method = Method
    sys.argv = [str(ROOT / "scripts/run_mixed_l4.py"), *argv]
    R.main()


if __name__ == "__main__":
    main()
