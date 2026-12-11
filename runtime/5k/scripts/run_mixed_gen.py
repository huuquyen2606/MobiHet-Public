"""MobiHet with a GEN generator arm on one mixed-model case (owner 02/12/2026: MobiHet DT = main method): scripts/run_mixed_l4.py
unchanged, with methods/mobihet_gen_mixed.py and the arm's hp (methods/mobihet_gen.HP) on top of MOBIHET_HP. Same CLI plus --gen.

    torchrun --standalone --nproc_per_node=2 scripts/run_mixed_gen.py --gen DT --case case2 --seed 42 --out runs/x --compile
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from methods.mobihet_gen import HP as GEN_HP
from methods.mobihet_gen_mixed import Method
from scripts import run_mixed_l4 as R


def main():
    argv = sys.argv[1:]
    assert argv.count("--gen") == 1, "--gen <arm of methods/mobihet_gen.HP> is required"
    i = argv.index("--gen")
    arm = argv[i + 1]
    assert arm in GEN_HP, arm
    del argv[i:i + 2]
    l4_hp = R.l4_hp
    R.l4_hp = lambda seed, overrides=(): l4_hp(seed, [*GEN_HP[arm], *overrides])
    R.Method = Method
    sys.argv = [str(ROOT / "scripts/run_mixed_l4.py"), *argv]
    R.main()


if __name__ == "__main__":
    main()
