"""Run one MobiHet ablation on a mixed-backbone scenario."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from methods.mobihet_dtabl import HP as DTABL_HP
from methods.mobihet_dtabl_mixed import Method
from scripts import run_mixed_mobihet as R


def main():
    argv = sys.argv[1:]
    assert argv.count("--dtabl") == 1, "--dtabl <none|g0|nb|nc> is required"
    i = argv.index("--dtabl")
    arm = argv[i + 1]
    assert arm in DTABL_HP, arm
    del argv[i:i + 2]
    mobihet_hp = R.mobihet_hp
    R.mobihet_hp = lambda seed, overrides=(): mobihet_hp(seed, [*DTABL_HP[arm], *overrides])
    R.Method = Method
    sys.argv = [str(ROOT / "scripts/run_mixed_mobihet.py"), *argv]
    R.main()


if __name__ == "__main__":
    main()
