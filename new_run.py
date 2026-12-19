"""Create an independent experiment directory without copying old timing results."""
import argparse
import shutil
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("target", type=Path, help="New directory to create")
args = parser.parse_args()
dest = args.target.resolve()
src = Path(__file__).resolve().parent
dest.mkdir(parents=True, exist_ok=False)
for p in ("models", "results", "figures", "data"):
    (dest/p).mkdir()
for mask in ("*.cpp", "*.hpp", "Makefile", "*.sh", "requirements*.txt", "sources.json",
             "fetch.py", "train.py", "external.py", "calibrate.py", "analyse.py",
             "figures.py", "verify.py", "meter.py", "test_meter.py", "MEASUREMENT.md", "models/cnn.pt"):
    for source in src.glob(mask):
        shutil.copy2(source, dest / source.relative_to(src))
# The first eight release blocks are reused for transfer. Calibration regenerates
# the same arrivals independently of the timing estimates.
shutil.copy2(src/"results/arrivals.txt", dest/"results/arrivals.txt")
print(f"Created {dest}. Run fetch.py, train.py and external.py there, then bash profile_device.sh.")
