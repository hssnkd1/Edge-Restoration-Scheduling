"""Rebuild all four trace experiments and their analyses in a fresh directory."""
import argparse
import subprocess
import sys
import shutil
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("destination", type=Path, help="Directory to create for the replay")
parser.add_argument("--repeat", action="store_true", help="Check the second host series")
args = parser.parse_args()
root = Path(__file__).resolve().parent
src = root / "repeat" if args.repeat else root
dest = args.destination.resolve()
dest.mkdir(parents=True, exist_ok=False)
def run(*cmd):
    subprocess.run(cmd, cwd=dest, check=True)
def script(name):
    run(sys.executable, name + ".py")
def compare(relpath):
    a, b = src/relpath, dest/relpath
    if a.read_bytes() == b.read_bytes():
        print("Byte match", relpath, flush=True)
        return
    if a.suffix not in (".csv", ".jobs"):
        raise RuntimeError("Expected identical file " + relpath)
    pd.testing.assert_frame_equal(pd.read_csv(a), pd.read_csv(b), check_exact=False,
                                  rtol=1e-10, atol=1e-9)
    print("Values match within rounding tolerance", relpath, flush=True)

for p in ("results", "models", "figures"):
    (dest/p).mkdir()
for mask in ("*.hpp", "*.cpp", "Makefile", "calibrate.py", "verify.py", "analyse.py", "figures.py",
             "results/cal.csv", "results/gaussian.csv", "results/defocus.csv", "results/noisy.csv",
             "results/external.csv", "results/external_arrivals.txt", "results/arm_*", "results/wall_*",
             "results/torch_clean_logits.npy", "results/clean_logits.bin"):
    base = src if mask.startswith("results/") else root
    for p in base.glob(mask):
        shutil.copy2(p, dest / p.relative_to(base))
run("make", "schedule")
script("calibrate")
for p in ("models/policy.txt", "results/cells.csv", "results/arrivals.txt"):
    compare(p)
for dataset in ("gaussian","defocus","noisy","external"):
    p = f"results/replay_{dataset}.csv"
    run("./schedule", "replay", dataset, p)
    compare(p)
run("./schedule","check", "gaussian", "results/native_check.csv")
compare("results/native_check.csv")
compare("results/native_check.csv.jobs")
script("analyse")
for prefix in ("main", "host", "shift"):
    for group in ("total", "load", "ci", "input", "design"):
        compare(f"results/{prefix}_{group}.csv")
for q in ("changes", "restoration", "timings"):
    compare(f"results/{q}.csv")
script("verify")
script("figures")
print("Replay, aggregate and archived job checks passed. Outputs in", dest)
