#!/usr/bin/env bash
# Run in a new experiment folder created by new_run.py.
set -euo pipefail
if [[ -e results/cal.csv || -e results/main_total.csv ]]; then
    echo "A previous measurement is present. Create a separate run with new_run.py." >&2
    exit 1
fi
for p in data/{cal,gaussian,defocus,noisy,external}.bin models/cnn.bin results/{external_arrivals.txt,torch_clean_logits.npy}; do
    test -s "$p" || { echo "Missing $p. Complete input preparation." >&2; exit 1; }
done
{
    uname -srm
    if command -v lscpu >/dev/null ; then lscpu 2>/dev/null || head -24 /proc/cpuinfo || true; fi
    echo "Worker core"
    printenv CORE || echo unrestricted
    python3 -V
    (c++ --version || true)
} > results/platform.txt
make -B
bash measure.sh
python3 calibrate.py
for d in gaussian defocus noisy; do
    ./schedule replay "$d" "results/replay_$d.csv"
done
bash wall.sh
./schedule check gaussian results/native_check.csv
python3 analyse.py
python3 verify.py --images | tee results/verification.json
python3 figures.py
