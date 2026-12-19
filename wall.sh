#!/usr/bin/env bash
set -eu
runner=()
if [[ -n "${CORE:-}" ]]; then runner=(taskset -c "$CORE"); fi
"${runner[@]}" ./profile external results/external.csv
./schedule replay external results/replay_external.csv
for d in gaussian defocus noisy;do
  "${runner[@]}" ./schedule live "$d" "results/wall_$d.csv"
done
