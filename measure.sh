#!/usr/bin/env bash
set -eu
# Run each trace on a single worker. Set CORE to restrict CPU affinity.
runner=()
if [[ -n "${CORE:-}" ]]; then runner=(taskset -c "$CORE"); fi
"${runner[@]}" ./profile cal results/cal.csv
"${runner[@]}" ./profile gaussian results/gaussian.csv 10000 results/clean_logits.bin
"${runner[@]}" ./profile defocus results/defocus.csv
"${runner[@]}" ./profile noisy results/noisy.csv
