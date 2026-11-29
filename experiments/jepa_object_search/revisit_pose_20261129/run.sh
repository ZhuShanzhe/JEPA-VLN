#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=${POLICY_PYTHON:-/root/autodl-tmp/jepa_instance_bench_20261016/policy_env/bin/python}
"$p" check_memory.py
"$p" panel.py freeze
mkdir -p private/logs
pids=()
for suite in 72 94; do
    for index in 0 1 2; do
        "$p" -u panel.py run --suite "$suite" --index "$index" >>"private/logs/${suite}_${index}.log" 2>&1 &
        pids+=("$!")
    done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
