#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
runner=${POLICY_PYTHON:-/root/autodl-tmp/jepa_instance_bench_20261016/policy_env/bin/python}
"$runner" joint_panel.py freeze
mkdir -p private/logs
jobs=()
for suite in 72 94; do
    for i in 0 1 2; do
        "$runner" -u joint_panel.py run --suite "$suite" --index "$i" >>"private/logs/${suite}_${i}.log" 2>&1 &
        jobs+=("$!")
    done
done
result=0
for pid in "${jobs[@]}"; do
    wait "$pid" || result=1
done
if [ "$result" -ne 0 ]; then exit 1; fi
"$runner" compare.py
