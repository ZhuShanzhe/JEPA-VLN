#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
policy=${POLICY_PYTHON:-/root/autodl-tmp/jepa_instance_bench_20261016/policy_env/bin/python}
sim=../simulation/habitat-env/bin/python
mkdir -p private/logs
jobs=()
for suite in 72 94; do
    for i in 0 1 2; do
        (
            "$policy" capture_seven.py "$suite" "$i"
            "$sim" check_seven.py --suite "$suite" --index "$i"
        ) > "private/logs/audit_${suite}_${i}.log" 2>&1 &
        jobs+=("$!")
    done
done
result=0
for pid in "${jobs[@]}"; do
    wait "$pid" || result=1
done
if [ "$result" -ne 0 ]; then exit 1; fi
"$sim" check_seven.py
