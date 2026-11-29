#!/bin/bash
set -eu
cd "$(dirname "$0")"
arm=${1:-frozen}
python_bin=${POLICY_PYTHON:-/root/autodl-tmp/jepa_instance_bench_20261016/policy_env/bin/python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "$arm" in
    frozen|control_replay) "$python_bin" evaluate.py freeze --arm "$arm" ;;
    trained) "$python_bin" evaluate.py freeze --arm trained --extra blocked_training_20261129/blocked_ranker.py blocked_training_20261129/private_blocked.pt ;;
    *) exit 2 ;;
esac
pids=()
mkdir -p "private/logs/$arm"
for suite in 72 94; do
    for index in 0 1 2; do
        "$python_bin" -u evaluate.py run --arm "$arm" --suite "$suite" --index "$index" >>"private/logs/$arm/${suite}_${index}.log" 2>&1 &
        pids+=("$!")
    done
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
if [ "$status" -ne 0 ]; then exit 1; fi
if [ "$arm" = "control_replay" ]; then
    "$python_bin" check_replay.py
else
    "$python_bin" paired.py --arm "$arm"
fi
