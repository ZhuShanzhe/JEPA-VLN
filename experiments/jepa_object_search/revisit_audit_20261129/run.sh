#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
sim=../simulation/habitat-env/bin/python
policy=/root/autodl-tmp/jepa_instance_bench_20261016/policy_env/bin/python
mkdir -p private
"$sim" compare.py
pids=()
for suite in 72 94; do
  for i in 0 1 2; do
    ( "$policy" replay.py capture "$suite" "$i" && "$sim" replay.py branch "$suite" "$i" ) > "private/audit_${suite}_${i}.log" 2>&1 &
    pids+=("$!")
  done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [ "$status" -ne 0 ]; then exit "$status"; fi
"$sim" replay.py summary
