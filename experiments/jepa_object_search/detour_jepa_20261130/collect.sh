#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
py="${HABITAT_PYTHON:-python}"
pids=()
tag=base
if [[ ${1:-} == --extra ]]; then tag=extra; fi
for ix in 0 1 2 3 4 5; do
    "$py" -B -u collect.py "$ix" 6 "$@" >"collect_${tag}_${ix}.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
