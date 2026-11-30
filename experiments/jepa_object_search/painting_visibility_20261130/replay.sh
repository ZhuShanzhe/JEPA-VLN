#!/usr/bin/env bash
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/.."
source ops/hm3d_val_env.sh
cd "$BENCH_DIR"
export LIBGL_ALWAYS_SOFTWARE=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
program=sweep
if [[ ${1:-} == --walk ]]; then program=walk; shift; fi
if [[ ${1:-} == --full ]]; then program=full_resolution; shift; fi
if [[ ${1:-} == --terminal ]]; then program=terminal; shift; fi
exec "$MOST_EVAL_PYTHON" -B -u "$here/$program.py" "$@"
