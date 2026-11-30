#!/usr/bin/env bash
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/.."
source ops/hm3d_val_env.sh
cd "$BENCH_DIR"
export LIBGL_ALWAYS_SOFTWARE=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$MOST_EVAL_PYTHON" -B -u "$here/replay_physics.py"
"$MOST_EVAL_PYTHON" -B -u "$here/mirror_rgb.py"
"$MOST_EVAL_PYTHON" -B -u "$here/translation.py"
exec "$MOST_EVAL_PYTHON" -B -u "$here/verify.py"
