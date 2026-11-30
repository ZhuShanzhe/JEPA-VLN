#!/usr/bin/env bash
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/.."
source ops/hm3d_val_env.sh
cd "$BENCH_DIR"
exec "$MOST_EVAL_PYTHON" -B "$here/check_camera.py"
