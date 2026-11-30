#!/usr/bin/env bash
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/.."
source ops/hm3d_val_env.sh
source mapping_runtime/weights.env
source mapping_runtime/env_build/activate_mapping.sh
export PYTHONPATH="$NAV_ROOT/private_sources/MOST-Nav:$PYTHONPATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec "$NAV_ROOT/mapping_runtime/env/bin/python" -Bu "$here/geometry_replay.py" "$@"
