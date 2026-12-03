#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
source ops/hm3d_val_env.sh
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$BENCH_DIR"
endpoint="$NAV_ROOT/native_consistent_dispatch_20261203/full"
if [[ "$1" == prepare ]]; then
    exec "$MOST_EVAL_PYTHON" -B "$endpoint/whole_scene.py" --preflight
fi
if [[ "$1" == audit ]]; then
    "$MOST_EVAL_PYTHON" -B "$endpoint/audit_run.py" physical "$2"
    exec "$NAV_ROOT/mapping_runtime/env/bin/python" -B "$endpoint/audit_run.py" source "$2"
fi
test "$1" = 32 && test "$2" = full
export NAV_DEBUG_ROOT="$NAV_ROOT/mapping_runtime/runs"
export NAV_RUN_ID="$3" VGGT_SLAM_HOST=127.0.0.1 VGGT_SLAM_PORT=18634
export MOST_EXPERIMENT_MODEL=gpt-4o-2024-11-20
source "$NAV_ROOT/private_runtime/most_vlm/activate.sh"
export NAV_CAPTION_API_MODEL="$NAV_VLM_MODEL" NAV_REQUIRE_CAPTION_PREFLIGHT=1
mkdir "$NAV_DEBUG_ROOT/$NAV_RUN_ID"
exec "$MOST_EVAL_PYTHON" -B "$endpoint/whole_scene.py" "$4"
