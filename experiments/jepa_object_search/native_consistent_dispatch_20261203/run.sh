#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source ops/hm3d_val_env.sh
test "$1" = 32 && test "$2" = consistent_dispatch
export NAV_DEBUG_ROOT="$NAV_ROOT/mapping_runtime/runs"
export NAV_RUN_ID="$3" VGGT_SLAM_HOST=127.0.0.1 VGGT_SLAM_PORT=18634
export MOST_EXPERIMENT_MODEL=gpt-4o-2024-11-20
source "$NAV_ROOT/private_runtime/most_vlm/activate.sh"
export NAV_CAPTION_API_MODEL="$NAV_VLM_MODEL" NAV_REQUIRE_CAPTION_PREFLIGHT=1
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir "$NAV_DEBUG_ROOT/$NAV_RUN_ID"
cd "$BENCH_DIR"
exec "$MOST_EVAL_PYTHON" -B "$NAV_ROOT/native_consistent_dispatch_20261203/consistent_run.py" "$4"
