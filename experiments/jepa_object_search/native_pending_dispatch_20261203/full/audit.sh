#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
source ops/hm3d_val_env.sh
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet PYTHONDONTWRITEBYTECODE=1
cd "$BENCH_DIR"
"$MOST_EVAL_PYTHON" -B "$NAV_ROOT/native_pending_dispatch_20261203/full/audit.py" "$@"
if [[ "$1" != "--preflight" ]]; then
    "$NAV_ROOT/mapping_runtime/env/bin/python" -B "$NAV_ROOT/native_pending_dispatch_20261203/full/evidence_sources.py" "$1"
fi
