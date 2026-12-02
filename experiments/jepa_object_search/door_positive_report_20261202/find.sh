#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source ops/hm3d_val_env.sh
export CUDA_VISIBLE_DEVICES="" LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 EGL_PLATFORM=surfaceless
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export LD_PRELOAD="$NAV_ROOT/shared_report_visibility_20261201/mesa_software_only.so"
cd "$BENCH_DIR"
exec nice -n 15 "$MOST_EVAL_PYTHON" -B -u "$NAV_ROOT/door_positive_report_20261202/find_opportunities.py" "$@"
