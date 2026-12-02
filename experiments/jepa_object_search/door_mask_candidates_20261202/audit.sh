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
if [[ "${1:-clip}" == "opportunities" ]]; then
    exec nice -n 15 "$MOST_EVAL_PYTHON" -B "$NAV_ROOT/door_mask_candidates_20261202/audit_opportunities.py"
fi
if [[ "${1:-clip}" == "score-prefix" ]]; then
    exec nice -n 15 "$MOST_EVAL_PYTHON" -B "$NAV_ROOT/door_mask_candidates_20261202/audit_interrupted.py" score-prefix
fi
if [[ "${1:-clip}" == "interrupted" ]]; then
    exec nice -n 15 "$MOST_EVAL_PYTHON" -B -u "$NAV_ROOT/door_mask_candidates_20261202/audit_interrupted.py"
fi
if [[ "${1:-clip}" == "full" ]]; then
    exec nice -n 15 "$MOST_EVAL_PYTHON" -B -u "$NAV_ROOT/door_mask_candidates_20261202/full_episode.py" audit
fi
if [[ "${1:-clip}" == "full-diagnostic" ]]; then
    exec nice -n 15 "$MOST_EVAL_PYTHON" -B -u "$NAV_ROOT/door_mask_candidates_20261202/full_episode.py" audit-diagnostic
fi
nice -n 15 "$MOST_EVAL_PYTHON" -B -u "$NAV_ROOT/door_mask_candidates_20261202/clip.py" audit
nice -n 15 "$MOST_EVAL_PYTHON" -B -u "$NAV_ROOT/door_mask_candidates_20261202/inspect_live.py"
