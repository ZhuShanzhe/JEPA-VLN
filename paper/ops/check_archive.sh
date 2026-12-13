#!/usr/bin/env bash
# Usage: bash ops/check_archive.sh [--deep] [--native]
set -euo pipefail
umask 077
paper="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$paper"
printf '%s  %s\n' b3155fff69505eed204bcd92423bef54a6f0e1266281c4fac82ac3b6fb7c6576 manifests/freeze.json | sha256sum -c -
cd ..
source ops/hm3d_val_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
"$MOST_EVAL_PYTHON" -B "$paper/ops/verify_release.py" "$@"
export PYTHONPATH="$paper/release/policy:$NAV_ROOT/private_sources/MOST-Nav:$BENCH_DIR/evaluation/main:$BENCH_DIR:$NAV_ROOT/mapping_runtime/harness"
"$MOST_EVAL_PYTHON" -B -m unittest discover -s "$paper/tests" -p 'test_*.py'
"$MOST_EVAL_PYTHON" -B "$paper/ops/probe_versions.py" policy
(
    source "$NAV_ROOT/mapping_runtime/env_build/activate_mapping.sh"
    "$NAV_ROOT/mapping_runtime/env/bin/python" -B "$paper/ops/probe_versions.py" mapping
)
"$NAV_ROOT/b_verification/env/bin/python" -B "$paper/ops/probe_versions.py" vision
