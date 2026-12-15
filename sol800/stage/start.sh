#!/usr/bin/env bash
set -euo pipefail
umask 077
stage="$(cd "$(dirname "$0")" && pwd)"
cd "$stage/.."
source ops/hm3d_val_env.sh
rt="$NAV_ROOT/mapping_runtime"
repo="$NAV_ROOT/private_sources/MOST-Nav"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$stage:$rt/probes:$rt/harness:$repo:$BENCH_DIR/evaluation/main:$BENCH_DIR"
out="$stage/trial19"
(cd "$stage" && sha256sum --status -c policy.sha256)
mkdir "$out"
sha256sum "$stage"/{run_case.py,start.sh,level_branches.py,object_boundary.py,adaptive_exploration.py,unit_context.py,point_bridge.py,coobjects.py,evidence_vote.py,panel_evidence.py,attachment_class.py,fast_votes.py,arrival_scope.py,visual_approach.py,category_history.py,local_side.py,local_dispatch.py,area_evidence.py,category_evidence.py,exit_memory.py,evidence_rooms.py,metric_passage.py,progress_leg.py,surface_rebind.py,origin_guard.py,origin_bypass.py,instance_priority.py,cross_view_cleanup.py,persistent_revisit.py,view_rank.py,relook_budget.py,room_exit_survey.py,reliability_identity.py,astra_completion.py,native_metric_anchor.py,observed_report.py,history_observation_review.py,metric_instance_geometry.py,submap_snapshot.py} > "$out/frozen_files.sha256"
(
    source "$rt/weights.env"
    source "$rt/env_build/activate_mapping.sh"
    cd "$repo"
    exec "$rt/env/bin/python" -B -u "$stage/run_case.py" mapper
) > "$out/mapper.log" 2>&1 &
mapper_pid=$!
trap 'kill "$mapper_pid" 2>/dev/null || true; wait "$mapper_pid" 2>/dev/null || true' EXIT
ready=0
for _ in $(seq 1 180); do
    if "$MOST_EVAL_PYTHON" -c 'import socket; socket.create_connection(("127.0.0.1", int(__import__("os").environ.get("CONFLICT_MAPPER_PORT","19143"))), timeout=.5).close()' 2>/dev/null; then
        ready=1
        break
    fi
    kill -0 "$mapper_pid"
    sleep 1
done
test "$ready" -eq 1
cd "$BENCH_DIR"
"$MOST_EVAL_PYTHON" -B -u "$stage/run_case.py" policy > "$out/policy.log" 2>&1
