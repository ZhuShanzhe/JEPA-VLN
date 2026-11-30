"""Join online map snapshots with offline physical witnesses. Raw poses and object IDs stay private."""
from pathlib import Path
from collections import Counter
import json
import re

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RT=ROOT/"mapping_runtime"
CAM=RT/"pilots/most_live_revisit_20261129"


def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(s) for s in p.read_bytes().splitlines() if s.strip()]


def main():
    summary=[]
    for entry in read(RT/"pilots/jepa_round1_five_20261120/panel.json")["rows"]:
        n,eid=entry["ordinal"],entry["episode_id"]
        case=read(HERE/("case_"+str(n)+".json"))
        g=read(HERE/"private"/str(n)/"details.json")
        ref=CAM/"comparison/accepted/second"/(eid+".json")
        if n==39:ref,=(CAM/"comparison/attempts/second"/eid).glob("*/started.json")
        log=RT/"runs"/read(ref)["run_id"]/"agent"
        cap=case["steps"]
        decisions=[r for r in rows(log/"decision_trace.jsonl") if r["step"]<cap and r.get("world_state")]
        metric_fails={int(m[1]) for m in re.finditer(r"step (\d+)[^\n]*metric grid rebuild failed under locked scale",(log/"events.log").read_text(errors="replace")) if int(m[1])<cap}
        # Message sometimes places "step N" after "failed"; align with the historical parser.
        for line in (log/"events.log").read_text(errors="replace").splitlines():
            if "metric grid rebuild failed under locked scale" in line:
                m=re.search(r"step (\d+)",line)
                if m and int(m[1])<cap:metric_fails.add(int(m[1]))
        revisit=[r for r in rows(log/"revisit_decisions.jsonl") if r["step"]<cap]
        stale={r["step"] for r in revisit if r.get("reason")=="stale_map_step"}
        latest=decisions[-1]
        known=latest["world_state"]["completion"]
        frontier=known.get("frontier_state",{})
        area=known.get("exploration",{})
        reports=known.get("report_history",{})
        data=dict(ordinal=n,task=case["task"],status=case["phase"],steps=cap,
            last_map_step=latest["step"],last_map_policy_choice=(latest.get("output") or {}).get("action"),
            last_selectable_frontiers=frontier.get("selectable"),last_reachable_frontiers=frontier.get("reachable"),
            last_measured_area_m2=area.get("observed_area_m2"),last_free_area_m2=area.get("free_area_m2"),
            last_map_est_uninspected_free_m2=area.get("uninspected_free_area_m2"),
            last_map_stats_available=area.get("available"),last_frontier_scan_age=frontier.get("scan_age_steps"),
            latest_map_native_reported_count=reports.get("reported_count"),latest_map_native_claims=reports.get("claims_count"),
            failed_native_grid_steps=len(metric_fails),local_stale_steps=len(stale),same_step_stale_and_grid_failure=len(stale&metric_fails),
            last_sixty_grid_failures=sum(s>=cap-60 for s in metric_fails),last_sixty_stale=sum(s>=cap-60 for s in stale))
        missed=[]
        for oid,obj in g["objects"].items():
            if obj["credit"]:continue
            closest=obj["step_closest"]
            missed.append(dict(closest_m=obj["closest"],step_closest=closest,
                max_mask_pixels=obj["max_pixels"],moderate=obj["moderate"],
                target_pixels_at_closest=(g["frames"][closest]["pixels"][oid] if closest is not None else None),
                grid_rebuild_failed_at_closest=(closest in metric_fails if closest is not None else None),
                closest_after_map_stale_in_prior_2_steps=(any(s in stale for s in range(max(0,closest-2),closest+1)) if closest is not None else None)))
        data["unreported_instances"]=sorted(missed,key=lambda m:float("inf") if m["closest_m"] is None else m["closest_m"])
        summary.append(dict(geometry=case,map=data))
    out=HERE/"diagnosis.json"
    if out.exists():assert read(out)=={"cases":summary}
    else:out.write_text(json.dumps(dict(cases=summary),ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":main()
