"""Read original and fixed-budget receipts. Export counts rather than private frame evidence."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"claim_fixed_budget_audit_20261201"))
from common import case,evidence


def check(profile,ordinal):
    _,_,episode=evidence(profile,case(ordinal))
    trace=episode["paper"]["agent_trace"]
    counts=Counter()
    by_frame=defaultdict(list)
    for decision in trace["decisions"]:
        for row in (decision.get("world_state") or {}).get("queued_pick_results",[]):
            counts["visible_pick_callbacks"]+=1
            counts["visible_pick_errors"]+=int(bool(row.get("error")))
        for tool in decision.get("tools",[]):
            req=tool.get("request") or {}
            res=(tool.get("response") or {}).get("result")
            if not isinstance(res,dict):
                continue
            if req.get("name")=="capture_frame":
                counts["forced_rgb_captures"]+=1
                counts["capture_without_receipt"]+=int(res.get("frame_id") is None)
            if req.get("name")=="pick_segment" and res.get("queued"):
                counts["queued_picks"]+=1
                key=(decision["step"],res["frame_id"])
                masks=tuple(sorted(set(req.get("mask_ids",[]))))
                previous=by_frame[key]
                counts["repeat_same_tick_and_frame"]+=int(bool(previous))
                counts["distinct_masks_same_tick_and_frame"]+=int(bool(previous) and masks not in previous)
                previous.append(masks)
    observations=trace.get("observations",[])
    return dict(counts,registered_observations=len(observations),
                registered_observations_missing_rgb_link_or_roi=sum(any(o.get(k) is None for k in ("frame_id","bbox","pixel")) for o in observations))


if __name__=="__main__":
    cases={"clock":1,"painting":14,"mirror":21,"door":32,"lamp":39}
    print(json.dumps({profile:{name:check(profile,n) for name,n in cases.items()}
                      for profile in ("native","fixed_jepa")},indent=2))
