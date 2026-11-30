"""Read-only native candidate accounting, before any alternative path is executed."""
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"most_live_behavior"))
from audit import PANEL,CAMPAIGN,read,lines
row=next(r for r in read(PANEL)["rows"] if r["ordinal"]==21)
receipt=read(CAMPAIGN/"accepted/second"/(row["episode_id"]+".json"))
p=Path(receipt["result"])
agent=p.parent/"agent"
d=lines(agent/"decision_trace.jsonl")
out={}
for t in (125,150,261):
    rec=next(r for r in d if r["step"]==t)
    state=rec["world_state"];f=state["completion"]["frontier_state"]
    merged=f["reachable"]+f["filtered_too_near"]+f["filtered_unreachable"]
    assert f["reachable"]==f["selectable"]+f["filtered_cooldown"]
    assert f["selectable"]==len(state["frontiers"])
    out[t]={"raw":f["raw_clusters"],"merged":merged,"too_near":f["filtered_too_near"],
            "unreachable":f["filtered_unreachable"],"reachable":f["reachable"],"cooldown":f["filtered_cooldown"],
            "selectable":f["selectable"],"uninspected_area_m2":state["completion"]["exploration"]["uninspected_free_area_m2"],
            "recently_attempted_among_selectable":sum(x["recently_attempted"] for x in state["frontiers"]),
            "decision":(rec.get("output") or {}).get("action"),"origin":rec["decision_origin"]}
(HERE/"original_counts.json").write_text(json.dumps(out,indent=2)+"\n")
