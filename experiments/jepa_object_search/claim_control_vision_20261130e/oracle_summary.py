"""Aggregate the isolated, post-hoc source registration checks without exporting object IDs or trajectories."""
import json
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
out={}
for name in ("heldout","dev","controls"):
    rows=[r for p in sorted((HERE/"private_oracle"/name).glob("*.json")) for r in json.loads(p.read_text())]
    expect=json.loads((HERE/(name+".json")).read_text())
    n=expect["total" if name=="dev" else "deferred"]["reports"]
    assert len(rows)==n,(name,len(rows),n)
    cuts={}
    for key,subset in (("originally_credited",[r for r in rows if r["official_new"]]),("originally_no_new",[r for r in rows if not r["official_new"]])):
        cuts[key]=dict(rows=len(subset),source_status=dict(Counter(r["status"] for r in subset)),
            current_with_annotated_target=sum(r["current_px"]>0 for r in subset),
            source_with_credited_instance=sum((r["max_credited_px"] or 0)>0 for r in subset),
            source_100px_or_more=sum((r["max_task_px"] or 0)>=100 for r in subset))
    if name=="dev":cuts["steps"]=[{k:r[k] for k in ("step","status","official_new","max_task_px","current_px")} for r in rows]
    out[name]=cuts
(HERE/"oracle_summary.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
