"""Evaluate fixed advisory on the development panel and a separate archive of earlier policy trajectories."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import hashlib
import cv2
from replay import NATIVE,ADAPTED,PANEL,PATH,ROOT,read,features,joined
from review_signal import reason,capture
from semantic import Semantic
from types import SimpleNamespace


def run():
    cv2.setNumThreads(1)
    model=Semantic()
    dev={r["episode_id"]:r["ordinal"] for r in read(PANEL)["rows"]}
    receipts=sorted(ADAPTED.glob("*.json"))+[NATIVE/(e+".json") for e in dev]
    # Separate archive: every prior pilot policy with accepted receipts; no selection on score.
    other=sorted(p for p in (ROOT/"pilots").glob("*/comparison/accepted/second/*.json") if p.parent!=ADAPTED)
    cases=[]
    seen=set()
    ignored=[]
    for r in receipts+other:
        meta=read(r)
        data=Path(meta["result"]).read_bytes()
        sha=hashlib.sha256(data).hexdigest()
        assert sha==meta["result_sha256"]
        if sha in seen:continue
        seen.add(sha)
        ep,=json.loads(data)["episodes"]
        eid=ep["episode_id"]
        assert eid==meta["episode_id"]
        tr=ep["paper"]["agent_trace"]
        claims=tr["final_memory"].get("report_claims",[])
        # Non-native reporters cannot replay this hook if actions and claim records diverge.
        if [c["step"] for c in claims]!=[q["step"] for q in ep["report_events"]]:
            ignored.append(dict(archive=r.parents[3].name,eid=eid,reason="different_report_interface"));continue
        records={o["observation_id"]:o for o in tr["observations"]}
        ds={d["step"]:d for d in tr["decisions"]}
        frames=ROOT/"runs"/meta["evidence"]["server_run"]/"mapping/diagnostics"/(eid+"_frames")
        fs=features(ep,frames,model.score)
        old=[]
        for c,f in zip(claims,fs):
            t=c["step"]; iid=c["instance_id"]
            rec=[records.get(x) for x in c["observation_ids"]]
            assert all(x is None or x["step"]<=t for x in rec)
            dec=ds.get(t)
            f["advisory"]=reason(rec,[SimpleNamespace(semantic=s) for s in f["semantic"]],dec,old,iid)
            f["has_exact_snapshot"]=dec is not None
            old.append((iid,capture(dec)))
        rows=joined(fs,ep)
        group="other_policy_archive" if r in other else "adapted_panel" if r.parent==ADAPTED else "native_panel"
        cases.append(dict(group=group,ordinal=dev.get(eid),batch=r.parents[3].name,rows=rows))
    output={}
    panel=[]
    other_flags=[]
    for group in ("native_panel","adapted_panel","other_policy_archive"):
        stats=Counter();by_reason=defaultdict(Counter);batches=set();scene_fixtures=set()
        for c in (c for c in cases if c["group"]==group):
            rows=c["rows"];stats["episodes"]+=1;batches.add(c["batch"]);scene_fixtures.add(c["ordinal"])
            flagged=[]
            for r in rows:
                stats["reports"]+=1;stats["was_new"]+=bool(r["new"]);stats["source_rgb"]+=r["available_sources"]>0;stats["snapshot"]+=r["has_exact_snapshot"]
                sig=r["advisory"]
                if sig:
                    s=by_reason[sig];s["flagged"]+=1;s["was_new"]+=bool(r["new"]);s["was_fp"]+=bool(r["false_positive"])
                    flagged.append(dict(step=r["step"],reason=sig,new=len(r["new"]),fp=r["false_positive"]))
            if group!="other_policy_archive":panel.append(dict(group=group,ordinal=c["ordinal"],reports=len(rows),flagged=flagged))
            elif flagged:other_flags.append(dict(batch=c["batch"],ordinal=c["ordinal"],flagged=flagged))
        output[group]=dict(totals=stats,reasons=by_reason,batches=len(batches),fixtures=sorted(scene_fixtures))
    output.update(cases=panel,other_archive_flags=other_flags,bridging_exclusions=ignored,
                  unique_archived_results=len(seen))
    (PATH/"advisory_summary.json").write_text(json.dumps(output,indent=2))
    print({k:output[k] for k in ("native_panel","adapted_panel","other_policy_archive")})


if __name__=="__main__":run()
