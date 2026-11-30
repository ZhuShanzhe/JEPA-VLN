"""Blind source/claim assessment followed by independent outcome joining on frozen logs."""
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path
import cv2
from identity_evidence import ClaimLedger,category,make_source
from semantic import Semantic

PATH=Path(__file__).resolve().parent
ROOT=PATH.parent/"mapping_runtime"
NATIVE=ROOT/"batch/campaigns/native_20261115/accepted/native"
ADAPTED=ROOT/"pilots/most_live_revisit_20261129/comparison/accepted/second"
PANEL=ROOT/"pilots/jepa_round1_five_20261120/panel.json"


def read(p):return json.loads(p.read_bytes())


def features(ep,frames,classify):
    paper=ep["paper"]
    trace=paper["agent_trace"]
    steps={int(s["step"]):s for s in paper["steps"]}
    claims=trace["final_memory"]["report_claims"]
    lookup={o["observation_id"]:o for o in trace["observations"]}
    label=category(ep.get("goal_text"))
    ledger=ClaimLedger()
    output=[]
    for c in claims:
        t=int(c["step"])
        assert t in steps and steps[t]["action"]==6
        station=sum(1 for i in range(t) if i not in steps or steps[i]["action"]==1)
        ids=c["observation_ids"]
        sources=[]
        for i in ids:
            o=lookup.get(i)
            if o is None or o["step"]>t or o["bbox"] is None or o["frame_id"] is None:continue
            fid=int(o["frame_id"])
            f=frames/("rgb_%06d.jpg"%fid)
            if not f.is_file():continue
            img=cv2.imread(str(f))
            if img is None:continue
            # Native get_frame_image re-encodes stored keyframe JPEGs at quality 85.
            ok,encoded=cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,85])
            if not ok:continue
            img=cv2.imdecode(encoded,cv2.IMREAD_COLOR)
            s=make_source(fid,o["bbox"],cv2.cvtColor(img,cv2.COLOR_BGR2RGB),label,classify)
            if s is not None:sources.append(s)
        reason=ledger.assess(sources,station,complete=len(ids)==len(sources))
        ledger.add(c["claim_id"],station,sources,reason)
        output.append(dict(step=t,claim=c["claim_id"],station=station,reason=reason,
                  total_sources=len(ids),available_sources=len(sources),label=label,semantic=[s.semantic for s in sources]))
    return output


def joined(rows,ep):
    events=ep["report_events"]
    by_step={int(e["step"]):e for e in events}
    # TARGET_FOUND is the action used by both native and this plugin.
    assert [r["step"] for r in rows]==[int(e["step"]) for e in events]
    for r in rows:
        e=by_step[r["step"]]
        r.update(near=e["near_targets"],new=e["new_targets"],false_positive=e["is_false_positive"])
    assert set(map(int,ep["reached_targets"]))=={v for r in rows for v in r["near"]}
    return rows


def score(cases):
    totals=Counter()
    by_reason=defaultdict(Counter)
    fixed=Counter()
    for c in cases:
        totals["episodes"]+=1
        rows=c["rows"]
        totals["with_reports"]+=bool(rows)
        orig={v for r in rows for v in r["near"]}
        for mode in ("all_signals","duplicate_only","station_only"):
            retained=set()
            for r in rows:
                reason=r["reason"]
                flag=bool(reason) and (mode=="all_signals" or mode=="duplicate_only" and reason!="source_crop_class_conflict" or mode=="station_only" and reason=="unchanged_report_site")
                if not flag:retained.update(r["near"])
            fixed[mode+"_unique_lost"]+=len(orig-retained)
            fixed[mode+"_quota_lost"]+=int(len(orig)>=c["quota"]>len(retained))
        totals["original_unique"]+=len(orig)
        for r in rows:
            z=by_reason[r["reason"] or "clear_or_unknown"]
            z["reports"]+=1
            z["new_instance_opportunities"]+=bool(r["new"])
            z["no_new_opportunities"]+=not bool(r["new"])
            z["evaluator_fp_events"]+=bool(r["false_positive"])
            totals["reports"]+=1
            totals["reports_with_source_rgb"]+=r["available_sources"]>0
            totals["reports_with_complete_vision"]+=0<r["available_sources"]==r["total_sources"]
            totals["reports_with_semantics"]+=any(x is not None for x in r["semantic"])
    return dict(totals=totals,reasons=by_reason,censor_only_at_original_sites=fixed)


def main():
    cv2.setNumThreads(1)
    model=Semantic()
    dev={r["episode_id"]:r["ordinal"] for r in read(PANEL)["rows"]}
    all_cases=[]
    ignored=[]
    population=[]
    for is_adapt,directory in ((True,ADAPTED),(False,NATIVE)):
        for receipt in sorted(directory.glob("*.json")):
            ref=read(receipt)
            p=Path(ref["result"])
            population.append([receipt.name,ref["result_sha256"]])
            raw=p.read_bytes()
            assert hashlib.sha256(raw).hexdigest()==ref["result_sha256"]
            ep,=json.loads(raw)["episodes"]
            eid=ep["episode_id"]
            assert eid==ref["episode_id"]
            if ep["action_protocol"]!="goat" or ep["target_mode"] not in ("many","all"):
                ignored.append([eid,ep["target_mode"],ep["action_protocol"]]);continue
            frames=ROOT/"runs"/ref["evidence"]["server_run"]/"mapping/diagnostics"/(eid+"_frames")
            rows=joined(features(ep,frames,model.score),ep)
            all_cases.append(dict(arm="adapted_panel" if is_adapt else "native_panel" if eid in dev else "native_holdout",
                              eid=eid,quota=ep["required_target_count"],ordinal=dev.get(eid),rows=rows))
    groups=sorted({c["arm"] for c in all_cases})
    summary={g:score([c for c in all_cases if c["arm"]==g]) for g in groups}
    summary.update(scanned_receipts=len(population),excluded_other_protocol_or_mode=len(ignored),
         population_sha256=hashlib.sha256(json.dumps(population,sort_keys=True).encode()).hexdigest())
    (PATH/"private_joined.json").write_text(json.dumps(all_cases))
    (PATH/"summary.json").write_text(json.dumps(summary,indent=2))
    panel=[]
    for c in all_cases:
        if c["arm"]=="native_holdout":continue
        panel.append(dict(arm=c["arm"],ordinal=c["ordinal"],reports=len(c["rows"]),
              flags=[dict(reason=r["reason"],step=r["step"],new_instances=len(r["new"]),evaluator_fp=bool(r["false_positive"]))
                     for r in c["rows"] if r["reason"]]))
    (PATH/"panel_summary.json").write_text(json.dumps(panel,indent=2))
    print(json.dumps(summary))


if __name__=="__main__":main()
