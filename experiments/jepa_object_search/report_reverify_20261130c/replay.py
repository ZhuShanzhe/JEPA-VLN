"""Score previously accepted reports at their exact historic opportunity; issue no new VLM request."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/"claim_visual_20261130c"),str(ROOT/"claim_identity_20261130c")]
from localized import LocalizedVisualVerifier
from claim_identity import ClaimIdentityGate,build_candidate
from claim_visual import goal_category

RT=ROOT/"mapping_runtime"
PANEL=RT/"pilots/jepa_round1_five_20261120/panel.json"
NATIVE=RT/"batch/campaigns/native_20261115/accepted/native"
ADAPTED=RT/"pilots/most_live_revisit_20261129/comparison/accepted/second"


def read(p):return json.loads(p.read_bytes())


class Frames:
    def __init__(self,folder):self.folder=folder
    def get_frame_image(self,fid):
        path=self.folder/("rgb_%06d.jpg"%fid)
        if not path.exists():return {"found":False},None
        rgb=cv2.imread(str(path))
        if rgb is None:return {"found":False},None
        ok,raw=cv2.imencode(".jpg",rgb,[cv2.IMWRITE_JPEG_QUALITY,85])
        return {"found":ok},raw.tobytes()


def evaluate(receipt,visual):
    ref=read(receipt)
    p=Path(ref["result"]);payload=p.read_bytes()
    assert hashlib.sha256(payload).hexdigest()==ref["result_sha256"]
    ep,=json.loads(payload)["episodes"];eid=ep["episode_id"]
    assert eid==ref["episode_id"]
    tr=ep["paper"]["agent_trace"]
    ds={d["step"]:d for d in tr["decisions"]}
    os={o["observation_id"]:o for o in tr["observations"]}
    cs={c["step"]:c for c in tr["final_memory"]["report_claims"]}
    refs=list((p.parent/"agent/vlm_inputs").glob("*current_observation.jpg")) if cs else []
    rgb_files={}
    for f in sorted(refs):
        prefix,sep,tail=f.name.partition("_step-")
        if sep:rgb_files.setdefault(int(tail.split("_")[0]),f)
    frames=Frames(RT/"runs"/ref["evidence"]["server_run"]/"mapping/diagnostics"/(eid+"_frames"))
    fake=SimpleNamespace(instance_store=SimpleNamespace(observations={i:SimpleNamespace(**o) for i,o in os.items()}),client=frames)
    gates={k:ClaimIdentityGate() for k in ("shadow","sequential")}
    rows=[]
    for st in ep["paper"]["steps"]:
        t=st["step"];c=cs.get(t)
        if c:
            d=ds.get(t); iid=c["instance_id"]
            instances=(d or {}).get("agent_snapshot",{}).get("instances",[])
            original=next((r for r in instances if r["instance_id"]==iid),{})
            sources=[os[o] for o in c["observation_ids"] if o in os]
            assert all(o["step"]<=t for o in sources)
            ids={r["instance_id"]:[os[o] for o in r["observation_ids"] if o in os and os[o]["step"]<=t] for r in instances}
            node=SimpleNamespace(iid=iid,observation_ids=c["observation_ids"])
            img=cv2.imread(str(rgb_files[t])) if t in rgb_files else None
            obs=SimpleNamespace(step_count=t,goal_text=ep["goal_text"],rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB) if img is not None else None)
            v=visual.assess(fake,obs,node,hfov=ep["sensor_hfov"])
            weak=v["decision"]=="reobserve" or v.get("required",False)
            row=dict(step=t,visual=v["decision"],reason=v["reason"],visual_pending=bool(weak),current_rgb=img is not None,
                     supported_category=bool(goal_category(ep["goal_text"])))
            for mode,g in gates.items():
                known={x["iid"]:ids[x["iid"]] for x in g.sent if x["iid"] in ids}
                cnd=build_candidate(iid,t,original.get("goal_index"),sources,d,known)
                identity=g.assess(cnd)
                row[mode]={"identity":identity["decision"],"reason":identity["reason"],
                           "held":bool(weak or identity["decision"]!="allow")}
                if mode=="shadow" or not row[mode]["held"]:g.record_sent(cnd)
            rows.append(row)
        for g in gates.values():g.note_action(st["action"])
    # Evaluator labels never enter the source classifier, identity gate, or episode simulation.
    assert [r["step"] for r in rows]==[v["step"] for v in ep["report_events"]]
    for r,e in zip(rows,ep["report_events"]):
        r.update(new=e["new_targets"],near=e["near_targets"],fp=bool(e["is_false_positive"]))
    return dict(eid=eid,quota=ep["required_target_count"],found=ep["found_count"],rows=rows,sha=ref["result_sha256"])


def summarize(cases):
    totals=Counter();methods={k:Counter() for k in ("visual_only","shadow","sequential")}
    for c in cases:
        totals["episodes"]+=1;totals["reported_opportunities"]+=len(c["rows"])
        for r in c["rows"]:
            totals["current_rgb"]+=r["current_rgb"];totals["supported_single_category"]+=r["supported_category"]
            totals["missing_or_unavailable"]+=r["visual"]=="unavailable";totals["credited_new_opportunities"]+=bool(r["new"]);totals["official_fp"]+=r["fp"]
        orig={t for r in c["rows"] for t in r["near"]}
        for mode,m in methods.items():
            kept=set()
            for r in c["rows"]:
                held=r["visual_pending"] if mode=="visual_only" else r[mode]["held"]
                if held:
                    m["held"]+=1;m["originally_new"]+=bool(r["new"]);m["originally_no_new"]+=not bool(r["new"]);m["originally_official_fp"]+=r["fp"]
                else:kept.update(r["near"])
            m["unique_lost_if_never_reconfirmed"]+=len(orig-kept)
            m["quota_completions_lost_if_never_reconfirmed"]+=len(kept)<c["quota"]<=len(orig)
    return dict(totals=totals,methods=methods)


def main():
    cv2.setNumThreads(1)
    dev={r["episode_id"]:r["ordinal"] for r in read(PANEL)["rows"]}
    visual=LocalizedVisualVerifier()
    groups={};allrows=[];seen=set();fixtures=[]
    try:
        for pf in [*sorted(NATIVE.glob("*.json")),*sorted(ADAPTED.glob("*.json")),
                   *sorted(p for p in (RT/"pilots").glob("*/comparison/accepted/second/*.json") if p.parent!=ADAPTED)]:
            group=("native_panel" if pf.stem in dev else "native_113_reused") if pf.parent==NATIVE else "adapted_panel" if pf.parent==ADAPTED else "other_archives_reused"
            ref=read(pf)
            if ref["result_sha256"] in seen:continue
            seen.add(ref["result_sha256"])
            c=evaluate(pf,visual);groups.setdefault(group,[]).append(c)
            if group in ("native_panel","adapted_panel"):
                fixtures.append(dict(group=group,task=dev[pf.stem],events=[dict(step=r["step"],new=len(r["new"]),
                       fp=r["fp"],visual=r["visual"],identity=r["shadow"]["reason"],
                       sequential_identity=r["sequential"]["reason"],held=r["sequential"]["held"]) for r in c["rows"]]))
    finally:visual.close()
    summary={k:summarize(v) for k,v in groups.items()}
    (HERE/"private_replay.json").write_text(json.dumps(groups))
    (HERE/"paired_summary.json").write_text(json.dumps(summary,indent=2))
    (HERE/"panel_events.json").write_text(json.dumps(fixtures,indent=2))
    print(json.dumps(summary))


if __name__=="__main__":main()
