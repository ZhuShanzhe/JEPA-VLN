"""Trace actual source masks through native standing review and targeted pending-proposal dispatch."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"appearance_surface_20261203"))
from surface_mask_audit import score,audit


def summarize(folder, ref, eligible):
    tmp=folder/"stage_source_mask_base_private.json"
    score(folder,ref,output=tmp,included_in_scores=eligible)
    result=audit.read(tmp)
    _,events,proof,calls,reviews,_,_=audit.indices(folder,ref)
    recons=audit.read(folder/"cue_actual_masks_private.json")
    requests=defaultdict(list);outcomes=defaultdict(list);enqueued=defaultdict(list)
    for e in events:
        event=e["event"]
        if event=="dispatch_enqueued":enqueued[e["cid"]].append(e["action_number"])
        if event=="dispatch_native_request":
            kind="native_pending_review" if e["phase"]=="semantic" else "native_pending_identity"
            c,=[v for v in calls if v["kind"]==kind and v["context"]["step"]==e["step"] and
                e["images"]=={i["label"]:audit.sha(audit.image_bytes(i)) for i in v.get("images",[])}]
            requests[e["cid"]].append(dict(phase=e["phase"],action=e["action_number"],transport_ok=bool(c["ok"])))
        if event=="dispatch_disposition":
            outcomes[e["cid"]].append(dict(phase=e["phase"],action=e["action_number"],reason=e["reason"],
                verdict=e.get("verdict"),native_status=e.get("native_status"),accepted=e.get("accepted_count",0),
                identity=e.get("decision"),geometry_rejections=len(e.get("geometry_rejections",[])),
                duplicate_reviews=len(e.get("duplicate_review",[])),created_instances=len(e.get("instances",[]))))
    all_sources=[];reports=[]
    for row,rev in zip(result["source_masks"],reviews):
        assert row["review_action"]==rev["action"] and row["kind"]==rev["kind"]
        if not row["scorable"]:continue
        fid=rev["fid"]
        for s in row["selected"]:
            box=recons[str(fid)]["masks"].get(str(s["mask_id"]))
            props=[p for p in proof["proposals"] if p["frame_id"]==fid and p["bbox"]==box] if box else []
            assert len(props)==len(s["candidates"])
            for c,p in zip(s["candidates"],props):
                cid=p["candidate_id"]
                c.update(dispatch_enqueued=enqueued[cid],dispatch_requests=requests[cid],dispatch_dispositions=outcomes[cid])
                old_commits=c["native_commit"]
                c["native_natural_commits"]=old_commits
                c["native_commit"]=old_commits+[
                    dict(action=e["action"],verdict=e["verdict"]) for e in outcomes[cid] if e["reason"]=="native_commit"]
                obs={o["oid"] for o in proof["observations"] if o["candidate_id"]==cid}
                if all("observation_ids" in cl for cl in proof["claims"]):
                    c["report_actions"]=[cl["step"]+1 for cl in proof["claims"]
                        if cl["step"]>=228 and obs.intersection(cl["observation_ids"])]
                for step in c["report_actions"]:
                    reports.append(dict(action=step,source_action=row["source_action"],mask_id=s["mask_id"],match=s["match"]))
            if s["match"]:all_sources.append(s)
    for name,selected in (("all_selected",all_sources),("outstanding",[s for s in all_sources if max(s["match"]["iou"][2:])>=.5]),
                          ("fifth",[s for s in all_sources if s["match"]["iou"][4]>=.5])):
        items=[c for s in selected for c in s["candidates"]]
        result[name]["native_commit"]=dict(Counter(e["verdict"] for c in items for e in c["native_commit"]))
        result[name]["dispatch_requests"]=dict(Counter(e["phase"] for c in items for e in c["dispatch_requests"]))
        result[name]["dispatch_dispositions"]=dict(Counter(e["reason"] for c in items for e in c["dispatch_dispositions"]))
        result[name]["candidates_linked_to_report"]=sum(bool(c["report_actions"]) for c in items)
    result["actual_reported"]=reports
    result["dispatch_original_requests_verified"]=sum(len(v) for v in requests.values())
    res=HERE/("pending_mask_attribution_public.json" if eligible else "quarantined_mask_diagnostic_public.json")
    audit.write(res,result)
    print(result["fifth"],reports)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("recover","score"));p.add_argument("--quarantine")
    conf=p.parse_args()
    if conf.quarantine:
        assert re.fullmatch(r"[0-9a-f]{32}",conf.quarantine)
        d=HERE/"trials/pending_dispatch"/conf.quarantine
        assert audit.read(d/"quarantine.json")["included_in_scores"] is False and not (d/"accepted.json").exists()
        rid,=set(re.findall(r"breakpoint_[a-zA-Z0-9]{32}",(d/"run.log").read_text()))
        receipt={"run_id":rid}
    else:
        path,=(HERE/"trials/pending_dispatch").glob("*/accepted.json")
        d=path.parent;receipt=audit.read(path)
        assert audit.sha((d/"branch.json").read_bytes())==receipt["result_sha"]
    if conf.mode=="recover":audit.recover(d,receipt)
    else:summarize(d,receipt,not conf.quarantine)
