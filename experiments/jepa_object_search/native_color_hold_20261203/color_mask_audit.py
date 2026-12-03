"""Join exact selection images with the official action replay and native memory."""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"native_cue_queue_20261203"))
import cue_attribution as old


def score(d,receipt):
    mapper,events,evidence,calls,reviews,picks,_=old.indices(d,receipt)
    old_masks=old.read(d/"cue_actual_masks_private.json")
    selections=np.load(d/"cue_actual_masks_private.npz")
    meta=old.read(d/"attribution_meta_private.json")
    with np.load(d/"attribution_views_private.npz") as data:
        actions=data["actions"];thumb=data["thumbnail"];labels=data["semantic"]
        assert np.array_equal(actions,data["semantic_actions"])
    native=[]
    for row in evidence["decisions"]:
        for tool in row["tools"]:
            if tool["request"].get("name")=="commit_candidates":
                out=tool["response"].get("result") or {}
                for v in tool["request"]["reviews"]:
                    native.append(dict(action=row["step"]+1,cid=v["candidate_id"],verdict=v["verdict"],
                        rejected=v["candidate_id"] in out.get("rejected",[]),
                        geometry_rejected=any(g.get("candidate_id")==v["candidate_id"] for g in out.get("geometry_rejections",[])),
                        duplicate_registered=any(g.get("candidate_id")==v["candidate_id"] for g in out.get("already_registered",[]))))
    panels=[]
    for e in events:
        if e.get("event")!="cue_evidence":continue
        call,=[c for c in calls if c["kind"]=="native_cue_appearance" and c["context"]["source_frame"]==e["frame_id"]
              and c["context"]["step"]==e["step"]]
        imgs={i["label"]:old.image_bytes(i) for i in call["images"]}
        assert call["ok"] and call["parsed_output"]["verdict"]==e["verdict"]
        assert "source_frame" in imgs and "unmarked_crop" in imgs
        panels.append(dict(cid=e["cid"],action=e["action_number"],verdict=e["verdict"],
            advisory=bool(e.get("advisory")),images_verified=True))
    rows=[];selected=[]
    for rev in reviews:
        fid=rev["fid"];src=mapper/"keyframes"/f"frame_{fid:06d}.png";recon=old_masks.get(str(fid),{})
        entry=dict(review_action=rev["action"],kind=rev["kind"],source_action=rev.get("source"),number_offered=len(rev["masks"]),
                   numbered_image_sent=bool(old.linked_calls(calls,rev)),exact_overlay=bool(recon.get("exact_overlay")))
        rows.append(entry)
        if not src.exists():continue
        i,err,alignment=old.pair_frame(thumb,labels,actions,np.asarray(Image.open(src).convert("RGB")),
                                  rev.get("source"),rev["action"])
        entry.update(alignment=alignment,rgb_mae=err)
        if i is None:continue
        sem=labels[i];ids=meta["target_ids"];entry["source_action"]=int(actions[i])
        scores={m["mask_id"]:old.score_mask(selections[f"{fid}_{m['mask_id']}"],sem,ids,meta["semantic_categories"])
                for m in rev["masks"] if f"{fid}_{m['mask_id']}" in selections}
        entry.update(fifth_visible_fraction=round(float((sem==ids[4]).mean()),5),
                     best_fifth_iou=max((v["iou"][4] for v in scores.values()),default=None))
        next_rev=min((other["action"] for other in reviews if other["fid"]==fid and other["kind"]==rev["kind"]
                      and other["action"]>rev["action"]),default=9999)
        relevant=[r for r in picks if r["kind"]==rev["kind"] and r["fid"]==fid and rev["action"]<=r["action"]<next_rev]
        entry["selected_ids"]=sorted({r["mid"] for r in relevant})
        for mid in entry["selected_ids"]:
            rlist=[p for p in relevant if p["mid"]==mid]
            box=recon.get("masks",{}).get(str(mid))
            cids={x["candidate_id"] for r in rlist for x in r["proposals"] if x.get("mask_id")==mid}
            if box:cids.update(p["candidate_id"] for p in evidence["proposals"] if p["frame_id"]==fid and p.get("bbox")==box)
            oids={o["oid"] for o in evidence["observations"] if o["candidate_id"] in cids and o["oid"]>6}
            nids={n["iid"] for n in evidence["nodes"] if oids.intersection(n["observation_ids"])}
            rec=dict(kind=rev["kind"],source_action=int(actions[i]),mask_id=mid,score=scores.get(mid),
                  candidate_returned=bool(cids),native_statuses=sorted({p["status"] for p in evidence["proposals"]
                      if p["candidate_id"] in cids}),appearance=[{k:v for k,v in s.items() if k!="cid"} for s in panels if s["cid"] in cids],
                  native_decisions=[{k:v for k,v in s.items() if k!="cid"} for s in native if s["cid"] in cids],
                  new_observation=bool(oids),associated_new_node=any(n>2 for n in nids),
                  geometry_attempts=[e["action_number"] for e in events if e["event"]=="held_geometry_requested" and e.get("cid") in cids],
                  worker_calls=[e["action_number"] for e in events if e["event"]=="held_worker_call" and e.get("cid") in cids],
                  route_fallback_reasons=dict(Counter(e.get("reason","unknown") for e in events
                      if e["event"]=="route_fallback" and e.get("cid") in cids)),
                  matched_route_choices=[e["action_number"] for e in events if e["event"]=="route_chosen" and e["cid"] in cids],
                  matched_report=[c["step"]+1 for c in evidence["claims"] if c["instance_id"] in nids and c["step"]>=228])
            selected.append(rec)
    good=[x for x in selected if x["score"] and max(x["score"]["iou"][2:])>=.5]
    fifth=[x for x in good if x["score"]["iou"][4]>=.5]
    def funnel(items):
        return dict(selected=len(items),candidate=sum(x["candidate_returned"] for x in items),
            held_appearance=dict(Counter(r["verdict"] for x in items for r in x["appearance"])),
            native_decisions=dict(Counter(r["verdict"] for x in items for r in x["native_decisions"])),
            registered_observations=sum(x["new_observation"] for x in items),new_node=sum(x["associated_new_node"] for x in items),
            with_geometry_attempt=sum(bool(x["geometry_attempts"]) for x in items),with_worker_call=sum(bool(x["worker_calls"]) for x in items),
            with_exact_candidate_route=sum(bool(x["matched_route_choices"]) for x in items),
            with_linked_report=sum(bool(x["matched_report"]) for x in items))
    result=dict(review_events=rows,selected_masks=selected,all_outstanding=funnel(good),fifth=funnel(fifth),
        advisory_raw_inputs_verified=len(panels),exact_overlay_images=sum(r["exact_overlay"] for r in rows),
        scope="One accepted 28-action window. Counts describe selected-mask occurrences, not distinct scene instances. Semantic labels used after navigation. IoU >=0.5 diagnostic only.")
    old.write(HERE/"color_mask_attribution_public.json",result)
    print(json.dumps({k:result[k] for k in ("all_outstanding","fifth","advisory_raw_inputs_verified","exact_overlay_images")}))


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("recover","score"));mode=p.parse_args().mode
    ar,=(HERE/"trials/color_hold").glob("*/accepted.json");r=old.read(ar)
    assert old.sha((ar.parent/"branch.json").read_bytes())==r["result_sha"]
    (old.recover if mode=="recover" else score)(ar.parent,r)
