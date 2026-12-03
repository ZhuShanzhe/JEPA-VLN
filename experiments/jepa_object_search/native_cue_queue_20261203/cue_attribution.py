"""Post-hoc episode audit of what was pictured, sent, selected, and registered."""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"private_sources/MOST-Nav"))


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(l) for l in p.read_bytes().splitlines() if l.strip()]


def write(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+"\n")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def indices(folder, receipt):
    run = ROOT/"mapping_runtime/runs"/receipt["run_id"]/"agent"
    mapper = ROOT/"mapping_runtime/runs"/read(folder/"mapper/mapper_process.json")["run"]/"mapping"
    events = lines(run/"native_route_private.jsonl") if (run/"native_route_private.jsonl").is_file() else []
    decisions = read(folder/"decision_evidence_private.json")
    calls = lines(run/"vlm_calls.jsonl")
    reviews, picks, tools = [], [], []
    for decision in decisions["decisions"]:
        action = decision["step"]+1
        for t in decision["tools"]:
            req, out = t["request"], t["response"].get("result") or {}
            name = req.get("name")
            if name == "propose_candidates" and out.get("masks"):
                reviews.append(dict(kind="native", action=action, fid=out["frame_id"], masks=out["masks"]))
            if name == "pick_segment":
                picks.extend(dict(kind="native", action=action, fid=req["frame_id"], mid=m,
                                  queued=bool(out.get("queued")), proposals=out.get("proposals",[])) for m in req["mask_ids"])
            if name == "commit_candidates":
                tools.extend((review["candidate_id"], review["verdict"]) for review in req["reviews"])
    for e in events:
        if e["event"] == "cue_review":
            reviews.append(dict(kind="cue",action=e["action_number"],fid=e["frame_id"],source=e["source_step"]+1,
                masks=e["masks"],hashes=[e["rgb_sha256"],e["overlay_sha256"]]))
        if e["event"] == "cue_pick":
            picks.extend(dict(kind="cue",action=e["action_number"],fid=e["frame_id"],mid=m,
                queued=e["queued"],proposals=e["proposals"]) for m in e["selected_ids"])
        if e["event"] == "cue_evidence":
            tools.append((e["cid"],e["verdict"]))
    return mapper, events, decisions, calls, reviews, picks, tools


def image_bytes(image):
    path = Path(image["saved_path"])
    b = path.read_bytes()
    assert hashlib.sha1(b).hexdigest() == image["sha1"] and len(b) == image["bytes"]
    return b


def linked_calls(calls, review):
    fid = review["fid"]
    native = review["kind"]=="native"
    matches = []
    for call in calls:
        ctx = call.get("context") or {}
        if ctx.get("step") != review["action"]-1:
            continue
        if native and call["kind"]!="decision":
            continue
        if not native and (call["kind"]!="native_cue_select" or int(ctx.get("source_frame",-1))!=fid):
            continue
        images = {i["label"]:i for i in call.get("images",[])}
        overlay = images.get(f"som_{fid}")
        if overlay is None:
            continue
        b = image_bytes(overlay)
        if not native:
            source = image_bytes(images["source_frame"])
            assert [sha(source),sha(b)] == review["hashes"]
        matches.append((call, b))
    return matches


def recover(folder, receipt):
    from mapping.sam_backend import SAMRefiner, render_som_overlay
    mapper, _, _, calls, reviews, _, _ = indices(folder, receipt)
    rows, all_masks = {}, {}
    if reviews:
        model = SAMRefiner(ckpt=str(ROOT/"mapping_runtime/weights/sam_vit_h_4b8939.pth"))
        assert model.load(), model.disabled_reason
    for fid in sorted({r["fid"] for r in reviews}):
        src = mapper/"keyframes"/f"frame_{fid:06d}.png"
        refs = [r for r in reviews if r["fid"]==fid]
        if not src.is_file():
            rows[fid] = {"recoverable":False, "reason":"missing_keyframe"}; continue
        image = Image.open(src).convert("RGB")
        assert image.width == image.height
        grid = np.asarray(image.resize((518,518),Image.Resampling.BICUBIC))
        segments = model.segment_all(grid)
        rendered = render_som_overlay(grid, segments)
        expected = {m["mask_id"]:m["area_frac"] for r in refs for m in r["masks"]}
        originals = [b for ref in refs for _,b in linked_calls(calls,ref)]
        identical = bool(originals) and all(sha(b)==sha(rendered) for b in originals)
        row = dict(recoverable=True,exact_overlay=identical,n_verified_sent=len(originals),masks={})
        for seg in segments:
            mid = seg["mask_id"]; mask = np.asarray(seg["mask"],bool)
            if mid not in expected or abs(float(mask.mean())-expected[mid])>.0001:continue
            all_masks[f"{fid}_{mid}"]=mask
            row["masks"][mid] = [int(i) for i in seg["bbox"]]
        rows[fid]=row
    np.savez_compressed(folder/"cue_actual_masks_private.npz",**all_masks)
    write(folder/"cue_actual_masks_private.json",rows)
    print("SAM",len(rows), len(all_masks), flush=True)


def pair_frame(thumbs, sem, actions, orig, source_hint, max_action):
    im=cv2.resize(orig,(48,48),interpolation=cv2.INTER_AREA)
    maes=np.abs(thumbs.astype(np.int16)-im.astype(np.int16)).mean((1,2,3))
    valid=np.flatnonzero(actions<=max_action)
    if not valid.size:return None,None,"no_causal_prefix"
    if source_hint is not None:
        hits=np.flatnonzero(actions==source_hint)
        if len(hits)!=1 or maes[hits[0]]>3:return None,None,"source_mismatch"
        i=int(hits[0]);return i,round(float(maes[i]),4),"logged_source_rgb"
    best=float(np.min(maes[valid]))
    if best>3:return None,None,"unmatched_keyframe"
    # Repeated identical camera poses can produce tied action indices. Accept
    # a representative only when the tied ground-truth images are identical.
    tied=valid[np.isclose(maes[valid],best,atol=1e-6,rtol=0)]
    if any(not np.array_equal(sem[tied[0]],sem[i]) for i in tied[1:]):return None,None,"ambiguous_semantics"
    return int(tied[-1]),round(best,4),("equivalent_view" if len(tied)>1 else "matched_keyframe")


def score_mask(mask,semantic,ids,categories):
    s=int(mask.sum())
    labels, counts=np.unique(semantic[mask],return_counts=True)
    rank=int(counts.argmax());label=int(labels[rank])
    scores=[]
    for tid in ids:
        gt=semantic==tid
        inter=np.count_nonzero(mask & gt)
        scores.append(round(float(inter/max(1,s+int(gt.sum())-inter)),4))
    return dict(iou=scores,dominant=str(categories.get(str(label),"unknown")),purity=round(float(counts[rank]/s),4))


def summarize(folder,receipt):
    mapper,events,evidence,calls,reviews,picks,commit = indices(folder,receipt)
    with np.load(folder/"attribution_views_private.npz") as cache:
        actions=cache["actions"];thumb=cache["thumbnail"];sem=cache["semantic"]
        assert np.array_equal(actions,cache["semantic_actions"])
    meta=read(folder/"attribution_meta_private.json"); ids=meta["target_ids"]
    masks=read(folder/"cue_actual_masks_private.json")
    segs=np.load(folder/"cue_actual_masks_private.npz")
    observations=evidence["observations"]
    props=evidence["proposals"]
    detail=[]; decisions_for_masks=[]
    for review in reviews:
        fid=review["fid"];select=linked_calls(calls,review);recon=masks.get(str(fid),{})
        future=[r["action"] for r in reviews if r["fid"]==fid and r["kind"]==review["kind"] and r["action"]>review["action"]]
        requested=[p for p in picks if p["fid"]==fid and p["kind"]==review["kind"]
                   and review["action"]<=p["action"]<min(future,default=10**9)]
        chosen=sorted(set(p["mid"] for p in requested))
        rec=dict(action=review["action"],kind=review["kind"],number_offered=len(review["masks"]),
                 sent_numbered_image=bool(select),verified_exact_overlay=recon.get("exact_overlay",False),
                 selected_ids=chosen,successful_reply=any(c["ok"] for c,_ in select))
        if review["kind"]=="cue":
            raw=[]
            for c,_ in select:
                answer=c.get("parsed_output")
                if isinstance(answer,dict) and isinstance(answer.get("selected"),list):
                    raw=[r.get("mask_id") for r in answer["selected"] if isinstance(r,dict)]
            recorded=[e for e in events if e["event"]=="cue_selection" and e["frame_id"]==fid and e["step"]==review["action"]-1]
            rec["gpt_selection"]=raw if select else None
            rec["validated_selection"]=recorded[-1]["selected_ids"] if recorded else None
        src=mapper/"keyframes"/f"frame_{fid:06d}.png"
        if not src.is_file():
            rec["alignment"]="missing_frame";detail.append(rec);continue
        i,dist,why=pair_frame(thumb,sem,actions,np.asarray(Image.open(src).convert("RGB")),review.get("source"),review["action"])
        rec["alignment"]=why
        if i is None:detail.append(rec);continue
        semantic=sem[i];rec.update(source_action=int(actions[i]),rgb_mae=dist,
            fifth_visible_fraction=round(float((semantic==ids[4]).mean()),5),
            any_outstanding_visible_fraction=round(float(np.isin(semantic,ids[2:]).mean()),5))
        scored={}
        for raw in review["masks"]:
            mid=raw["mask_id"];key=f"{fid}_{mid}"
            if key in segs:scored[mid]=score_mask(segs[key],semantic,ids,meta["semantic_categories"])
        rec["scored"]=len(scored)
        rec["best_fifth_iou"]=max((s["iou"][4] for s in scored.values()),default=None)
        rec["best_outstanding_iou"]=max((max(s["iou"][2:]) for s in scored.values()),default=None)
        sel=[]
        for mid in chosen:
            linked=[p for p in requested if p["mid"]==mid]
            cids={sub["candidate_id"] for p in linked for sub in p["proposals"] if sub.get("mask_id")==mid}
            bbox=recon.get("masks",{}).get(str(mid))
            if bbox:
                cids.update(p["candidate_id"] for p in props if p["frame_id"]==fid and p.get("bbox")==bbox)
            oids={o["oid"] for o in observations if o["candidate_id"] in cids}
            nodes={n["iid"] for n in evidence["nodes"] if set(n["observation_ids"])&oids}
            statuses=[p.get("status") for p in props if p["candidate_id"] in cids]
            guide=[e for e in events if e.get("event")=="cue_evidence" and e.get("cid") in cids]
            for e in guide:
                panel_call=next((call for call in calls if call["kind"]=="native_cue_commit" and
                    (call.get("context") or {}).get("step")==e["step"] and
                    any(img["label"]=="proposal_"+str(e["cid"]) for img in call.get("images",[]))),None)
                colors={}
                if panel_call is not None and mid in scored:
                    imgs={img["label"]:img for img in panel_call["images"]}
                    def rgb(label):
                        b=image_bytes(imgs[label])
                        return cv2.cvtColor(cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
                    raw=rgb("source_frame");panel=rgb("proposal_"+str(e["cid"]));side=panel.shape[0]
                    assert raw.shape[0]==raw.shape[1] and panel.shape[1]>side
                    region=cv2.resize(segs[f"{fid}_{mid}"].astype(np.uint8),(side,side),interpolation=cv2.INTER_NEAREST)
                    region=cv2.erode(region,np.ones((3,3),dtype=np.uint8))>0
                    if region.any():
                        for name,im in (("original",cv2.resize(raw,(side,side),interpolation=cv2.INTER_AREA)),("panel",panel[:,:side])):
                            pixels=im[region].astype(np.int16)
                            colors[name+"_median_rgb"]=np.median(pixels,axis=0).astype(int).tolist()
                            colors[name+"_red_dominant_fraction"]=round(float(np.mean(
                                (pixels[:,0]>pixels[:,1]+25)&(pixels[:,0]>pixels[:,2]+25))),4)
                decisions_for_masks.append(dict(action=e["action_number"],source_action=int(actions[i]),cid=e["cid"],
                    mask_id=mid,score=scored.get(mid),verdict=e["verdict"],reason=e.get("reason"),status=statuses,
                    source_rgb_alignment=why,exact_overlay=recon.get("exact_overlay",False),colors=colors))
            sel.append(dict(mask_id=mid,score=scored.get(mid),queued=any(p["queued"] for p in linked),
                candidate=bool(cids),verdicts=[v for c,v in commit if c in cids],final_statuses=statuses,
                review_actions=[e["action_number"] for e in guide],
                new_observation=any(oid>6 for oid in oids),new_instance=any(iid>2 for iid in nodes),
                reported=any(c["instance_id"] in nodes and c["step"]>=228 for c in evidence["claims"])))
        rec["selected"]=sel
        detail.append(rec)
    cap=[]
    for e in events:
        if e["event"]!="cue_captured":continue
        a=e["source_step"]+1
        i=int(np.flatnonzero(actions==a)[0])
        cap.append(dict(source_action=a,fifth_fraction=round(float((sem[i]==ids[4]).mean()),5),
            has_review=any(r["kind"]=="cue" and r["fid"]==e["frame_id"] for r in reviews),
            held=sorted({h["reason"] for h in events if h.get("frame_id")==e["frame_id"] and h["event"] in ("cue_hold","cue_discard")})))
    panels=[]
    for e in events:
        if e["event"]!="cue_evidence":continue
        contributing=[]
        for call in calls:
            ctx=call.get("context") or {}
            if call["kind"]!="native_cue_commit" or ctx.get("step")!=e["step"] or ctx.get("source_frame")!=e["frame_id"]:continue
            imgs={i["label"]:i for i in call.get("images",[])}
            pair=[imgs.get("source_frame"),imgs.get("proposal_"+str(e["cid"]))]
            if not all(pair):continue
            matched=[sha(image_bytes(i)) for i in pair]==[e["rgb_sha256"],e["evidence_sha256"]]
            assert matched
            contributing.append(call)
        panels.append(dict(evidence_action=e["action_number"],source_action=e["source_step"]+1,
                           source_and_panel_hash_verified=bool(contributing),
                           verdict=e["verdict"],new_entries_returned=len(e["receipt"].get("instances",[])),
                           geometry_rejections=len(e["receipt"].get("geometry_rejections",[]))))
    previous=read(ROOT/"native_selection_route_20261203/summary.json")["native_selection"]
    stage={}
    for kind in ("native","cue"):
        group=[r for r in detail if r["kind"]==kind]
        selected=[s for r in group for s in r.get("selected",())]
        stage[kind]={"review_events":len(group),
            "numbered_image_sent":sum(r["sent_numbered_image"] for r in group),
            "numbered_overlay_exact":sum(r["verified_exact_overlay"] for r in group),
            "fifth_visible_at_least_1pct":sum(r.get("fifth_visible_fraction",0)>=.01 for r in group),
            "offered_fifth_iou_ge_0_5":sum((r.get("best_fifth_iou") or 0)>=.5 for r in group),
            "selected_fifth_iou_ge_0_5":sum(s["score"] is not None and s["score"]["iou"][4]>=.5 for s in selected),
            "selected_outstanding_iou_ge_0_5":sum(s["score"] is not None and max(s["score"]["iou"][2:])>=.5 for s in selected),
            "selected_previously_credited_iou_ge_0_5":sum(s["score"] is not None and max(s["score"]["iou"][:2])>=.5 for s in selected),
            "selected_mask_occurrences":len(selected),
            "selected_masks_in_native_candidate_ledger":sum(s["candidate"] for s in selected),
            "selected_masks_with_new_native_observation":sum(s["new_observation"] for s in selected)}
    out=dict(actions_one_based=True,scope="Post-hoc frames and native SAM masks. IoU describes segment overlap; official evaluator alone awards reports.",
             former=dict(visible_actions=previous["visible_actions"],sent_at_actions=previous["selection_request_actions"],
                selected_fifth_iou=previous["requested_mask_target_iou"],best_fifth_iou=previous["best_available_target_iou_per_frame"],
                selected_category=previous["selected_mask_categories"],new_correct=previous["new_correct"]),
             review_stage_counts=stage,reviews=detail,captured=cap,candidate_evidence=panels,phase_events=dict(Counter(e["event"] for e in events if e["event"].startswith("cue_"))),
             hold_discard_reasons=dict(Counter(e["reason"] for e in events if e["event"] in ("cue_discard","cue_hold"))))
    write(HERE/"cue_frame_attribution_public.json",out)
    write(folder/"cue_mask_verdict_alignment_private.json",decisions_for_masks)
    high=[];quota=[]
    for item in decisions_for_masks:
        if not item["score"]:continue
        ious=item["score"]["iou"]
        reason=item["reason"].lower()
        tagged=dict(source_action=item["source_action"],evidence_action=item["action"],mask_id=item["mask_id"],
            dominant_semantic=item["score"]["dominant"],closest_target_iou=max(ious),
            verdict=item["verdict"],reason_mentions_three="three" in reason,
            reason_mentions_red="red" in reason,reason_mentions_beige="beige" in reason)
        if max(ious)>=.5:
            high.append(dict(tagged,matched_ordinal=int(np.argmax(ious))+1,**item["colors"]))
        if tagged["reason_mentions_three"]:quota.append(tagged)
    write(HERE/"cue_reason_summary_public.json",dict(high_iou_proposals=high,quota_mentions=quota,
        overlay_rendering="Original MOST-Nav candidate evidence panel blends native RGB at 45% with RGB [255,32,32] at 55% inside the mask. Color medians compare the same eroded mask on transmitted unmarked RGB and the panel's global view.",
        interpretation="The reasons and the actual panel colors are measurable. A counterfactual color judgement by the model on an unmarked panel was not tested."))
    write(HERE/"cue_frame_summary_public.json",dict(
        review_stage_counts=stage,source_frames_captured=len(cap),
        reviewed_frames_with_replay_alignment=sum(r.get("source_action") is not None for r in detail),
        verified_review_evidence_pairs=sum(p["source_and_panel_hash_verified"] for p in panels),
        selected_mask_occurrences_linked_to_reported_new_node=sum(s["new_instance"] and s["reported"]
            for r in detail for s in r.get("selected",[]) if s["score"] is not None),
        former_selection_actions=previous["selection_request_actions"],
        former_selected_fifth_iou=previous["requested_mask_target_iou"],
        scoring="One accepted trajectory, observed mask IoU >= 0.5 for diagnostic correspondence. "
                "A marker or selected mask is not a credited report."))
    print("Scored",len(detail))


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["recover","score"]);mode=parser.parse_args().mode
    receipt,=(HERE/"trials/cue_queue").glob("*/accepted.json")
    r=read(receipt)
    assert sha((receipt.parent/"branch.json").read_bytes())==r["result_sha"]
    (recover if mode=="recover" else summarize)(receipt.parent,r)
