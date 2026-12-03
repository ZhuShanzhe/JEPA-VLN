"""Audit source masks, accepted evidence, and reports after the real navigation run."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "native_cue_queue_20261203"))
import cue_attribution as audit


def score(trial, receipt, output=None, included_in_scores=True):
    mapper, events, evidence, calls, reviews, picks, _ = audit.indices(trial, receipt)
    rebuilt = audit.read(trial/"cue_actual_masks_private.json")
    replay = audit.read(trial/"attribution_meta_private.json")
    with np.load(trial/"attribution_views_private.npz") as data:
        actions, thumbs, semantic = data["actions"], data["thumbnail"], data["semantic"]
        assert np.array_equal(actions, data["semantic_actions"])
    advisory = {}
    for e in events:
        if e["event"] != "surface_verdict":
            continue
        hit, = [r for r in calls if r["kind"] == "native_cue_appearance" and r["context"]["step"] == e["step"]
                and r["context"]["source_frame"] == e["frame_id"] and r.get("ok")
                and {i["label"]:audit.sha(audit.image_bytes(i)) for i in r["images"]} == e["evidence_hashes"]]
        assert hit["parsed_output"].get("verdict") == e["raw"]
        item = dict(action=e["action_number"], verdict=e["effective"], raw=e["raw"], color=e["color_relation"],
                    membership=e["ownership"], id_binding=e["measurement"]["mask_valid"],
                    measured_pixels=e["measurement"].get("n_selected",0), light_bin=e["measurement"]["light_surface_bin"])
        if "consensus_override" in e:
            item.update(previous=e["previous_effective"],changed_by_color_rule=bool(e["consensus_override"]))
        advisory.setdefault(e["cid"],[]).append(item)
    commit = {}
    for dec in evidence["decisions"]:
        for tool in dec["tools"]:
            if tool["request"].get("name") == "commit_candidates":
                for req in tool["request"]["reviews"]:
                    commit.setdefault(req["candidate_id"],[]).append(dict(action=dec["step"]+1,verdict=req["verdict"]))
    rows = []
    with np.load(trial/"cue_actual_masks_private.npz") as cache:
        for rev in reviews:
            fid, a = rev["fid"], rev["action"]
            image_path = mapper/"keyframes"/f"frame_{fid:06d}.png"
            reconstruction = rebuilt.get(str(fid),{})
            sent = audit.linked_calls(calls,rev)
            if not image_path.is_file() or not reconstruction.get("exact_overlay") or not sent:
                rows.append(dict(review_action=a,kind=rev["kind"],scorable=False))
                continue
            i, err, alignment = audit.pair_frame(thumbs, semantic, actions, np.asarray(Image.open(image_path).convert("RGB")),
                                                 rev.get("source"), a)
            if i is None:
                rows.append(dict(review_action=a, kind=rev["kind"], scorable=False, alignment=alignment))
                continue
            scores = {int(mid):audit.score_mask(cache[f"{fid}_{mid}"],semantic[i],replay["target_ids"],
                replay["semantic_categories"]) for mid in reconstruction["masks"]}
            end = min((s["action"] for s in reviews if s["fid"]==fid and s["kind"]==rev["kind"] and s["action"]>a),
                      default=99999)
            selected = sorted({p["mid"] for p in picks if p["fid"]==fid and p["kind"]==rev["kind"] and a<=p["action"]<end})
            source_action = int(actions[i])
            row = dict(review_action=a,source_action=source_action,kind=rev["kind"],scorable=True,alignment=alignment,
                       rgb_mae=err,mask_count=len(scores),max_fifth_iou=max((s["iou"][4] for s in scores.values()),default=0),
                       selected=[])
            for mid in selected:
                box = reconstruction["masks"].get(str(mid))
                candidates = [p for p in evidence["proposals"] if p["frame_id"]==fid and p["bbox"]==box] if box else []
                links = []
                for p in candidates:
                    cid = p["candidate_id"]
                    obs = {o["oid"] for o in evidence["observations"] if o["candidate_id"]==cid and o["oid"]>6}
                    nodes = {n["iid"] for n in evidence["nodes"] if obs.intersection(n["observation_ids"])}
                    links.append(dict(status=p["status"],appearance=advisory.get(cid,[]),native_commit=commit.get(cid,[]),
                        new_observation=bool(obs),new_instance=any(n>2 for n in nodes),worker_calls=[
                            e["action_number"] for e in events if e["event"]=="held_worker_call" and e.get("cid")==cid],
                        route_choices=[e["action_number"] for e in events if e["event"]=="route_chosen" and e.get("cid")==cid],
                        report_actions=[c["step"]+1 for c in evidence["claims"] if c["step"]>=228 and c["instance_id"] in nodes]))
                row["selected"].append(dict(mask_id=mid,match=scores.get(mid),candidates=links))
            rows.append(row)
    all_picks=[(r["source_action"],s) for r in rows if r["scorable"] for s in r["selected"] if s["match"]]
    def funnel(chosen):
        links=[c for _, s in chosen for c in s["candidates"]]
        return dict(selected_mask_occurrences=len(chosen),distinct_source_actions=len(set(a for a,_ in chosen)),
            appearance=dict(Counter(v["verdict"] for c in links for v in c["appearance"])),
            native_commit=dict(Counter(v["verdict"] for c in links for v in c["native_commit"])),
            registered_observation=sum(c["new_observation"] for c in links),new_instance=sum(c["new_instance"] for c in links),
            candidates_with_worker_calls=sum(bool(c["worker_calls"]) for c in links),
            candidates_with_selected_route=sum(bool(c["route_choices"]) for c in links),
            candidates_linked_to_report=sum(bool(c["report_actions"]) for c in links))
    reported=[dict(source_action=a,mask_id=s["mask_id"],match=s["match"],action=step)
              for a,s in all_picks for c in s["candidates"] for step in c["report_actions"]]
    result=dict(included_in_scores=included_in_scores,source_masks=rows,all_selected=funnel(all_picks),
                outstanding=funnel([(a,s) for a,s in all_picks if max(s["match"]["iou"][2:])>=.5]),
                fifth=funnel([(a,s) for a,s in all_picks if s["match"]["iou"][4]>=.5]),
                actual_reported=reported,distinct_reports=len({c["claim_id"] for c in evidence["claims"] if c["step"]>=228}),
                appearance_events_with_original_bytes_verified=sum(len(v) for v in advisory.values()),
                scope=("Accepted single breakpoint run. " if included_in_scores else
                       "Isolated single breakpoint with an unknown gateway outcome; offline diagnostic only. ")+
                      "Native SAM selections verified by exact numbered overlay and source-aligned simulation labels. Counts of views can repeat a door. A source-bound report and a position-based evaluator credit measure different events.")
    audit.write(output or HERE/"surface_mask_attribution_public.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("source_masks","scope")}))


if __name__ == "__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("recover","score"))
    mode=parser.parse_args().mode
    receipt,=(HERE/"trials/surface").glob("*/accepted.json")
    info=audit.read(receipt)
    assert info["result_sha"]==audit.sha((receipt.parent/"branch.json").read_bytes())
    (audit.recover if mode=="recover" else score)(receipt.parent,info)
