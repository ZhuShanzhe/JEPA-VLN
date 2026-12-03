"""Score the exact native source mask for each report, separately from official position credit."""
import argparse
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"native_cue_queue_20261203"))
import cue_attribution as audit


def main(token):
    assert re.fullmatch(r"[a-f0-9]{32}",token)
    d=HERE/"trials"/token
    receipt=audit.read(d/"runtime_private.json")
    eligible=(d/"accepted.json").exists()
    if eligible:
        accepted=audit.read(d/"accepted.json")
        assert receipt["run_id"]==accepted["run_id"] and accepted["result_sha"]==audit.sha((d/"branch.json").read_bytes())
    else:
        assert audit.read(d/"quarantine.json")["included_in_scores"] is False
    sources=audit.read(d/"report_binding_private.json")
    chosen={s["frame"] for r in sources for s in r["sources"] if s["frame"] is not None}
    original=audit.indices
    def filtered(folder,r):
        mapper,ev,proof,calls,reviews,picks,tools=original(folder,r)
        return mapper,ev,proof,calls,[v for v in reviews if v["fid"] in chosen],picks,tools
    with patch.object(audit,"indices",filtered):
        audit.recover(d,receipt)
    mapper,ev,proof,calls,reviews,picks,tools=filtered(d,receipt)
    rebuilt=audit.read(d/"cue_actual_masks_private.json")
    meta=audit.read(d/"attribution_meta_private.json")
    rows=[]
    with np.load(d/"attribution_views_private.npz") as all_views,np.load(d/"cue_actual_masks_private.npz") as masks:
        thumbs,labels,actions=all_views["thumbnail"],all_views["semantic"],all_views["actions"]
        for report in sources:
            row=dict(action=report["action"],official_new_ordinals=report["credited"],visual_sources=[])
            for s in report["sources"]:
                fid=s["frame"]; box=s["bbox"]; verified=rebuilt.get(str(fid),{})
                item=dict(source_bound=False);row["visual_sources"].append(item)
                if fid!=s["candidate_frame"] or box!=s["candidate_bbox"]:
                    item["reason"]="candidate_evidence_mismatch";continue
                if not verified.get("exact_overlay"):
                    item["reason"]="unverified_numbered_selection";continue
                scope=[v for v in reviews if v["fid"]==fid and v["action"]<=report["action"]]
                # The original native pick ID must be among transmitted choices for this frame.
                eligible_ids=set()
                for r in picks:
                    if r["fid"]!=fid or r["action"]>report["action"]:continue
                    for pr in r["proposals"]:
                        if pr.get("candidate_id")==s["cid"] and pr.get("mask_id")==r["mid"]:
                            eligible_ids.add(r["mid"])
                candidates=[int(n) for n,b in verified["masks"].items() if b==box and int(n) in eligible_ids]
                if len(candidates)!=1 or not scope:
                    item["reason"]="native_mask_ownership_unresolved";continue
                mid=candidates[0]
                source_review=next((v for v in scope if v.get("source") is not None),scope[0])
                path=mapper/"keyframes"/f"frame_{fid:06d}.png"
                selected=np.asarray(Image.open(path).convert("RGB"))
                i,err,alignment=audit.pair_frame(thumbs,labels,actions,selected,source_review.get("source"),source_review["action"])
                if i is None:
                    item["reason"]=alignment;continue
                score=audit.score_mask(masks[f"{fid}_{mid}"],labels[i],meta["target_ids"],meta["semantic_categories"])
                item.update(source_bound=True,source_action=int(actions[i]),native_mask_id=mid,
                            matched_ordinals=[j for j,v in enumerate(score["iou"],1) if v>=.5],
                            target_iou=score["iou"],dominant_category=score["dominant"],purity=score["purity"])
            rows.append(row)
    out=dict(included_in_scores=eligible,rows=rows,metric="Diagnostic IoU >= 0.5 on source masks only; official scores use report position.")
    audit.write(HERE/("full_report_sources.json" if eligible else "quarantined_report_sources.json"),out)
    print(json.dumps(out))


if __name__=="__main__":
    main(sys.argv[1])
