"""Preregister nine source frames and actual SAM regions before the surface-specific requests."""
import hashlib
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"appearance_tolerance_20261203"))
import registered_rechecks as v1
old=v1.old


def frozen_samples():
    rec,=(old.OLD/"trials/cue_queue").glob("*/accepted.json");trial=rec.parent
    assert old.sha((trial/"branch.json").read_bytes())==old.read(rec)["result_sha"]
    run=ROOT/"mapping_runtime/runs"/old.read(rec)["run_id"]/"agent"
    logs=old.lines(run/"vlm_calls.jsonl")
    proposals={p["candidate_id"]:p for p in old.read(trial/"decision_evidence_private.json")["proposals"]}
    cases=v1.samples()
    for kind,action,mid,cid,source_sha,panel_sha in [
        ("additional_task_door3",229,12,"c9","3b6123a28a94748c90775059ea282efe349f4e0a","422a14173ab2960a64899b817cec0a37b5905237"),
        ("additional_natural_wall",244,23,"c24","9386f9e3829b74eb4663255ca289c702e22827e4","41736c583e42b89f9cdd3a534a15a63364acb0a8")]:
        c,=[r for r in logs if r["kind"]=="native_cue_commit" and r["context"]["source_step"]==action-1 and
            any(i["label"]=="proposal_"+cid for i in r["images"])]
        imgs={i["label"]:Path(i["saved_path"]).read_bytes() for i in c["images"]}
        source=imgs["source_frame"];panel=imgs["proposal_"+cid]
        assert hashlib.sha1(source).hexdigest()==source_sha and hashlib.sha1(panel).hexdigest()==panel_sha
        cases.append((kind,mid,action,(source,c["context"]["goal_text"],proposals[cid],c["context"]["episode"],panel)))
    assert len(cases)==9
    meta=old.read(trial/"cue_actual_masks_private.json")
    result=[];proof=[]
    with np.load(trial/"cue_actual_masks_private.npz") as cache:
        for kind,mid,action,(rgb,goal,p,episode,panel) in cases:
            fid=int(p["frame_id"])
            mask=cache[f"{fid}_{mid}"].astype(bool)
            assert mask.shape==(518,518) and 0<mask.sum()<mask.size
            frame=meta[str(fid)]
            box=frame["masks"][str(mid)]
            assert frame["exact_overlay"] and frame["n_verified_sent"]>0 and tuple(p["bbox"])==tuple(box)
            y,x=np.nonzero(mask);extent=[x.min(),y.min(),x.max()+1,y.max()+1]
            assert np.abs(np.subtract(box,extent)).max()<=1
            result.append((kind,mid,action,rgb,goal,p,episode,panel,mask))
            proof.append(dict(case=kind,mask_id=mid,action=action,source_sha=old.sha(rgb),panel_sha=old.sha(panel),
                mask_sha=old.sha(np.ascontiguousarray(mask).tobytes()),active_pixels=int(mask.sum()),
                exact_native_numbered_overlay=bool(frame["exact_overlay"])))
    return result,proof


if __name__=="__main__":
    samples,proof=frozen_samples()
    dest=HERE/"surface_private";dest.mkdir(exist_ok=True,mode=0o700)
    old.write(dest/"pregistered_input_hashes.json",proof)
    print([(r["case"],r["mask_id"],r["active_pixels"]) for r in proof])
