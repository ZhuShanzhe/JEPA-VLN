"""Evaluate frozen cross-view heads without tuning on the replayed door scene."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/p) for p in ("jepa_reid_v20/model","jepa_reid_v21/model","identity_stage3_model/train")]
from reid_model import Encoder,ViewHead,mask_context,preprocess
from encode_proposals import evidence_image
from pose_head import compare
from pose_inference import load_head
from identity import IdentityVerifier


def pose_change(a,b):
    return math.degrees(math.acos(float(np.clip(a[:3,2]@b[:3,2],-1,1))))


def scores_stats(scores,y,threshold):
    found=np.isfinite(scores)
    counts=dict(scored=int(found.sum()),positive=int((y&found).sum()),negative=int((~y&found).sum()))
    clean=scores[found]
    if len(set(y[found]))==2:
        counts["auc"]=round(float(roc_auc_score(y[found],clean)),4)
    if threshold is not None:
        accepted=found&(scores>=threshold)
        counts.update(threshold=round(float(threshold),6),same_accepted=int((accepted&y).sum()),
                      different_accepted=int((accepted&~y).sum()))
    return counts


@torch.inference_mode()
def main(path,device):
    torch.set_num_threads(4)
    metadata=json.loads((path/"panel.json").read_text())
    model=Encoder(ROOT).to(device).eval()
    kept=[]
    images={}
    unique=set()
    crops=[]
    for row in metadata:
        image=row["image"]
        if image not in images:
            pixels=np.array(Image.open(path/image).convert("RGB"))
            images[image]=(pixels,hashlib.sha256(pixels.tobytes()).hexdigest())
        pixels,digest=images[image]
        key=(digest,row["source"],tuple(row["box"]))
        if key in unique:
            continue
        unique.add(key)
        kept.append(row)
        crops.append(evidence_image(pixels,np.asarray(row["box"]),mask_context,preprocess))
    all_features=[]
    for start in range(0,len(crops),12):
        a,b=zip(*crops[start:start+12])
        all_features.append(model(torch.stack(a).to(device),torch.stack(b).to(device)))
    features=torch.cat(all_features)
    poses=np.array([r["c2w"] for r in kept])
    points=np.array([r["point"] for r in kept])
    ids=np.array([r["physical_id"] for r in kept])

    raw=torch.load(ROOT/"jepa_reid_v20/model/jepa.pt",map_location="cpu",weights_only=True)
    yaw_model=ViewHead().to(device).eval()
    yaw_model.load_state_dict(raw["state_dict"])
    models={"pose_jepa_v21":load_head(ROOT/"jepa_reid_v21/model/pose_jepa.pt",device),
            "pose_direct_v21":load_head(ROOT/"jepa_reid_v21/model/pose_direct.pt",device)}
    for name in ("jepa","direct"):
        verifier=IdentityVerifier(ROOT,mode=name,device=device)
        models[f"identity_stage3_{name}"]=(verifier.head,"pose_jepa",float(verifier.high))

    def tensor(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
    categories={}
    for mode in ("logged_mask_box","oracle_box"):
        indices=[i for i,r in enumerate(kept) if r["source"]==mode]
        pairs=[(i,j) for k,i in enumerate(indices) for j in indices[k+1:]
               if np.linalg.norm(poses[i,:3,3]-poses[j,:3,3])>=.12 or pose_change(poses[i],poses[j])>=15]
        if not pairs:
            categories[mode]=dict(observations=len(indices),physical_instances=len(set(ids[indices].tolist())),pairs=0)
            continue
        a,b=np.asarray(pairs).T
        same=ids[a]==ids[b]
        key_pair=np.array([{kept[i]["step"],kept[j]["step"]}=={164,174} for i,j in pairs])
        dirs=poses[:,:3,2]
        angle=np.arctan2(dirs[:,2],dirs[:,0])
        yaw=np.degrees(np.arctan2(np.sin(angle[b]-angle[a]),np.cos(angle[b]-angle[a])))
        visual=(features[a]*features[b]).sum(1).cpu().numpy()
        with torch.inference_mode():
            pred=yaw_model(features[a],features[b],tensor(yaw))[0].sigmoid().cpu().numpy()
        def summarize(scores,threshold):
            stats=scores_stats(scores,same,threshold)
            if mode=="logged_mask_box" and key_pair.any():
                stats["key_pair"]=scores_stats(scores[key_pair],same[key_pair],threshold)
                stats["key_scores"]=sorted(round(float(v),6) for v in scores[key_pair&same])
            return stats
        clean={"dino_cosine":summarize(visual,None),"heading_jepa_v20":summarize(pred,raw["threshold"])}
        rng=np.random.default_rng(7205)
        noise=rng.normal(0,.30,points.shape)*[1,0,1]
        # Use the same pose and support point displacement for a camera observation.
        noise_by_view={}
        for i,row in enumerate(kept):
            noise[i]=noise_by_view.setdefault(row["image"],noise[i].copy())
        variants={}
        for variant,deltas in (("simulator_rgbd_pose",np.zeros_like(noise)),("pose_shift_30cm",noise)):
            ca=poses[:,:3,3]+deltas
            point=points+deltas
            sample=dict(clean)
            sample["map_distance_30cm"]=summarize(-np.linalg.norm(point[a]-point[b],axis=1),-.30)
            for name,(head,_,threshold) in models.items():
                score=compare(head,features[a],features[b],tensor(poses[a,:3,:3]),tensor(ca[a]),tensor(point[a]),
                              tensor(poses[b,:3,:3]),tensor(ca[b]),tensor(point[b]))[0].sigmoid().cpu().numpy()
                sample[name]=summarize(score,threshold)
            variants[variant]=sample
        categories[mode]=dict(observations=len(indices),physical_instances=len(set(ids[indices].tolist())),
                             pairs=len(pairs),same=int(same.sum()),different=int((~same).sum()),variants=variants)

    result=dict(houses=1,weights_reused=True,read_only=True,api_requests=0,key_action_numbers=[165,175],panels=categories)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else "cpu")
