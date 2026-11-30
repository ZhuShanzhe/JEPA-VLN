"""Read each held-out house only after both weights have been fitted. Paired, same action bank."""
import json
import os
import sys
import numpy as np
import torch
from verification_ranker import HERE, VerificationRanker
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/n) for n in ("detour_jepa_20261130","joint_train_20261129")]
from detour_ranker import DetourRanker
from joint_ranker import JointRanker


def sumarm(rows,name):
    s=[r["arms"][name] for r in rows]
    return {k:sum(v[k] for v in s) for k in s[0]}


def paired(rows,left,right):
    a=np.array([r["arms"][left]["joint"] for r in rows],bool)
    b=np.array([r["arms"][right]["joint"] for r in rows],bool)
    return dict(both=int((a&b).sum()),left_only=int((a&~b).sum()),right_only=int((~a&b).sum()),neither=int((~a&~b).sum()))


def evaluate():
    new=VerificationRanker()
    direct=VerificationRanker(HERE/"private_direct.pt")
    detour=DetourRanker()
    older=JointRanker()
    tmp=[]
    files=sorted((HERE/"private_encoded").glob("blind_*.npz"));assert len(files)==3
    trained=json.loads((HERE/"training.json").read_text())
    sha=__import__("hashlib").sha256
    for f,n in ((HERE/"private_verification.pt","verification"),(HERE/"private_direct.pt","direct")):
        assert sha(f.read_bytes()).hexdigest()==trained["arms"][n]["sha256"]
    visual_error={n:np.zeros(3) for n in ("verification","direct","train_mean")}
    priv=[]
    for house,p in enumerate(files):
        with np.load(p) as d:
            x,y,ids,zt=[d[k] for k in ("x","y","ids","z")]
        params=torch.load(HERE/"private_verification.pt",weights_only=True,map_location="cpu")
        with torch.inference_mode():
            ok=ids[:,7].astype(bool)
            zz=((torch.from_numpy(zt[ok])-params["zmu"])/params["zsd"]).clamp(-6,6)
            for n,head in (("verification",new),("direct",direct),("train_mean",None)):
                pred=head.net(((torch.from_numpy(x[ok])-head.mu)/head.std).clamp(-6,6))[0] if head else torch.zeros_like(zz)
                err=(zz-pred).square().reshape(-1,2,24).mean(-1).sum(0).numpy()
                visual_error[n]+=np.r_[err,len(pred)]
        for i in np.unique(ids[:,0]):
            g=ids[:,0]==i
            cx=x[g][0,:56];feat=x[g,56:]
            assert np.allclose(x[g,:56],cx)
            y0,ids0=y[g].astype(bool),ids[g]
            shortest=-ids0[:,2].astype(float)
            sc=dict(verification=new.score(cx,feat)["utility"],direct=direct.score(cx,feat)["utility"],
                    previous_detour=detour.score(cx,feat,mode="track"),earlier_joint=older.score(cx,feat[:,:24]),shortest=shortest)
            gt=y0[:,-1]
            row=dict(house=house,reachable=int(y0[:,0].any()),possible=int(gt.any()),
                requires_translation=int(gt.any() and not (gt&(ids0[:,4]==0)).any()),
                distractor_branches=int(((ids0[:,5]<369)&(ids0[:,6]>=369)&y0[:,0]).sum()), arms={})
            for n,score in sc.items():
                order=np.argsort(-score,kind="stable")
                idx=int(order[0]); reach,cl,near,j=map(int,y0[idx])
                row["arms"][n]=dict(reach=reach,clear=cl,near=near,joint=j,
                    miss_collision=1-reach,reach_clear_far=cl-j,reach_small_or_invisible=reach-cl,
                    same_class_other_clear_target_small=int(reach and not cl and ids0[idx,6]>=369),
                    top3_any=int(gt[order[:3]].any()),top5_any=int(gt[order[:5]].any()),
                    motions_charged=int(ids0[idx,3]),motions_planned=int(ids0[idx,2]),turn_only=int(ids0[idx,4]==0))
            priv.append(dict(source=p.name,start=int(i),oid=int(ids0[0,1]),chosen={k:int(np.argmax(s)) for k,s in sc.items()},**row))
            tmp.append(row)
    arms=list(tmp[0]["arms"])
    could=[r for r in tmp if r["possible"]]
    cannot=[r for r in tmp if not r["possible"]]
    result=dict(heldout_houses=len(files),heldout_groups=len(tmp),heldout_distinct_instance_keys=len({(r["house"],r["oid"]) for r in priv}),
        heldout_candidate_routes=sum(len(np.load(f)["x"]) for f in files),
        groups_with_joint_candidate=sum(r["possible"] for r in tmp),requires_translation=sum(r["requires_translation"] for r in tmp),
        same_class_alternative_clear_target_small_branches=sum(r["distractor_branches"] for r in tmp),
        verification_primary_choice_on_witnessed_groups=sumarm(could,"verification"),
        verification_primary_choice_on_no_witness_groups=sumarm(cannot,"verification"),
        scores={n:sumarm(tmp,n) for n in arms}, paired_against_verification={n:paired(tmp,"verification",n) for n in arms if n!="verification"},
        per_house=[dict(house=h+1,groups=len(rr),possible=sum(r["possible"] for r in rr),hits={n:sumarm(rr,n)["joint"] for n in arms})
                  for h in range(3) for rr in [[r for r in tmp if r["house"]==h]]],
        standardized_visual_prediction_mse={n:dict(target=round(v[0]/v[2],4),context=round(v[1]/v[2],4),visible_endpoints=int(v[2])) for n,v in visual_error.items()})
    (HERE/"heldout.json").write_text(json.dumps(result,indent=2))
    (HERE/"private_paired.json").write_text(json.dumps(priv))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    os.umask(0o077);torch.set_num_threads(2);evaluate()
