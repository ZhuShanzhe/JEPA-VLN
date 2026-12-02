"""Warm-start V20 on low-texture views with existing HSSD rehearsal."""
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F

from synthetic_doors import SPLITS, box_of, crop_pair, render, scene, yaw_to

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"jepa_reid_v20/model"))
from reid_model import mask_context, load_matcher, preprocess
from train import choose_threshold, delta, describe, make_pairs, predict


def observations():
    for split, rooms in SPLITS.items():
        for index in rooms:
            room=scene(index)
            rng=np.random.default_rng(421113+index)
            if index%12==0:
                print("encode room",index,flush=True)
            for ident,(target,_,_,_) in enumerate(room["doors"],1):
                bx=target+rng.uniform(-.35,.35)
                bz=4.-rng.uniform(.55,1.18)
                by=yaw_to(bx,bz,target)
                views=[(bx,bz,by+offset,True) for offset in (-.50,0.,.50)]
                for lateral in (-.62,-.28,.18,.47):
                    x=target+lateral+rng.uniform(-.16,.16)
                    z=4.-rng.uniform(1.1,2.9)
                    views.append((x,z,yaw_to(x,z,target)+rng.uniform(-.29,.29),False))
                for i,(x,z,yaw,near) in enumerate(views):
                    rgb,sem,_=render(room,x,z,yaw,1.31+rng.uniform(-.13,.13),rng.uniform(-.11,.11),rng.uniform(.82,1.14))
                    box=box_of(sem,ident)
                    if box is None:
                        continue
                    choices=[(box,"full")]
                    if i in (1,2,4,6):
                        l,t,r,b=box
                        partial=np.array([l+(r-l)//8,t+(b-t)//5,r-(r-l)//4,b-(b-t)//4])
                        if np.count_nonzero(sem[partial[1]:partial[3],partial[0]:partial[2]]==ident)>80:
                            choices.append((partial,"part"))
                    for used,tag in choices:
                        crop,context,local=crop_pair(rgb,used)
                        yield dict(split=split,house=index,category=room["category"],instance=ident,
                                   camera_heading_deg=-math.degrees(yaw),view=i,crop=tag,near=near),(
                                       preprocess(crop),preprocess(mask_context(context,local)))


def featurize(model):
    blocks,rows,imgs,contexts=[],[],[],[]
    for row,(obj,ctx) in observations():
        rows.append(row); imgs.append(obj); contexts.append(ctx)
        if len(imgs)==28:
            blocks.append(model.encoder(torch.stack(imgs).to(model.device),torch.stack(contexts).to(model.device)).cpu())
            imgs,contexts=[],[]
    if imgs:
        blocks.append(model.encoder(torch.stack(imgs).to(model.device),torch.stack(contexts).to(model.device)).cpu())
    return rows,torch.cat(blocks)


def make_synthetic_pairs(rows,split):
    rng=np.random.default_rng(9904)
    groups={}
    for i,row in enumerate(rows):
        if row["split"]==split:
            groups.setdefault(row["house"],{}).setdefault(row["instance"],[]).append(i)
    pairs=[]
    for group in groups.values():
        for instance,items in group.items():
            negatives=[j for key,others in group.items() if key!=instance for j in others]
            for i in items:
                for j in rng.permutation([j for j in items if rows[i]["view"]!=rows[j]["view"]])[:5]:
                    comparable=[k for k in negatives if rows[k]["crop"]==rows[j]["crop"] and rows[k]["view"]==rows[j]["view"]]
                    pairs.extend([(i,j,1),(i,int(rng.choice(comparable or negatives)),0)])
    return np.array(pairs,dtype=np.int64)


def metrics(p,s,threshold,rows=None):
    out=describe(p[:,2],s,threshold)
    if rows is not None:
        mixed=np.array([rows[i]["crop"]!=rows[j]["crop"] for i,j,_ in p])
        out["full_partial"]=describe(p[mixed,2],s[mixed],threshold)
        for key in ("door","cabinet_door","access_panel"):
            ids=np.array([rows[i]["category"]==key for i in p[:,0]])
            out[key]=describe(p[ids,2],s[ids],threshold)
    return out


def main():
    torch.manual_seed(861)
    torch.set_num_threads(4)
    rng=np.random.default_rng(2113)
    device="cuda" if torch.cuda.is_available() else "cpu"
    base=ROOT/"jepa_reid_v20"
    source=base/"model/jepa.pt"
    model=load_matcher(ROOT,source,device)
    raw=torch.load(source,weights_only=True,map_location="cpu")
    cache=HERE/"synthetic_features.pt"
    if cache.exists():
        loaded=torch.load(cache,weights_only=True)
        rows,feat=loaded["rows"],loaded["features"]
    else:
        rows,feat=featurize(model)
        torch.save(dict(rows=rows,features=feat),cache)
    feat=feat.to(device)
    hssd=[json.loads(line) for line in (base/"data/manifest.jsonl").read_text().splitlines()]
    old=torch.load(base/"model/features.pt",weights_only=True,map_location="cpu")["features"].to(device)
    assert len(old)==len(hssd)
    syn={split:make_synthetic_pairs(rows,split) for split in SPLITS}
    hp={split:make_pairs(hssd,split) for split in SPLITS}
    hp={split:p[rng.permutation(len(p))[:11000]] for split,p in hp.items()}
    def heading(meta,pairs):
        return {split:torch.tensor([delta(meta,i,j) for i,j,_ in p],dtype=torch.float32,device=device)
                for split,p in pairs.items()}
    sa,ha=heading(rows,syn),heading(hssd,hp)
    orig=predict(model.head,feat,syn["test"],sa["test"],device)
    orig_h=predict(model.head,old,hp["test"],ha["test"],device)
    head=model.head
    optimizer=torch.optim.AdamW(head.parameters(),lr=.00035,weight_decay=.012)
    best=(-1,None)
    for epoch in range(14):
        head.train()
        for ix in np.array_split(rng.permutation(len(syn["train"])),math.ceil(len(syn["train"])/240)):
            j=rng.integers(len(hp["train"]),size=128)
            sp,hp_batch=syn["train"][ix],hp["train"][j]
            a=torch.cat([feat[sp[:,0]],old[hp_batch[:,0]]])
            b=torch.cat([feat[sp[:,1]],old[hp_batch[:,1]]])
            label=torch.as_tensor(np.r_[sp[:,2],hp_batch[:,2]],device=device).float()
            logits,sim=head(a,b,torch.cat([sa["train"][ix],ha["train"][j]]))
            loss=F.binary_cross_entropy_with_logits(logits,label)+2.8*(1-sim[label>0].mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),3.)
            optimizer.step()
        head.eval()
        vs=predict(head,feat,syn["val"],sa["val"],device)
        vh=predict(head,old,hp["val"],ha["val"],device)
        thr=max(choose_threshold(syn["val"][:,2],vs),choose_threshold(hp["val"][:,2],vh))
        score=describe(syn["val"][:,2],vs,thr)["tpr"]+.4*describe(hp["val"][:,2],vh,thr)["tpr"]
        print("epoch",epoch+1,"validation",round(score,4),"threshold",round(thr,4),flush=True)
        if score>best[0]:
            best=(score,dict(raw,state_dict={k:v.detach().cpu().clone() for k,v in head.state_dict().items()},
                             threshold=thr,epoch=epoch+1,training_domains=["synthetic_low_texture","hssd_rehearsal"]))
    pack=best[1]
    head.load_state_dict(pack["state_dict"])
    out=dict(observations=len(rows),rooms={k:len(v) for k,v in SPLITS.items()},threshold_before=model.threshold,
             threshold_after=pack["threshold"],selected_epoch=pack["epoch"],test={})
    for name,f,p,angle,score0,group in (("low_texture",feat,syn["test"],sa["test"],orig,rows),
                                       ("hssd",old,hp["test"],ha["test"],orig_h,None)):
        score1=predict(head,f,p,angle,device)
        out["test"][name]=dict(before=metrics(p,score0,model.threshold,group),
                               after=metrics(p,score1,pack["threshold"],group))
    torch.save(pack,HERE/"door_jepa.pt")
    (HERE/"identity_results.json").write_text(json.dumps(out,indent=2))
    print("finished identity",flush=True)


if __name__=="__main__":
    main()
