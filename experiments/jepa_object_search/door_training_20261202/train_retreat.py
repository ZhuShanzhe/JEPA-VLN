"""Fine-tune the observation JEPA on whole-target views after safe retreat."""
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from synthetic_doors import SIZE, FOCAL, SPLITS, box_of, render, scene, yaw_to
from retreat_menu import axes, menu, terminal, utility

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/p) for p in ("verify_pose_transfer_20261130c","layout_map_bridge_20261129","new_view_20261129")]
from scoring import FrozenImageEncoder, OccupancyPatch, describe_candidate, encode_current, supported_footprints, visual_input
from layout_memory import DX,DZ
from verification_ranker import Head, VerificationRanker
from view_model import sketch


def target_visibility(room, ident, sem, x, z, yaw, lift):
    px,cy,width,height=room["doors"][ident-1]
    xx=np.array([px-width/2,px+width/2,px+width/2,px-width/2])
    yy=np.array([cy-height/2,cy-height/2,cy+height/2,cy+height/2])
    camera=(np.column_stack([xx-x,np.full(4,4-z)]))@axes(yaw).T
    if np.min(camera[:,1])<=.04:
        return 0.,False
    u=SIZE/2+FOCAL*camera[:,0]/camera[:,1]
    v=SIZE/2-FOCAL*(yy-lift)/camera[:,1]
    margin=np.min([u.min(),v.min(),SIZE-u.max(),SIZE-v.max()])/SIZE
    area=float(np.mean(sem==ident))
    return area, bool(margin>.025 and .025<=area<=.66)


def image_pair(rgb,sem,ident):
    box=box_of(sem,ident)
    if box is None:
        return [visual_input(rgb),visual_input(rgb[:24,:24])],None
    l,t,r,b=box
    return [visual_input(rgb),visual_input(rgb[t:b,l:r])],box


def cases(encoder):
    for split, ids in SPLITS.items():
        for index in ids:
            room=scene(index)
            rng=np.random.default_rng(64423+index)
            if index%12==0:
                print("retreat room",index,flush=True)
            examples=[]
            for ident in (int(index%3)+1,):
                tx,ty,_,_=room["doors"][ident-1]
                for start in range(3):
                    x=tx+rng.uniform(-.42,.42)
                    z=4-rng.uniform(.42,1.18)
                    y=yaw_to(x,z,tx)+rng.uniform(-.30,.30)
                    lift=rng.uniform(1.08,1.48)
                    rgb,sem,_=render(room,x,z,y,lift)
                    current,b=image_pair(rgb,sem,ident)
                    if b is None:
                        continue
                    ax,az=(np.array([tx,4.])-np.array([x,z]))@axes(y).T
                    # Native packets provide noisy anchors from the visible portion of the door.
                    cue=np.array([ax+rng.normal(0,.08),ty-lift+rng.normal(0,.11),max(.12,az+rng.normal(0,.08))])
                    l,t,r,v=b
                    box=np.array([(l+r)/2/SIZE,(t+v)/2/SIZE,(r-l)/SIZE,(v-t)/SIZE,cue[2]])
                    world_x=x+DX*math.cos(y)-DZ*math.sin(y)
                    world_z=z+DX*math.sin(y)+DZ*math.cos(y)
                    grid=np.where((np.abs(world_x)<3.94)&(world_z<3.97),1,2).astype(np.uint8)
                    for _ in range(int(index%3)):
                        ox=x+rng.uniform(-1.3,1.3)
                        oz=z-rng.uniform(.4,1.5)
                        grid[(abs(world_x-ox)<.17)&(abs(world_z-oz)<.21)]=2
                    grid[(np.abs(DX)>.85+index%5*.25)&(DZ<-.45) & (grid==1)]=0
                    patch=OccupancyPatch(0.,0.,"train",0,0)
                    patch.cells[:]=grid
                    plans=menu(cue)
                    # Balanced deterministic sampling of candidate types, with in-place turns retained.
                    turns=[p for p in plans if 1 not in p]
                    walks=[p for p in plans if 1 in p]
                    plans=turns+[walks[i] for i in rng.choice(len(walks),min(12,len(walks)),replace=False)]
                    safe=supported_footprints(plans,grid)
                    next_images,labels,route=[],[],[]
                    for plan,valid in zip(plans,safe):
                        (ex,ez),dyaw=terminal(plan)
                        world=np.array([ex,ez])@axes(y)+[x,z]
                        resulting,mask,_=render(room,*world,y+dyaw,lift)
                        size,complete=target_visibility(room,ident,mask,*world,y+dyaw,lift)
                        labeled,_=image_pair(resulting,mask,ident)
                        next_images.extend(labeled)
                        labels.append([bool(valid),complete,size>=.025,bool(valid) and complete])
                        route.append(describe_candidate(plan,patch,np.zeros(2),0.,cue,box))
                    examples.append((current,next_images,labels,route,cue,box,safe,plans))
            for current,next_images,labels,route,cue,box,safe,plans in examples:
                z=encoder.encode(current+next_images).astype(np.float32)
                ctx=encode_current(z[:2].ravel(),cue,box)
                future=np.array([np.r_[sketch(z[i]),sketch(z[i+1])] for i in range(2,len(z),2)])
                inputs=np.column_stack([np.repeat(ctx[None],len(plans),axis=0),route]).astype(np.float32)
                yield split, dict(x=inputs,y=np.asarray(labels,np.float32),f=future.astype(np.float32),
                                  safe=safe.tolist(),plans=[list(p) for p in plans])


def main():
    torch.manual_seed(561)
    torch.set_num_threads(4)
    rng=np.random.default_rng(561)
    cache=HERE/"retreat_training.pt"
    if cache.exists():
        stores=torch.load(cache,weights_only=False)
    else:
        encoder=FrozenImageEncoder()
        stores={k:[] for k in SPLITS}
        for k,case in cases(encoder):
            stores[k].append(case)
        torch.save(stores,cache)
    assert all(stores.values()) and all(any(q["y"][:,3].any() for q in group) for group in stores.values())
    initial=VerificationRanker()
    model=Head()
    model.load_state_dict(initial.net.state_dict())
    norm=lambda x: ((torch.from_numpy(x)-initial.mu)/initial.std).clamp(-6,6)
    x,y,f=[torch.from_numpy(np.concatenate([q[name] for q in stores["train"]])) for name in ("x","y","f")]
    x=((x-initial.mu)/initial.std).clamp(-6,6)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)

    def evaluate(items,net,original=False):
        hit=eligible=decisions=translated=0
        with torch.inference_mode():
            for case in items:
                good=np.asarray(case["safe"],bool)
                if not good.any():
                    continue
                scores=net(norm(case["x"]))[1].sigmoid().numpy()
                u=scores[:,3] if original else utility(scores,case["plans"])
                i=int(np.where(good,u,-np.inf).argmax())
                decisions+=1
                hit+=int(case["y"][i,3])
                eligible+=int(case["y"][:,3].any())
                translated+=int(terminal(tuple(case["plans"][i]))[0][1]<-.08)
        return dict(full_view=hit,with_feasible_full_view=eligible,selected=decisions,retreat_selected=translated,
                    full_view_rate=hit/decisions if decisions else None)

    best=(-1,None)
    for epoch in range(26):
        model.train()
        for idx in np.array_split(rng.permutation(len(x)),max(1,len(x)//192)):
            future,logits=model(x[idx])
            loss=F.binary_cross_entropy_with_logits(logits,y[idx])+.6*F.smooth_l1_loss(future,f[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            optimizer.step()
        model.eval()
        score=evaluate(stores["val"],model)["full_view_rate"]
        if epoch%5==0:
            print("retreat epoch",epoch+1,"validation",score,flush=True)
        if score>best[0]:
            best=(score,dict(weights={k:v.detach().clone() for k,v in model.state_dict().items()},
                             mu=initial.mu,std=initial.std,epoch=epoch+1))
    model.load_state_dict(best[1]["weights"])
    table=dict(rooms={k:len(v) for k,v in SPLITS.items()},decision_groups={k:len(v) for k,v in stores.items()},
               ranked_view_count={k:sum(len(q["y"]) for q in v) for k,v in stores.items()},
               selected_epoch=best[1]["epoch"],before=evaluate(stores["test"],initial.net,True),
               after=evaluate(stores["test"],model))
    torch.save(best[1],HERE/"retreat_jepa.pt")
    (HERE/"retreat_results.json").write_text(json.dumps(table,indent=2))
    print("finished retreat",flush=True)


if __name__=="__main__":
    main()
