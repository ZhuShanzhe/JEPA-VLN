"""Fine-tune from the previous JEPA with current-cue conditioning and reached-only future targets."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from blocked_ranker import HERE, ORIGINAL, learned_net
from layout_model import describe, encode_current, sketch
from layout_memory import OccupancyPatch
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"pose_horizon_20261128"))
from long_data import FrozenImageEncoder


def prepare(split, houses, encoder):
    x,y,z,groups,types=[],[],[],[],[]
    for h,house in enumerate(houses):
        folder=HERE/"private_branches"/f"{split}_{house}"
        rows=json.loads((folder/"done.json").read_text())
        idxs=sorted({r["group"] for r in rows})
        names=[f"{i}_current.jpg" for i in idxs]+[f"{r['group']}_{r['route']}.jpg" for r in rows if r["reached"]]
        vec={}
        for s in range(0,len(names),32):
            batch=names[s:s+32]
            imgs=[]
            for name in batch:
                with Image.open(folder/name) as img:
                    imgs.append(np.asarray(img.convert("RGB")))
            vec.update(zip(batch,encoder.encode(imgs).astype(np.float32)))
        with np.load(ROOT/"new_view_20261129/private_data"/f"{split}_{house}.npz") as data:
            ids=data["source_index"]
            contexts=data["context"].astype(np.float32)
            cues={i:contexts[np.flatnonzero(ids==i)[0],1024:] for i in idxs}
        for i in idxs:
            with np.load(folder/f"{i}_map.npz") as d:
                xy,yaw,anchor,box=d["xy"],float(d["yaw"]),d["anchor"],d["box"]
                m=OccupancyPatch(*xy,house,0,0)
                m.cells[:]=d["cells"]
            current=vec[f"{i}_current.jpg"]
            f=encode_current(np.r_[current,cues[i]],anchor,box)
            for r in rows:
                if r["group"]!=i:continue
                x.append(np.r_[f,describe(tuple(r["plan"]),m,xy,yaw,anchor,box)])
                y.append((r["reached"],r["pixels"]>=369))
                z.append(sketch(vec[f"{i}_{r['route']}.jpg"]-current) if r["reached"] else np.zeros(24))
                groups.append((h,i));types.append(r["trigger"])
    return tuple(torch.as_tensor(np.asarray(v),dtype=torch.float32) for v in (x,y,z)),np.array(groups),types


def score(logits,y,x,g):
    p=logits.sigmoid()
    s=(p[:,0]**2*p[:,1]).detach().numpy()
    rows={}
    for name,allowed in (("all",np.ones(len(x),bool)),("admitted",((x[:,-7]==0)&(x[:,-8]==0)).numpy())):
        by_house=[]
        for h in range(int(g[:,0].max())+1):
            indices=[]
            for i in np.unique(g[g[:,0]==h,1]):
                candidates=np.flatnonzero((g[:,0]==h)&(g[:,1]==i)&allowed)
                if len(candidates):
                    indices.append(candidates[np.argmax(s[candidates])])
            by_house.append(dict(groups=len(indices),reachable=int(y[indices,0].sum()),clear=int(y[indices,1].sum())))
        rows[name]=dict(by_house=by_house,**{k:sum(r[k] for r in by_house) for k in by_house[0]})
    return rows


def main():
    os.umask(0o077)
    torch.manual_seed(29483)
    torch.set_num_threads(2)
    sets=json.loads((ROOT/"new_view_20261129/view_design.json").read_text())["cohorts"]
    fresh=json.loads((ROOT/"layout_audit_20261129/fresh_design.json").read_text())["houses"]
    assert not set(sets["train"]+sets["val"])&set(sets["blind"]+fresh)
    assert not set(sets["train"])&set(sets["val"])
    enc=FrozenImageEncoder(ROOT)
    (x,y,z),g,triggers=prepare("train",sets["train"],enc)
    (v,w,u),gv,vtriggers=prepare("val",sets["val"],enc)
    old=torch.load(ORIGINAL/"private_layout.pt",map_location="cpu",weights_only=True)
    net=learned_net(x.shape[1])
    net.load_state_dict(old["weights"])
    mu,sd=old["mu"],old["sd"]
    inp=((x-mu)/sd).clamp(-6,6)
    val=((v-mu)/sd).clamp(-6,6)
    z=((z-old["zm"])/old["zs"]).clamp(-6,6)
    with torch.inference_mode():
        baseline=score(net(val)[1],w,v,gv)
    opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.013)
    # Keep all 24 counterfactuals from each measured obstacle together in the ranking objective.
    sets_idx=[torch.from_numpy(np.flatnonzero((g==key).all(1))) for key in np.unique(g,axis=0)]
    for _ in range(30):
        for batch in torch.randperm(len(sets_idx)).split(12):
            ids=torch.stack([sets_idx[j] for j in batch])
            ix=ids.ravel()
            seen=y[ix,0].bool()
            future,lg=net(inp[ix])
            loss=F.binary_cross_entropy_with_logits(lg[:,0],y[ix,0])
            if seen.any():
                loss+=F.binary_cross_entropy_with_logits(lg[seen,1],y[ix,1][seen])+.45*F.smooth_l1_loss(future[seen],z[ix][seen])
            utility=(2*F.logsigmoid(lg[:,0])+F.logsigmoid(lg[:,1])).reshape_as(ids)
            positive=y[ids,1].bool()
            informative=positive.any(1)&~positive.all(1)
            if informative.any():
                ranked=utility[informative]
                loss+=.25*(ranked.logsumexp(1)-ranked.masked_fill(~positive[informative],-float("inf")).logsumexp(1)).mean()
            opt.zero_grad();loss.backward();opt.step()
    net.eval()
    with torch.inference_mode():
        adapted=score(net(val)[1],w,v,gv)
    ckpt=HERE/"private_blocked.pt"
    torch.save(dict(mu=mu,sd=sd,weights=net.state_dict()),ckpt)
    a,b=baseline["admitted"],adapted["admitted"]
    house_diffs=[new["clear"]-oldrow["clear"] for new,oldrow in zip(b["by_house"],a["by_house"])]
    use=(b["clear"]>a["clear"] and b["reachable"]>=a["reachable"] and sum(d>0 for d in house_diffs)>sum(d<0 for d in house_diffs))
    def stats(yy,gg,tt):
        group_types={tuple(k):v for k,v in zip(gg,tt)}
        return dict(houses=len(np.unique(gg[:,0])),events=len(group_types),candidates=len(yy),reached=int(yy[:,0].sum()),
                    reached_clear=int(yy[:,1].sum()),triggers=dict(Counter(group_types.values())))
    out=dict(train=stats(y,g,triggers),calibration=stats(w,gv,vtriggers),baseline=baseline,adapted=adapted,
             recommended=bool(use),selection_rule="Top route over candidates whose sampled centreline is fully observed/free: more correct endpoints total, reached count at least equal and more house gains than losses. Scores do not use test houses.",
             seed=29483,epochs=30,sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
             teacher="Frozen current and reached terminal visual embeddings; same instance mask area 369 pixels only as training/evaluation label. Interventions at measured contacts or low-depth obstacle vetoes; endpoint metric excludes reporting accuracy.")
    (HERE/"training.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))


if __name__=="__main__":
    main()
