"""Frozen twin-arm fit, no held-out house is opened by this program."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from verification_ranker import Head,HERE

SEED=60419
EPOCHS=48


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def train(arm, x, y, z, valid, group, mu, std, scale):
    torch.manual_seed(SEED)
    trajectory_rng=torch.Generator().manual_seed(SEED)
    net=Head()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.005)
    ng=len(group)
    pweight=((1-y.mean(0))/y.mean(0).clamp_min(.001)).clamp(.8,8.)
    index=torch.stack(group)
    assert all(len(a)==79 for a in group)
    log=[]
    for epoch in range(EPOCHS):
        losses=[]
        for arr in torch.randperm(ng,generator=trajectory_rng).split(12):
            idx=index[arr]
            pred,scores=net(x[idx])
            cls=F.binary_cross_entropy_with_logits(scores,y[idx],pos_weight=pweight)
            # Equal weight per searchable start; compare joint-good against joint-bad choices.
            signs=y[idx][...,-1]
            pair=(signs[:,:,None]>signs[:,None,:])
            delta=scores[...,3,None]-scores[...,3].unsqueeze(1)
            rank=(F.softplus(-delta)*pair).sum((1,2))/pair.sum((1,2)).clamp_min(1)
            mask=valid[idx].unsqueeze(-1)
            visual=(F.smooth_l1_loss(pred,z[idx],reduction="none")*mask).sum()/(mask.sum()*48).clamp_min(1)
            loss=cls+.35*rank.mean() + (1. if arm=="verification" else 0.)*visual
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            losses.append((float(cls.detach()),float(rank.mean().detach()),float(visual.detach())))
        if epoch in (0,15,31,47):
            log.append(np.mean(losses,axis=0).round(5).tolist())
    dst=HERE/("private_"+arm+".pt")
    if dst.exists():
        raise FileExistsError(dst)
    torch.save(dict(weights=net.state_dict(),mu=mu,std=std,zmu=scale[0],zsd=scale[1],seed=SEED),dst)
    return dict(sha256=sha(dst),training_losses=log)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(2)
    files=sorted((HERE/"private_encoded").glob("train_*.npz"))
    assert len(files)==12
    xs,ys,zs,vs,groups=[],[],[],[],[]
    sizes=[]
    offset=0
    for p in files:
        with np.load(p) as a:
            x,y,z,ids=[a[k] for k in ("x","y","z","ids")]
        xs.append(x);ys.append(y);zs.append(z);vs.append(ids[:,7].astype(bool))
        local=list(np.unique(ids[:,0]))
        for i in local:
            groups.append(torch.LongTensor(np.flatnonzero(ids[:,0]==i)+offset))
        offset+=len(x)
        sizes.append([len(local),len(x)])
    x,y,z,valid=[torch.from_numpy(np.concatenate(a)) for a in (xs,ys,zs,vs)]
    mu,std=x.mean(0),x.std(0).clamp_min(.04)
    zm,zs=z[valid].mean(0),z[valid].std(0).clamp_min(.08)
    x=((x-mu)/std).clamp(-6,6)
    z=((z-zm)/zs).clamp(-6,6)
    report=dict(seed=SEED,epochs=EPOCHS,train_houses=len(files),train_starts=len(groups),train_branches=len(x),
        observations_with_both_teachers=int(valid.sum()),success_targets=y.sum(0).int().tolist(),per_house=sizes,
        thresholds=dict(clear_pixels=369,image_width=192,image_height=192,near_optical_depth_m=2,initial_min_pixels=38,initial_max_pixels=368,max_actions=24),
        training_data_sha256=[sha(f) for f in files],arms={})
    for arm in ("verification","direct"):
        report["arms"][arm]=train(arm,x,y,z,valid,groups,mu,std,(zm,zs))
    (HERE/"training.json").write_text(json.dumps(report,indent=2))
    print(report["arms"],flush=True)
