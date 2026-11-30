"""Fit only on the 12 training houses and freeze both arms before evaluating held-out rooms."""
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from detour_ranker import HERE,ROOT,Head,utility

SEED=301197;EPOCHS=38
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def load(split):
    sets=json.loads((ROOT/"new_view_20261129/view_design.json").read_text())["cohorts"]
    assert not set(sets["train"])&set(sets["blind"])
    source_sets=("train","extra") if split=="train" else ("blind",)
    entries=[];index=[]
    for label in source_sets:
        for h,house in enumerate(sets["train" if split=="train" else "blind"]):
            p=HERE/"private_encoded"/f"{label}_{house}.npz"
            with np.load(p) as d:
                ids=d["info"][:,0]
                for i in np.unique(ids):
                    sel=ids==i
                    assert sel.sum()==71
                    entries.append([d[k][sel] for k in ("X","XC","Y","Z","info","meta")])
                    index.append((house,label,int(i)))
    vs=zip(*entries)
    return [torch.from_numpy(np.stack(x)) for x in vs],index


def state_from_old():
    p=ROOT/"joint_train_20261129/private_joint.pt"
    assert sha(p)=="9814f29a5e7600b482f5a658ced8a1e29f329b9590bc2db35475bf6bbc2679e9"
    old=torch.load(p,map_location="cpu",weights_only=True)
    net=Head();w=net.state_dict()
    for name,v in old["weights"].items():
        dest=w[name]
        if name in ("hidden.0.weight","out.0.weight"):
            dest.zero_();dest[:,:v.shape[1]]=v
        elif name.startswith("out.2"):
            dest[0]=v[0];dest[1]=v[1];dest[2]=v[1]
        else:dest.copy_(v)
    net.load_state_dict(w)
    return net,old


def rank_loss(scores,pos):
    valid=pos.any(1)&~pos.all(1)
    a=scores[valid]
    if not len(a):return scores.sum()*0
    # Log probability mass on any positive alternative under a shared action budget.
    return (a.logsumexp(1)-a.masked_fill(~pos[valid],-float("inf")).logsumexp(1)).mean()


def main():
    os.umask(0o077);torch.set_num_threads(3)
    (x,xc,y,z,info,meta),ids=load("train")
    assert len({h for h,s,i in ids})==12 and x.shape[-1]==88
    zmu=z.flatten(0,1).mean(0);zsd=z.flatten(0,1).std(0).clamp_min(.08)
    z=(z-zmu)/zsd
    counts=y[:,:,:4].sum((0,1));posweight=((y.shape[0]*y.shape[1]-counts)/(counts+1)).sqrt().clamp(1,6)
    arm_paths={}
    for name,aux in (("detour",.8),("direct",0.)):
        torch.manual_seed(SEED);net,old=state_from_old()
        extra=x[:,:,80:].flatten(0,1)
        mu=torch.cat([old["mu"],extra.mean(0)]);sd=torch.cat([old["sd"],extra.std(0).clamp_min(.05)])
        opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.01)
        trace=[]
        for epoch in range(EPOCHS):
            losses=[]
            for batch in torch.randperm(len(ids)).split(12):
                # Every matched batch has the same obstructions, map dropout, supervision and optimization effort.
                xx=torch.cat([x[batch],xc[batch]],0).clone()
                draw=torch.rand(len(batch))<.22
                xx[draw.repeat(2),:,80:]=0
                Y=y[batch].repeat(2,1,1);Z=z[batch].repeat(2,1,1)
                emb,raw=net(((xx-mu)/sd).clamp(-6,6));p=raw.sigmoid()
                loss=F.binary_cross_entropy_with_logits(raw[:,:,:4],Y[:,:,:4],pos_weight=posweight)
                loss+=.4*F.smooth_l1_loss(p[:,:,4],Y[:,:,4])
                if aux:loss+=aux*F.smooth_l1_loss(emb,Z.clamp(-6,6))
                for select,mode in ((slice(0,len(batch)),"track"),(slice(len(batch),None),"explore")):
                    u=utility(p[select],mode)
                    reach=Y[select,:,0].bool()
                    terms=((2,.55),(1,.25)) if mode=="track" else ((3,.65),)
                    for col,coef in terms:
                        loss+=coef*rank_loss(u*6.,reach&Y[select,:,col].bool())
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),4.);opt.step()
                losses.append(float(loss.detach()))
            trace.append(float(np.mean(losses)))
        dest=HERE/f"private_{name}.pt"
        torch.save(dict(weights=net.eval().state_dict(),mu=mu,sd=sd,future_mean=zmu,future_sd=zsd),dest)
        arm_paths[name]=dict(sha256=sha(dest),first_loss=trace[0],last_loss=trace[-1])
    def count(mask):return int(mask.sum())
    reached=y[:,:,0].bool();first=y[:,:,1].bool();clear=y[:,:,2].bool();new=y[:,:,3].bool()
    result=dict(training_houses=12,training_groups=len(ids),routes_per_group=71,training_routes=len(ids)*71,
        no_rendered_target_in_start_panorama=count(meta[:,0,1]==0),budget=28,
        train_supervision=dict(traversed_to_end=count(reached),first_ten_px=count(first),clear369px=count(clear),
            novel_surface=count(new),blocked=count(~reached),reachable_no_target=count(reached&~first),
            bent_reachable_without_new_surface=count((meta[:,:,0]>=2)&reached&~new),
            bent_reachable_with_new_surface=count((meta[:,:,0]>=2)&reached&new),
            target_outside_panorama_bent_reaches_clear=count((meta[:,:,1]==0)&(meta[:,:,0]>=2)&reached&clear)),
        epoch_count=EPOCHS,seed=SEED,arms=arm_paths,old_sha256=sha(ROOT/"joint_train_20261129/private_joint.pt"),
        score_design="mode-specific fixed weighted probabilities minus predicted normalized action cost",
        enc_teacher="Frozen CLIP ResNet image embedding delta, fixed 1024-to-24 projection",
        software={n:sha(HERE/n) for n in ("fit.py","detour_ranker.py","encode.py","collect.py","evaluate.py")})
    (HERE/"training.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":main()
