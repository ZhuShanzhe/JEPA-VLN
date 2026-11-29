"""Train on real alternate terminal views, including turn-only actions, without evaluation-house outcomes."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F

from joint_ranker import JointHead, JointRanker, HERE
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/"blocked_training_20261129"),str(ROOT/"joint_pose_20261129")]
import train_blocked as old
from joint_features import describe_joint


def collect_metrics(logits,labels,x,groups):
    p=logits.sigmoid()
    score=(p[:,0]**2*p[:,1]).numpy()
    result={}
    ids_by_group=np.arange(len(labels)).reshape(-1,56)
    for which in ("all","mapped"):
        tally=Counter()
        by_house={}
        for ids in ids_by_group:
            assert len(np.unique(groups[ids],axis=0))==1
            house=int(groups[ids[0],0])
            available=ids if which=="all" else ids[((x[ids,-16]==0)&(x[ids,-15]==0)).numpy()]
            if not len(available): continue
            selected=int(available[np.argmax(score[available])])
            yaw=bool((selected-ids[0])<11)
            reached=bool(labels[selected,0])
            visible=bool(labels[selected,1])
            rec=Counter(groups=1,reached=reached,same_target_clear=visible,
                        attainable_in_pool=bool(labels[available,1].any()),selected_yaw=yaw,clear_yaw=yaw and visible)
            tally.update(rec)
            by_house.setdefault(house,Counter()).update(rec)
        result[which]=dict(tally,by_house=list(by_house.values()))
    # Isolate terminal direction choice within the 15 groups of three yaw alternatives per endpoint.
    by_end=ids_by_group[:,11:].reshape(-1,3)
    clear=labels[by_end,1].numpy().astype(bool)
    contrast=clear.any(1)&~clear.all(1)
    selected=score[by_end].argmax(1)
    result["heading_contrasts"]={"endpoints":int(contrast.sum()),"selected_clear":int(clear[np.arange(len(clear)),selected][contrast].sum())}
    return result


def main():
    os.umask(0o077)
    torch.manual_seed(29841)
    torch.set_num_threads(2)
    cohorts=json.loads((ROOT/"new_view_20261129/view_design.json").read_text())["cohorts"]
    assert set(cohorts["train"]).isdisjoint(cohorts["val"])
    enc=old.FrozenImageEncoder(ROOT)
    with patch.object(old,"HERE",HERE),patch.object(old,"describe",describe_joint):
        (x,y,z),g,_=old.prepare("train",cohorts["train"],enc)
        (v,w,_),gv,_=old.prepare("val",cohorts["val"],enc)
    prior=torch.load(ROOT/"layout_detour_20261129/private_layout.pt",map_location="cpu",weights_only=True)
    net=JointHead(x.shape[1])
    weights=net.state_dict()
    for name,previous in prior["weights"].items():
        if name in ("hidden.0.weight","out.0.weight"):
            weights[name].zero_()
            weights[name][:,:previous.shape[1]]=previous
        else:
            weights[name]=previous
    net.load_state_dict(weights)
    mu=torch.cat((prior["mu"],x[:,-8:].mean(0)))
    sd=torch.cat((prior["sd"],x[:,-8:].std(0).clamp_min(.05)))
    train=((x-mu)/sd).clamp(-6,6)
    valid=((v-mu)/sd).clamp(-6,6)
    future_z=((z-prior["zm"])/prior["zs"]).clamp(-6,6)
    with torch.inference_mode():
        original=collect_metrics(net(valid)[1],w,v,gv)
    opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.01)
    group_ids=torch.arange(len(y)).reshape(-1,56)
    for epoch in range(30):
        for batch in torch.randperm(len(group_ids)).split(10):
            ids=group_ids[batch]
            ix=ids.ravel()
            latent,lg=net(train[ix])
            reached=y[ix,0].bool()
            loss=F.binary_cross_entropy_with_logits(lg[:,0],y[ix,0])
            loss+=F.binary_cross_entropy_with_logits(lg[reached,1],y[ix,1][reached])
            loss+=.45*F.smooth_l1_loss(latent[reached],future_z[ix][reached])
            utility=(2*F.logsigmoid(lg[:,0])+F.logsigmoid(lg[:,1])).reshape_as(ids)
            def rank(scores,positive):
                nontrivial=positive.any(1)&~positive.all(1)
                q=scores[nontrivial]
                return (q.logsumexp(1)-q.masked_fill(~positive[nontrivial],-float("inf")).logsumexp(1)).mean() if len(q) else scores.sum()*0
            positive=y[ids,1].bool()
            loss+=.3*rank(utility,positive)
            loss+=.3*rank(utility[:,11:].reshape(-1,3),positive[:,11:].reshape(-1,3))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.inference_mode():
        calibrated=collect_metrics(net(valid)[1],w,v,gv)
    checkpoint=HERE/"private_joint.pt"
    torch.save(dict(mu=mu,sd=sd,weights=net.state_dict()),checkpoint)
    loaded=JointRanker()
    with torch.inference_mode():
        test=loaded.score(v[0,:-24].numpy(),v[:56,-24:].numpy())
        prob=net(valid[:56])[1].sigmoid()
        assert np.allclose(test,(prob[:,0]**2*prob[:,1]).numpy(),atol=1.e-5)
    def split_stats(yy,gg):
        return dict(houses=len(np.unique(gg[:,0])),triggers=len(yy)//56,candidates=len(yy),turn_only=len(yy)//56*11,
                    one_leg=len(yy)//56*15,two_leg=len(yy)//56*15,three_leg=len(yy)//56*15,
                    reached=int(yy[:,0].sum()),clear=int(yy[:,1].sum()))
    result=dict(train=split_stats(y,g),calibration=split_stats(w,gv),original_weights=original,
                trained_weights=calibrated,epochs=30,seed=29841,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                rule="Candidate sets identical for both models; old 16-dimensional ranker is extended by zero weights on "
                "8 jointly encoded pose/heading features. Same-location turns previously unsupported are also offered to "
                "the old-weight comparison. Mapped requires no unknown or blocked body-centre midpoint/endpoints.")
    (HERE/"training.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    main()
