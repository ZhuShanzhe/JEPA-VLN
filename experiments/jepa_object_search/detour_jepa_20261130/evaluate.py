"""Frozen paired test on different HSSD houses. Ground truth is read only after candidate selection."""
import collections
import json
import os
import numpy as np
import torch
from fit import HERE,ROOT,load,sha
from detour_ranker import DetourRanker
import sys
sys.path.insert(0,str(ROOT/"joint_train_20261129"))
from joint_ranker import JointRanker


def run():
    os.umask(0o077);torch.set_num_threads(2)
    freeze=json.loads((HERE/"training.json").read_text())
    for n,h in freeze["software"].items():assert sha(HERE/n)==h
    arms={}
    for n,rec in freeze["arms"].items():
        ck=HERE/f"private_{n}.pt";assert sha(ck)==rec["sha256"];arms[n]=DetourRanker(ck)
    prior=JointRanker()
    (x,xc,y,z,info,meta),ids=load("blind")
    assert len({h for h,s,i in ids})==3 and all(s=="blind" for h,s,i in ids)
    house_index={h:i for i,h in enumerate(sorted({h for h,s,i in ids}))}
    norm=lambda d:dict(d)
    data=collections.defaultdict(collections.Counter);pair=collections.defaultdict(collections.Counter);raw=[]
    latent_errors={k:[] for k in arms}
    for k,key in enumerate(ids):
        group={}
        inf=info[k].numpy();m=meta[k].numpy();Y=y[k].numpy();geom=x[k,:,56:].numpy()
        A=inf[:,1]
        assert A.max()<=28 and (inf[:,3]<=A).all()
        # Match the known-ground check shared by the previous observation-waypoint implementation.
        admitted=(geom[:,8]==0)&(geom[:,9]==0)
        for check,allow in (("all",A<=28),("known_free",admitted)):
            if not allow.any():continue
            for mode,inputs,target_col in (("track",x[k].numpy(),2),("explore",xc[k].numpy(),3)):
                c=inputs[0,:56];features=inputs[:,56:]
                scores={n:arm.score(c,features,mode) for n,arm in arms.items()}
                scores["previous"]=prior.score(c,features[:,:24])
                # Global shortest and shortest translating route (when one is admissible) are distinct controls.
                scores["shortest"]=-A.astype(float)
                scores["shortest_move"]=-A.astype(float)-1000*(inf[:,2]==0)
                chosen={n:int(np.argmax(np.where(allow,s,-np.inf))) for n,s in scores.items()}
                def criterion(j):return bool(Y[j,0] and Y[j,target_col])
                labels=["all"]
                if m[0,1]==0:labels.append("all_yaws_zero")
                positive=Y[:,0].astype(bool)&Y[:,target_col].astype(bool)&allow
                if np.any(positive):labels.append("possible")
                if np.any(positive&(m[:,0]>=2)) and not np.any(positive&(m[:,0]<2)):labels.append("only_bends_achieve_goal")
                labels.append("house_"+str(house_index[key[0]]+1))
                for category in labels:
                    base=f"{check}/{mode}/{category}"
                    for n,j in chosen.items():
                        rec=data[base+"/"+n]
                        rec.update(dict(groups=1,achieved=criterion(j),route_reached=bool(Y[j,0]),
                             first=bool(Y[j,1]),clear=bool(Y[j,2]),new_region=bool(Y[j,3]),bent=bool(m[j,0]>=2),
                             proposed_actions=int(A[j]),executed_actions=int(inf[j,3]),oracle_achievable=bool(positive.any())))
                    for n in ("direct","previous","shortest","shortest_move"):
                        a,b=criterion(chosen[n]),criterion(chosen["detour"])
                        pair[base+"/vs_"+n].update({("both","gained","lost","neither")[(0 if a and b else 1 if b else 2 if a else 3)]:1})
                group[check+"_"+mode]=chosen
                if mode=="track" and check=="all":
                    for n,arm in arms.items():
                        cp=torch.load(HERE/f"private_{n}.pt",map_location="cpu",weights_only=True)
                        with torch.inference_mode():
                            xx,_=arm.inputs(c,features,mode);pred=arm.net(xx)[0]
                            actual=((z[k]-cp["future_mean"])/cp["future_sd"]).clamp(-6,6)
                            latent_errors[n].append(float(torch.mean((pred-actual)**2)))
        raw.append(dict(house=key[0],source_key=key[2],selected=group))
    ck={}
    for check in ("all","known_free"):
        for mode in ("track","explore"):
            for n in arms:
                assert data[f"{check}/{mode}/all/{n}"]["groups"]==len(ids)
    out=dict(houses=len(house_index),groups=len(ids),routes=len(ids)*71,origin_action_cap=28,
          no_target_any_yaw=sum(int(meta[k,0,1]==0) for k in range(len(ids))),
          metrics={k:norm(v) for k,v in data.items()},paired={k:norm(v) for k,v in pair.items()},
          normalized_future_embedding_mse={k:float(np.mean(v)) for k,v in latent_errors.items()})
    (HERE/"private_inputs_decisions.json").write_text(json.dumps(raw));(HERE/"heldout.json").write_text(json.dumps(out,indent=2)+"\n")
    for k,v in out["metrics"].items():
        if "/all/" in k:print(k,v["achieved"],v["route_reached"],v["groups"],flush=True)


if __name__=="__main__":run()
