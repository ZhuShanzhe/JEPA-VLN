"""Rank, shortlist, physical action and ablation audit of frozen HSSD route-ranking policies."""
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;EXPT=ROOT/"detour_jepa_20261130"
sys.path[:0]=[str(EXPT),str(ROOT/"joint_train_20261129")]
from fit import load,sha
from detour_ranker import DetourRanker,utility
from joint_ranker import JointRanker


def paired(out1,out2):
    a,b=np.array(out1).astype(bool),np.array(out2).astype(bool)
    return dict(both=int((a&b).sum()),only_detour=int((a&~b).sum()),only_other=int((~a&b).sum()),neither=int((~a&~b).sum()))


def per100(n,den):
    return round(100*n/den,4) if den else None


def analyze_sample(score,ok,pos,events,actual_cost):
    ordered=ok[np.argsort(-score[ok],kind="stable")]
    j=ordered[0]; max_positives=int(pos[ok].sum())
    result=dict(strict=bool(pos[j]),actions=int(actual_cost[j]),j=int(j),n=int(len(ok)),useful=max_positives,
                sum_mrr=0.,sum_ap=0.,auc=None,earliest_useful_rank=None,events={},short={})
    rank=np.flatnonzero(pos[ordered])+1
    if len(rank):
        result["earliest_useful_rank"]=int(rank[0]);result["sum_mrr"]=float(1/rank[0])
        result["sum_ap"]=float((np.arange(1,len(rank)+1)/rank).mean())
        if max_positives<len(ok):
            scores=score[ok]
            dif=scores[pos[ok]][:,None]-scores[~pos[ok]][None,:]
            result["auc"]=float(((dif>0)+.5*(dif==0)).mean())
    for k in (1,3,5,10):
        cut=ordered[:k]
        tp=int(pos[cut].sum());bad=len(cut)-tp
        result["short"][k]=dict(kept=len(cut),retained_useful=tp,retained_useless=bad,
            discarded_useful=max_positives-tp,discarded_useless=len(ok)-max_positives-bad,hit_group=tp>0)
    for kind,times in events.items():
        first=int(times[j]);assert 0<=first<=actual_cost[j]
        result["events"][kind]=dict(at=first,charged=first or int(actual_cost[j]))
    return result


def aggregate(rows):
    if not rows:return {}
    admissible=sum(r["n"] for r in rows)
    good=sum(r["useful"] for r in rows)
    possible=[r for r in rows if r["earliest_useful_rank"] is not None]
    mixed=[r for r in rows if r["auc"] is not None]
    out=dict(groups=len(rows),admitted=admissible,useful=good,achievable_groups=len(possible),
          strict_hits=sum(r["strict"] for r in rows),full_actions=sum(r["actions"] for r in rows))
    out["strict_hits_per100_full_actions"]=per100(out["strict_hits"],out["full_actions"])
    out["average_first_useful_rank_on_possible"]=round(float(np.mean([r["earliest_useful_rank"] for r in possible])),4) if possible else None
    out["mrr_on_possible"]=round(sum(r["sum_mrr"] for r in rows)/len(possible),4) if possible else None
    out["ap_on_possible"]=round(sum(r["sum_ap"] for r in rows)/len(possible),4) if possible else None
    out["mean_within_group_auc"]=round(float(np.mean([r["auc"] for r in mixed])),4) if mixed else None
    out["groups_with_both_labels"]=len(mixed)
    out["shortlists"]={}
    for k in (1,3,5,10):
        v=Counter()
        for r in rows:v.update(r["short"][k])
        v=dict(v);assert v["retained_useful"]+v["discarded_useful"]==good
        v["useless_pct_of_kept"]=per100(v["retained_useless"],v["kept"])
        v["useless_removed_pct"]=per100(v["discarded_useless"],admissible-good)
        v["all_useful_lost_pct"]=per100(v["discarded_useful"],good)
        v["feasible_groups_dropped"]=len(possible)-v["hit_group"]
        out["shortlists"][k]=v
    out["early_stop"]={}
    for kind in rows[0]["events"]:
        t=np.array([r["events"][kind]["at"] for r in rows])
        cost=sum(r["events"][kind]["charged"] for r in rows)
        out["early_stop"][kind]=dict(event_hits=int((t>0).sum()),charged_actions=cost,
              events_per100_actions=per100(int((t>0).sum()),cost),median_on_observed=float(np.median(t[t>0])) if np.any(t) else None,
              charges_on_no_event=sum(r["events"][kind]["charged"] for r in rows if not r["events"][kind]["at"]))
    return out


def run():
    os.umask(0o077);torch.set_num_threads(1);rng=np.random.default_rng(301199)
    training=json.loads((EXPT/"training.json").read_text())
    for file,digest in training["software"].items():assert sha(EXPT/file)==digest
    arms={}
    for a,d in training["arms"].items():
        p=EXPT/f"private_{a}.pt";assert sha(p)==d["sha256"];arms[a]=DetourRanker(p)
    previous=JointRanker()
    old=json.loads((EXPT/"private_inputs_decisions.json").read_text())
    accepted=json.loads((EXPT/"heldout.json").read_text())
    (x,xc,Y,Z,info,meta),keys=load("blind")
    assert len(keys)==51
    order=[];hard={m:Counter() for m in ("track","explore")}
    phys_cache={};main=defaultdict(list);ab=defaultdict(list);replay_count=0
    # Per-permutation arrays preserve grouping; bootstrap is unnecessary for a deterministic ranking comparison.
    for i,(house,split,group) in enumerate(keys):
        assert split=="blind";order.append(house)
        if house not in phys_cache:
            ds=json.loads((EXPT/"private_data"/f"blind_{house}/index.json").read_text())
            phys_cache[house]={r["group"]:r["rows"] for r in ds}
        phys=phys_cache[house][group];A=np.array([len(r["actions"]) for r in phys])
        current_selection,=[r["selected"] for r in old if r["house"]==house and r["source_key"]==group]
        assert len(phys)==71 and A.max()<=28
        ok=np.flatnonzero((x[i,:,64].numpy()==0)&(x[i,:,65].numpy()==0))
        assert len(ok)>0
        for mode,X,key in (("track",x[i].numpy(),"clear"),("explore",xc[i].numpy(),"novel")):
            ctx=X[0,:56];features=X[:,56:]
            scores={a:arm.score(ctx,features,mode) for a,arm in arms.items()}
            scores["previous"]=previous.score(ctx,features[:,:24])
            scores["shortest_all"]=-A.astype(float)
            scores["shortest_move"]=-A.astype(float)-1000*(info[i,:,2].numpy()==0)
            all_ab={}
            for a,arm in arms.items():
                with torch.inference_mode():
                    inp,_=arm.inputs(ctx,features,mode)
                    zz,p=arm.net(inp)
                    def changed(newz):
                        logits=arm.net.out(torch.cat([newz,inp[ok,-32:]],dim=1))
                        return utility(logits.sigmoid(),mode).numpy()
                    z=zz[ok];assert np.allclose(changed(z),scores[a][ok],atol=1e-6)
                    values=[changed(z.mean(0,keepdims=True).expand_as(z))]
                    # Permute only among action choices admitted by the same map at this same observation.
                    values.extend(changed(z[rng.permutation(len(z))]) for _ in range(32))
                    all_ab[a]=values
            # Read target outcomes exclusively after all original and perturbed predictions have been produced.
            outcomes={s:np.array([r[s] for r in phys]) for s in ("reached","first","clear","novel","cost")}
            pos=outcomes["reached"].astype(bool)&(outcomes[key]>0)
            ev={k:outcomes[k] for k in (("first","clear") if mode=="track" else ("novel",))}
            h=hard[mode];h.update(dict(all=71,all_useful=int(pos.sum()),map_kept=len(ok),map_kept_useful=int(pos[ok].sum())))
            for a,score in scores.items():
                rec=analyze_sample(score,ok,pos,ev,outcomes["cost"])
                arm="shortest" if a=="shortest_all" else a
                assert rec["j"]==current_selection["known_free_"+mode][arm]
                main[mode+"/"+a].append(rec)
            for a,ablations in all_ab.items():
                for n,s in enumerate(ablations):
                    ss=np.full(71,-1e10);ss[ok]=s
                    ab[mode+"/"+a+"/"+str(n)].append(analyze_sample(ss,ok,pos,ev,outcomes["cost"]))
        replay_count+=len(phys)
    assert replay_count==3621
    out={"houses":len(set(order)),"groups":51,"physical_routes":3621,"action_limit":28,
         "policy_applies_learned_hard_prune":False,"design_sha256":sha(HERE/"design.json"),
         "source_heldout_sha256":sha(EXPT/"heldout.json"),"hard_map_gate":{},"modes":{},"ablation":{}}
    for mode in ("track","explore"):
        m={};out["modes"][mode]=m;prior=main[mode+"/detour"]
        h=hard[mode]
        out["hard_map_gate"][mode]=dict(h,removed_useful=h["all_useful"]-h["map_kept_useful"],
            removed_useless=h["all"]-h["map_kept"]-(h["all_useful"]-h["map_kept_useful"]))
        for a in ("detour","direct","previous","shortest_move","shortest_all"):
            rows=main[mode+"/"+a];v=aggregate(rows);m[a]=v
            assert v["strict_hits"]==accepted["metrics"][f"known_free/{mode}/all/"+("shortest" if a=="shortest_all" else a)]["achieved"]
            v["vs_detour"]={"same_top1":sum(a["j"]==b["j"] for a,b in zip(prior,rows))}
            for k in (1,3,5,10):
                v["vs_detour"][f"top{k}_hit_groups"]=paired([r["short"][k]["hit_group"] for r in prior],[r["short"][k]["hit_group"] for r in rows])
            for e in rows[0]["events"]:
                times=[(u["events"][e]["at"],v0["events"][e]["at"]) for u,v0 in zip(prior,rows)]
                both=[(p,q) for p,q in times if p and q]
                v["vs_detour"][e]=dict(paired_hits=paired([p for p,q in times],[q for p,q in times]),
                    matched_hits=len(both),detour_actions_on_matched=sum(p for p,q in both),other_actions_on_matched=sum(q for p,q in both),
                    detour_faster=sum(p<q for p,q in both),tied=sum(p==q for p,q in both),other_faster=sum(q<p for p,q in both))
            v["per_house"]=[{"strict":sum(r["strict"] for h,r in zip(order,rows) if h==house),
                             "full_actions":sum(r["actions"] for h,r in zip(order,rows) if h==house),
                             "with_mixed_labels":sum(r["auc"] is not None for h,r in zip(order,rows) if h==house)}
                             for house in sorted(set(order))]
        for a in arms:
            def stat(rs):
                v=aggregate(rs)
                return dict(strict=v["strict_hits"],mrr=v["mrr_on_possible"],auc=v["mean_within_group_auc"],
                            top5_retained_useful=v["shortlists"][5]["retained_useful"],
                            top5_covered_groups=v["shortlists"][5]["hit_group"],full_actions=v["full_actions"])
            rr=[stat(ab[mode+"/"+a+"/"+str(n)]) for n in range(1,33)]
            out["ablation"][mode+"/"+a]=dict(original=stat(main[mode+"/"+a]),mean=stat(ab[mode+"/"+a+"/0"]),
                within_group_permutation_32_mean={k:round(float(np.mean([q[k] for q in rr])),4) for k in rr[0]},
                within_group_permutation_32_range={k:[min(q[k] for q in rr),max(q[k] for q in rr)] for k in rr[0]})
    (HERE/"efficiency.json").write_text(json.dumps(out,indent=2)+"\n")
    print({m:{a:(v["strict_hits"],v["shortlists"][5]["hit_group"],v["mean_within_group_auc"]) for a,v in mm.items()} for m,mm in out["modes"].items()})


if __name__=="__main__":run()
