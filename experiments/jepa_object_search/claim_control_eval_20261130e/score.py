"""Attach labels after frozen selections. Publish paired counts and house-level uncertainty."""
import hashlib
import itertools
import json
from collections import Counter

import numpy as np
from scipy.stats import beta,binomtest
from protocol import HERE,HSSD,HM,ROOT,digest,write_once


def read(path):return json.loads(path.read_bytes())


def interval(k,n):
    if n==0:return None
    return [round(float(beta.ppf(.025,k,n-k+1)),4) if k else 0.,
            round(float(beta.ppf(.975,k+1,n-k)),4) if k<n else 1.]


def pair(records,a,b,key):
    counts=Counter((r["arms"][a][key],r["arms"][b][key]) for r in records)
    units=sorted({r["house"] for r in records})
    diff=np.array([sum(int(r["arms"][a][key])-int(r["arms"][b][key]) for r in records if r["house"]==h) for h in units])
    size=np.array([sum(r["house"]==h for r in records) for h in units])
    boot=[]
    for sampled in itertools.product(range(len(units)),repeat=len(units)):
        h=list(sampled)
        boot.append(float(diff[h].sum()/size[h].sum()))
    signs=list(itertools.product((-1,1),repeat=len(units)))
    win,loss=counts[(True,False)],counts[(False,True)]
    return dict(groups=len(records),left=a,right=b,endpoint=key,left_success=int(counts[(True,True)]+win),
                right_success=int(counts[(True,True)]+loss),both=counts[(True,True)],left_only=win,right_only=loss,neither=counts[(False,False)],
                difference_pp=round(100*(win-loss)/len(records),2),
                whole_house_bootstrap_95pp=np.round(np.quantile(boot,[.025,.975])*100,2).tolist(),
                paired_house_signflip_p=round(sum(abs(np.dot(sign,diff))>=abs(diff.sum()) for sign in signs)/len(signs),4),
                within_start_exact_p_under_independence=round(float(binomtest(win,win+loss).pvalue),4) if win+loss else 1.,
                per_house=[dict(house=int(h)+1,n=int(size[i]),diff_hits=int(diff[i])) for i,h in enumerate(units)])


def main():
    frozen=read(HERE/"private_frozen_sources.json")
    assert hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest()==read(HERE/"freeze.json")["source_hash"]
    for f,sha in frozen.items():assert digest(ROOT/f)==sha,f
    pred_path=HERE/"private_predictions.json";assert digest(pred_path)==read(HERE/"prediction_hash.json")["sha256"]
    pred=read(pred_path)
    hssd=[]
    for h,path in enumerate(sorted((HSSD/"private_encoded").glob("blind_*.npz"))):
        with np.load(path) as d:
            y=d["y"].reshape(-1,79,4);ids=d["ids"].reshape(-1,79,8)
            assert all(len(set(g[:,0]))==1 for g in ids)
            assert len(set(ids[:,0,0]))==len(ids)
            for j,choices in enumerate(pred["hssd"][str(h)]):
                item={"house":h,"arms":{}}
                for arm,i in choices.items():
                    item["arms"][arm]={"strict":bool(y[j,i,3]),"motions":int(ids[j,i,3])}
                hssd.append(item)
    contrast=pair(hssd,"jepa","direct","strict")
    stored=read(HSSD/"heldout.json")
    assert contrast["left_success"]==stored["scores"]["verification"]["joint"]
    assert contrast["right_success"]==stored["scores"]["direct"]["joint"]
    assert all(contrast[k]==stored["paired_against_verification"]["direct"][k] for k in ("both","left_only","right_only","neither"))
    hm=[r for h in range(5) for r in read(HERE/f"private_hm_{h}.json")]
    assert len(hm)==56 and all(6<=r["approach_actions"]<=12 for r in hm)
    history=read(HM/"history.json")
    for arm in ("jepa","direct","old","shortest"):
        stats=history[arm]
        assert all(sum(r["arms"][arm][our] for r in hm)==stats[their] for our,their in
                   (("strict","any_joint_369"),("hit","any_joint_observation"),("completed","completed"),("motions","actions")))
    counts={}
    for arm in ("jepa","direct","old","shortest"):
        rr=[r["arms"][arm] for r in hm]
        counts[arm]={k:sum(x[k] for x in rr) for k in ("strict","hit","motions","completed")}
        counts[arm]["motion_disposition"]=dict(Counter(x["status"] for x in rr))
    reference=read(ROOT/"most_full_trace_audit_20261130c/paired.json")
    room={}
    for cohort,indices,arms in (("common_original_previous_four",(1,14,21,32),("original","previous")),
                                ("common_three_arms_two",(1,21),("original","previous","current"))):
        room[cohort]={}
        for arm in arms:
            rr=[r[arm] for r in reference if r["ordinal"] in indices]
            assert len(rr)==len(indices) and all(x["status"]=="accepted" for x in rr)
            totals={k:sum(q[k] for q in rr) for k in ("found","quota_capped","steps","reports","official_fp","repeats","repeat_official_fp","sr")}
            totals.update(episodes=len(rr),required=sum(r["quota"] for r in reference if r["ordinal"] in indices),
                          exact_sr_95=interval(totals["sr"],len(rr)),official_fp_per_report_95=interval(totals["official_fp"],totals["reports"]))
            if arm=="current":
                z=[q["runtime"] for q in rr]
                totals["offered_decisions"]=sum(r["decisions_offered_openings"] for r in z)
                totals["decisions"]=sum(r["decisions"] for r in z)
                totals["opening_activations"]=sum(r["opening_activations"] for r in z)
                totals["review_requests"]=sum(r["verification_requests"] for r in z)
                totals["jepa_actions"]=sum(r["actions_matching_real_actuator"] for r in z)
                totals["zero_review_per_report_95"]=interval(0,totals["reports"])
            room[cohort][arm]=totals
    out=dict(hssd=contrast,hm_history_totals=counts,hm_history=[pair(hm,"jepa",other,key) for other in ("direct","old","shortest") for key in ("strict","hit")],
             hm_starts=len(hm),hm_shared_approach_actions=sum(r["approach_actions"] for r in hm),
             source_condition="All original candidates in each controlled test are shared annotated initial boxes; two fixed whole-room runs have no review actions.",
             rooms=room)
    write_once(HERE/"paired_audit.json",out)
    print("heldout",contrast["left_success"],contrast["right_success"],"matched HM3D",len(hm),"whole-room",len(room))


if __name__=="__main__":main()
