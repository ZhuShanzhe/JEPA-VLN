"""Score matched footage, after both viewpoint policies have completed their six simulator actions."""
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def read(p):
    return json.loads(p.read_bytes())


def is_hit(x,threshold,criterion):
    if criterion=="joint":
        return x["view_distance"]<=.25 and x["pixels"]>=threshold
    if criterion=="visible":
        return x["pixels"]>=threshold
    return x["view_distance"]<=.25


def contrast(rows,threshold,criterion,initial):
    by_house=Counter();den=Counter();counts=Counter()
    for r in rows:
        at_start=is_hit(r["jepa"]["samples"][0],threshold,criterion)
        if initial is not None and at_start!=initial:continue
        a,b=[any(is_hit(x,threshold,criterion) for x in r[arm]["samples"][1:]) for arm in ("jepa","turn")]
        counts["both" if a and b else "jepa_only" if a else "turn_only" if b else "neither"]+=1
        by_house[r["house"]]+=int(a)-int(b)
        den[r["house"]]+=1
    n=sum(counts.values())
    groups=sorted(den)
    intervals=[]
    for idx in itertools.product(groups,repeat=len(groups)) if groups else []:
        intervals.append(sum(by_house[i] for i in idx)/sum(den[i] for i in idx))
    return dict(starts=n,**{key:counts[key] for key in ("both","jepa_only","turn_only","neither")},
                jepa=counts["both"]+counts["jepa_only"],turn=counts["both"]+counts["turn_only"],
                paired_delta_pp=round(100*(counts["jepa_only"]-counts["turn_only"])/n,2) if n else None,
                house_bootstrap_pp=[round(100*v,2) for v in np.quantile(intervals,[.025,.975])] if intervals else None)


def main():
    rows=sum([read(HERE/f"private_{h}.json") for h in range(5)],[])
    assert len(rows)==56 and len({(r["house"],r["index"]) for r in rows})==56
    costs={};scores={}
    for arm in ("jepa","turn"):
        ac=Counter(a for r in rows for a in r[arm]["actions"])
        assert sum(ac.values())==336
        if arm=="turn":assert ac[2]==336
        costs[arm]=dict(actions=sum(ac.values()),forward=ac[1],left=ac[2],right=ac[3],
                        bumps=sum(sum(r[arm]["bumps"]) for r in rows),
                        starts_with_translation=sum(1 in r[arm]["actions"] for r in rows),
                        outputs=dict(Counter(a for r in rows for a in r[arm]["reasons"])))
    for threshold in (103,369):
        scores[str(threshold)]={}
        for metric in ("joint","visible"):
            scores[str(threshold)][metric]={label:contrast(rows,threshold,metric,v)
                        for label,v in (("all",None),("initial_pass",True),("initial_fail",False))}
    near=contrast(rows,103,"position",None)
    sources=[HERE/"paired.py",HERE/"summarize.py",ROOT/"verify_pose_transfer_20261130c"/"worker.py",
             ROOT/"claim_control_20261130e"/"controlled_agent.py",ROOT/"report_reverify_20261130c"/"reverify_agent.py",
             ROOT/"verification_view_20261130c"/"private_verification.pt",ROOT/"claim_control_eval_20261130e"/"prediction_hash.json"]
    dist=[r["turn"]["samples"][0]["view_distance"] for r in rows]
    out=dict(start_count=len(rows),houses=5,replicated_historical_jepa_rows=len(rows),upper_decisions=0,
             common_approach_actions=sum(r["prior_steps"] for r in rows),budget=6,costs=costs,
             initial_view_distance_m=[min(dist),max(dist)],scores=scores,position_only=near,
             hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (HERE/"acceptance.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(dict(rows=len(rows),strict=scores["369"]["joint"],basic=scores["103"]["joint"],costs=costs)))


if __name__=="__main__":main()
