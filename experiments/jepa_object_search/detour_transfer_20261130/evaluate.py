"""Compare frozen model choices to previously collected terminal measurements, on identical menus."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/"joint_train_20261129"),str(ROOT/"detour_jepa_20261130")]
from joint_ranker import JointRanker
from detour_ranker import DetourRanker
from routes import choices
from planner import candidate_mask


def main():
    torch.set_num_threads(1)
    names,plans=zip(*choices())
    old=JointRanker()
    new=DetourRanker()
    direct=DetourRanker(ROOT/"detour_jepa_20261130/private_direct.pt")
    data=[]
    for index in range(6):
        directory=HERE/"private"/str(index)
        with np.load(directory/"inputs.npz") as inputs, np.load(directory/"routes.npz") as truth:
            selected=[]
            for x,f,allowed,y in zip(inputs["current"],inputs["features"],inputs["admitted"],truth["result"]):
                assert x.shape==(56,) and f.shape==(13,32) and not x[24:].any()
                scores=dict(old=old.score(x,f[:,:24]),jepa=new.score(x,f,mode="explore"),
                            direct=direct.score(x,f,mode="explore"),shortest=-np.array([len(p) for p in plans]))
                assert all(np.isfinite(s).all() for s in scores.values())
                # A provisional route beginning with a turn may request a fresh view,
                # but can never authorize a forward on unseen floor.
                stage=candidate_mask(f,allowed,choices(),True)
                subset=np.flatnonzero(stage)
                selected.append({name:int(subset[np.argmax(values[subset])]) if len(subset) else -1
                                 for name,values in scores.items()})
                for cohort,mask in (("all_proposals",np.ones_like(allowed)),("observed_first_segment",allowed)):
                    ids=np.flatnonzero(mask)
                    if not len(ids):continue
                    for method,values in scores.items():
                        i=int(ids[np.argmax(values[ids])])
                        data.append((index,cohort,method,i,*y[i]))
            (directory/"queued.json").write_text(json.dumps(selected))
    result={}
    for cohort in ("all_proposals","observed_first_segment"):
        metrics={}
        pairs={}
        for method in ("old","direct","jepa","shortest"):
            rows=[r for r in data if r[1:3]==(cohort,method)]
            hits=np.asarray([r[4]>0 and r[5]>=.05 for r in rows])
            pairs[method]=hits
            metrics[method]=dict(origins=len(rows),reached=int(sum(r[4] for r in rows)),visible_new=int(hits.sum()),
                    selected_bend=sum("bend" in names[r[3]] for r in rows),
                    mean_new_fraction=round(float(np.mean([r[5] for r in rows])),4),
                    mean_actions=round(float(np.mean([r[6] for r in rows])),3),
                    reached_and_new_by_room=[int(sum(hit for hit,r in zip(hits,rows) if r[0]==k)) for k in range(6)])
        for ref in ("old","direct"):
            baseline=pairs[ref];updated=pairs["jepa"]
            metrics["jepa_vs_"+ref]={"gained":int(sum(updated&~baseline)),"lost":int(sum(baseline&~updated))}
        result[cohort]=metrics
    (HERE/"transfer.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)

if __name__=="__main__":
    main()
