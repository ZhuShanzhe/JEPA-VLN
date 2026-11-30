"""Post-freeze action-cap sensitivity with common candidate sets; no parameters are updated."""
from collections import defaultdict
from fit import HERE,ROOT,load
from detour_ranker import DetourRanker
import sys
import numpy as np
import json
import os
import torch
sys.path.insert(0,str(ROOT/"joint_train_20261129"))
from joint_ranker import JointRanker


if __name__=="__main__":
    os.umask(0o077);torch.set_num_threads(2)
    (x,xc,y,_,info,meta),ids=load("blind")
    methods={a:DetourRanker(HERE/f"private_{a}.pt") for a in ("direct","detour")}
    prior=JointRanker();result=defaultdict(lambda:defaultdict(int))
    for i in range(len(ids)):
        f=x[i,:,56:].numpy();A=info[i,:,1].numpy();known=(f[:,8]==0)&(f[:,9]==0)
        for mode,X,ci in (("track",x[i].numpy(),2),("explore",xc[i].numpy(),3)):
            c=X[0,:56];feat=X[:,56:]
            scores={n:m.score(c,feat,mode) for n,m in methods.items()}
            scores["previous"]=prior.score(c,feat[:,:24])
            for cap in (8,16,24,28):
                key=f"{mode}_{cap}";sel=np.flatnonzero(known&(A<=cap))
                result[key]["groups"]+=1
                result[key]["achievable"]+=int((y[i,sel,ci]*y[i,sel,0]).bool().any())
                for name,s in scores.items():
                    j=sel[np.argmax(s[sel])]
                    result[key][name]+=bool(y[i,j,0] and y[i,j,ci])
    (HERE/"budget_sensitivity.json").write_text(json.dumps(result,indent=2)+"\n")
