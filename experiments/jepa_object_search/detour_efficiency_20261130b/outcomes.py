"""Distinguish a stopped route that already showed evidence from one with no evidence."""
from collections import Counter,defaultdict
import json
import os
import numpy as np
import torch
from audit import HERE,ROOT,EXPT,DetourRanker,JointRanker,load

if __name__=="__main__":
    os.umask(0o077);torch.set_num_threads(1)
    (x,xc,Y,Z,info,meta),groups=load("blind")
    head={s:DetourRanker(EXPT/f"private_{s}.pt") for s in ("detour","direct")};prev=JointRanker()
    out=defaultdict(Counter);old=json.loads((HERE/"efficiency.json").read_text())
    for i in range(len(groups)):
        reach=Y[i,:,0].numpy().astype(bool);inf=info[i].numpy();acts=inf[:,1]
        ok=np.flatnonzero((x[i,:,64].numpy()==0)&(x[i,:,65].numpy()==0))
        for mode,X,events in (("track",x[i].numpy(),("first","clear")),("explore",xc[i].numpy(),("novel",))):
            f=X[:,56:];c=X[0,:56];s={n:m.score(c,f,mode) for n,m in head.items()}
            s.update(previous=prev.score(c,f[:,:24]),shortest_move=-acts.astype(float)-1000*(inf[:,2]==0))
            for event in events:
                seen=inf[:,{"first":4,"clear":5,"novel":6}[event]]>0
                for n,values in s.items():
                    ranked=ok[np.argsort(-values[ok],kind="stable")]
                    for k in (1,3,5,10):
                        choices=ranked[:k];gone=ranked[k:];c0=out[f"{mode}/{event}/{n}/{k}"]
                        c0.update(dict(kept=len(choices),reached_with_event=int((reach[choices]&seen[choices]).sum()),
                            reached_no_event=int((reach[choices]&~seen[choices]).sum()),stopped_with_event=int((~reach[choices]&seen[choices]).sum()),
                            stopped_no_event=int((~reach[choices]&~seen[choices]).sum()),
                            groups_seeing_event=int(seen[choices].any()),missed_event_routes=int(seen[gone].sum()),
                            discarded_no_event_routes=int((~seen[gone]).sum())))
    for n,c in out.items():
        assert c["kept"]==sum(c[k] for k in ("reached_with_event","reached_no_event","stopped_with_event","stopped_no_event"))
        mode,event,a,k=n.split("/")
        if event!="first":
            assert c["reached_with_event"]==old["modes"][mode][a]["shortlists"][k]["retained_useful"]
    (HERE/"outcomes.json").write_text(json.dumps(out,indent=2)+"\n")
