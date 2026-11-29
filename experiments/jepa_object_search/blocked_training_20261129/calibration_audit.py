"""Audit paired top-one observations versus the available alternatives for one fixed calibration set."""
from collections import Counter
import json
import numpy as np
import torch
from blocked_ranker import BlockedRanker, HERE, ORIGINAL
from train_blocked import ROOT, FrozenImageEncoder, prepare


def main():
    torch.set_num_threads(2)
    houses=json.loads((ROOT/"new_view_20261129/view_design.json").read_text())["cohorts"]["val"]
    (x,y,_),groups,_=prepare("val",houses,FrozenImageEncoder(ROOT))
    prior=BlockedRanker(ORIGINAL/"private_layout.pt")
    adapted=BlockedRanker()
    summary={}
    for name,allowed in (("full",np.ones(len(y),bool)),("admitted",((x[:,-8]==0)&(x[:,-7]==0)).numpy())):
        c=Counter()
        for key in np.unique(groups,axis=0):
            indices=np.flatnonzero((groups==key).all(1)&allowed)
            if not len(indices):
                c["no_admitted_routes"]+=1
                continue
            f=x[indices].numpy()
            cur,features=f[0,:-16],f[:,-16:]
            assert np.all(f[:,:-16]==cur)
            ranks=[m.score(cur,features) for m in [prior,adapted]]
            assert all(np.isfinite(r).all() for r in ranks)
            a,b=[indices[np.argmax(r)] for r in ranks]
            aa,bb=int(y[a,1]),int(y[b,1])
            c["groups"]+=1
            c["clear_prior"]+=aa
            c["clear_adapted"]+=bb
            c[f"clear_{aa}_to_{bb}"]+=1
            c["some_reachable"]+=int(y[indices,0].max())
            c["some_clear_reachable"]+=int(y[indices,1].max())
            c["both_clear_and_not_clear_choices"]+=int(y[indices,1].min()!=y[indices,1].max())
        summary[name]=dict(c)
    reference=json.loads((HERE/"training.json").read_text())
    for label,source in (("full","all"),("admitted","admitted")):
        assert summary[label]["clear_prior"]==reference["baseline"][source]["clear"]
        assert summary[label]["clear_adapted"]==reference["adapted"][source]["clear"]
    (HERE/"calibration_audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__=="__main__":
    main()
