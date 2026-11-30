"""Recompute chosen-candidate labels from the physical route log and exercise the runtime adapter."""
import collections
import json
import os
import numpy as np
import torch
from detour_ranker import DetourRanker,HERE,ROOT
from fit import sha


def main():
    os.umask(0o077);torch.set_num_threads(2)
    packs=json.loads((HERE/"training.json").read_text());scores=json.loads((HERE/"heldout.json").read_text())
    expected=json.loads((HERE/"private_inputs_decisions.json").read_text())
    all_sets=json.loads((ROOT/"new_view_20261129/view_design.json").read_text())["cohorts"]
    train=set(h.split("_")[0] for h in all_sets["train"]);hold=set(h.split("_")[0] for h in all_sets["blind"])
    assert len(train)==12 and len(hold)==3 and not train&hold
    ranker=DetourRanker()
    for arm,p in packs["arms"].items():assert sha(HERE/f"private_{arm}.pt")==p["sha256"]
    records=collections.Counter();rounded=collections.Counter();source_by_house={};evidence=collections.Counter()
    for h in all_sets["blind"]:
        folder=HERE/"private_data"/("blind_"+h)
        ds=json.loads((folder/"index.json").read_text())
        with np.load(HERE/"private_encoded"/("blind_"+h+".npz")) as encoded:
            for g in ds:
                rows=g["rows"];i=g["group"];ii=encoded["info"][:,0]==i
                selected,=[r["selected"] for r in expected if r["house"]==h and r["source_key"]==i]
                assert len(rows)==71 and len(set(tuple(r["actions"]) for r in rows))==71
                for j,r in enumerate(rows):
                    assert r["cost"]<=len(r["actions"])<=28
                    assert not r["first"] or r["first"]<=r["cost"] and r["peak_pixels"]>=10
                    assert not r["clear"] or r["first"]<=r["clear"]<=r["cost"] and r["peak_pixels"]>=369
                    assert bool(r["novel"])==(r["surface_gain"]>=12)
                    assert r["kind"]!="turn" or not r["novel"]
                    assert all(1<=a<=3 for a in r["actions"])
                    exp=[r["reached"],r["first"]>0,r["clear"]>0,r["novel"]>0,r["cost"]/28]
                    assert np.allclose(encoded["Y"][ii][j],exp)
                for mode,key,event in (("track","X","clear"),("explore","XC","novel")):
                    x=encoded[key][ii];c=x[0,:56];f=x[:,56:];ok=np.where((f[:,8]==0)&(f[:,9]==0))[0]
                    assert len(ok) and np.allclose(x[:,:56],c)
                    if mode=="explore":assert np.array_equal(c[24:],np.zeros(32))
                    p=ranker.score(c,f,mode)
                    assert np.allclose(p,ranker.score(c,f))
                    assert all(np.all(np.isfinite(v)) and np.all(v>=0) and np.all(v<=1) for v in ranker.predict(c,f,mode).values())
                    j=int(ok[np.argmax(p[ok])]);assert j==selected["known_free_"+mode]["detour"]
                    evidence[mode+"_groups"]+=1
                    all_pos=[j for j in ok if rows[j]["reached"] and rows[j][event]]
                    if not all_pos:evidence[mode+"_no_eligible_success"]+=1
                    elif not (rows[j]["reached"] and rows[j][event]):
                        evidence[mode+("_wrong_pick_collision" if not rows[j]["reached"] else "_wrong_pick_no_evidence")]+=1
                    for arm,k in selected["known_free_"+mode].items():
                        records[mode+"/"+arm]+=bool(rows[k]["reached"] and rows[k][event])
                    p=ranker.score(c,f[:,:24],mode);j=int(ok[np.argmax(p[ok])])
                    rounded[mode]+=bool(rows[j]["reached"] and rows[j][event])
    for key,n in records.items():
        mode,arm=key.split("/")
        assert scores["metrics"][f"known_free/{mode}/all/{arm}"]["achieved"]==n
    rec=dict(shared_groups=len(expected),verified_raw_candidate_rows=len(expected)*71,
          verified_same_candidate_budget_and_order=True,train_test_house_family_overlap=0,pure_turn_novel_labels=0,
          legacy_24_feature_mode=dict(rounded),known_free_errors=dict(evidence),recounted=dict(records))
    (HERE/"audit.json").write_text(json.dumps(rec,indent=2)+"\n")
    print(rec)

if __name__=="__main__":main()
