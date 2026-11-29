"""Offline area witnesses on candidate sequences after map checks, score shortlist and prefix checks."""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys

from joint_panel import HERE,ROOT,tasks,read,write
sys.path.insert(0,str(ROOT/"scope_decisions_20261129"))
from check_pool import Trial, simulator, inventory, ASSETS, np


def check(suite,i):
    house,items=tasks(suite,i)
    ids=read(HERE/"private/prespecified.json")
    cases=[item for item in items if str(Path(suite)/house/item[0]) in ids]
    if not cases: return
    sim=simulator(house)
    try:
        inventory(sim,ASSETS)
        for n,src,b in cases:
            rel=Path("private/joint")/suite/house/n
            dest=HERE/"private/capture"/rel
            nodes=read(dest/"decisions.json")
            trace=read(HERE/rel/"trace.json")
            with np.load(src) as origin:
                tr=Trial(sim,origin["position"].copy(),float(origin["yaw"]))
                oid=int(origin["oid"])
            rows=[]
            for d in nodes:
                t=d["step"]
                assert d["left"]==b-t and trace["pitch_deg"][t]==0
                mem,start=tr.prefix(trace["actions"][:t+1],trace["bumps"][:t+1])
                labels=[tr.route(p,start,mem,t,b-t,oid) for p in d["plans"]]
                j=d["chosen"]
                changed_heading=any(k!=j and s=="reached_clear" and np.linalg.norm(np.subtract(
                    d["end"][j],d["end"][k]))<.08 and np.cos(d["yaw"][j]-d["yaw"][k])<.97
                    for k,(s,seen) in enumerate(labels))
                rows.append(dict(chosen=labels[j][1],family=d["families"][j],
                                 total=len(labels), any=any(seen for status,seen in labels),
                                 endpoint_chosen=labels[j][0]=="reached_clear",
                                 endpoint_any=any(s=="reached_clear" for s,_ in labels),
                                 same_xy_other_heading_clear=changed_heading,
                                 visible_families=sorted({f for f,(_,seen) in zip(d["families"],labels) if seen})))
            write(dest/"pools.json",rows)
    finally:
        sim.close()


def summary():
    ids=read(HERE/"private/prespecified.json")
    groups=Counter()
    opportunities=Counter()
    by_type={s:Counter() for s in set(ids.values())}
    for key,kind in ids.items():
        rel=Path("private/joint")/key
        real=read(HERE/rel/"score.json")
        rows=read(HERE/"private/capture"/rel/"pools.json")
        coverage="chosen" if any(r["chosen"] for r in rows) else ("alternate" if any(r["any"] for r in rows) else "no_witness")
        label=coverage+"/"+real["outcome"]+("/seen" if real["ever_clear_level"] else "/unseen")
        by_type[kind][label]+=1;groups[label]+=1
        opportunities["groups_with_any_clear_endpoint"]+=any(n["endpoint_any"] for n in rows)
        opportunities["groups_choosing_any_clear_endpoint"]+=any(n["endpoint_chosen"] for n in rows)
        opportunities["groups_with_clear_other_heading_at_one_selected_position"]+=any(
            n["same_xy_other_heading_clear"] and not n["endpoint_chosen"] for n in rows)
    assert sum(groups.values())==7
    write(HERE/"seven_mechanisms.json",dict(groups=groups,by_original_cause=by_type,endpoint_opportunities=opportunities,
          protocol="Seven prespecified unsuccessful cases. Every admitted candidate at every selected recovery decision "
          "was physically played from the recorded pose and accumulated low map, including mandatory camera costs. "
          "Area counts use a same-instance horizontal frame >=369 pixels along the sequence after a primitive. "
          "The online policy may veto or replan before reaching that state. A negative candidate pool is not a proof of impossibility."))


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("--suite");p.add_argument("--index",type=int)
    a=p.parse_args()
    if a.suite: check(a.suite,a.index)
    else: summary()
