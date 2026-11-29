"""Log only post-ranking admitted candidates on seven prespecified episodes during an exact decision replay."""
import argparse
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

from joint_panel import HERE, ROOT, ROUTE, TRAIN, physics, tasks, read, write


def capture(suite,i):
    import torch
    torch.set_num_threads(1)
    house,items=tasks(suite,i)
    ids=read(HERE/"private/prespecified.json")
    cases=[item for item in items if str(Path(suite)/house/item[0]) in ids]
    if not cases: return
    replaydir=HERE/"private/capture"
    replaydir.mkdir(parents=True, exist_ok=True)
    copy = replaydir / ("freeze-" + str(os.getpid()) + ".tmp")
    shutil.copyfile(HERE/"joint_freeze.json", copy)
    os.replace(copy,replaydir/"joint_freeze.json")
    sys.path[:0]=[str(ROUTE),str(TRAIN),str(ROOT/"scope_decisions_20261129")]
    from replay import return_tap
    from blocked_inspection import load_blocked_inspection
    actor=load_blocked_inspection()
    import joint_waypoint as w
    rec={name:[] for name,_,_ in cases}

    def capture_pool(d):
        frame=d["history"][-1]
        name=frame["episode"].rsplit("/",1)[-1]
        if "idx" not in d or "accepted" not in d:
            return
        options=d["options"]
        admitted=[options[d["order"][j]] for j in d["accepted"]]
        picked=options[d["idx"]]
        plans=[list(o.actions) for o in admitted]
        assert list(picked.actions) in plans
        rec[name].append(dict(step=int(frame["frame_id"]),left=d["remaining"], plans=plans,
                              chosen=plans.index(list(picked.actions)), families=[o.family for o in admitted],
                              end=[list(map(float,o.end)) for o in admitted],yaw=[float(o.yaw) for o in admitted]))

    tapped=return_tap(w.choose,capture_pool)
    with patch.object(w,"choose",tapped),patch.object(physics,"HERE",replaydir),patch.object(
          physics,"tasks",return_value=(house,cases)),patch.object(physics,"load_trained",return_value=actor):
        physics.run("joint",suite,i)
    for n,src,budget in cases:
        rel=Path("private/joint")/suite/house/n
        a,b=HERE/rel,replaydir/rel
        assert read(a/"score.json")==read(b/"score.json")
        assert read(a/"trace.json")==read(b/"trace.json")
        dest=b/"decisions.json"
        if not dest.exists():write(dest,rec[n])
        assert len(read(dest))==read(a/"score.json")["low"].get("recovery_waypoints",0)


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("suite"); p.add_argument("index",type=int)
    a=p.parse_args()
    capture(a.suite,a.index)
