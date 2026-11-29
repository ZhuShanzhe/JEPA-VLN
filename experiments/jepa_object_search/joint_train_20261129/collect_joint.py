"""Reuse the frozen training-house obstruction replay, with paired position and heading alternatives."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"blocked_training_20261129"))
import collect_blocked as source
from layout_paths import path,turns


def alternatives(anchor,rng):
    plans=[turns(h) for h in (1,-1,2,-2,3,-3,4,-4,5,-5,6)]
    # Changing only terminal heading at a fixed endpoint isolates the value of facing the target.
    for bends in (0,1,2):
        routes=set()
        while len(routes)<5:
            h=int(rng.choice([-4,-3,-2,-1,1,2,3,4]))
            p=turns(h)+(1,)*int(rng.integers(1,6))
            for _ in range(bends):
                b=int(rng.choice([-3,-2,2,3]))
                p+=turns(b)+(1,)*int(rng.integers(1,5))
                h+=b
            if len(p)>15 or p in routes:continue
            routes.add(p)
            x,z=path(p)[-1]
            direct=round(math.atan2(x-anchor[0],anchor[2]-z)/(math.pi/6))
            for offset in (-1,0,1):
                plans.append(p+turns(direct+offset-h))
    assert len(plans)==56 and len(set(plans))==56
    return plans


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument("index",type=int)
    parser.add_argument("workers",type=int)
    args=parser.parse_args()
    cohorts=json.loads((source.ROOT/"new_view_20261129/view_design.json").read_text())["cohorts"]
    jobs=[(split,house) for split in ("train","val") for house in cohorts[split]]
    with patch.object(source,"HERE",HERE),patch.object(source,"proposals",alternatives):
        for split,house in jobs[args.index::args.workers]:
            source.collect(split,house)
