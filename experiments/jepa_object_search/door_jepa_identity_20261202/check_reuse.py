"""Verify the runtime inference pipe on the actual hard white-door views."""
import json
import math
from pathlib import Path
import sys

import numpy as np

from reuse_matcher import FrozenDoorMatcher,nominate


def heading(row):
    z=np.asarray(row["c2w"])[:3,2]
    return math.degrees(math.atan2(z[2],z[0]))


def run(data):
    assert nominate([.92,.90],.83) is None
    assert nominate([.91,.72],.83)==0
    assert nominate([.91,.72],.83,veto=(0,)) is None
    assert nominate([.91,float("nan")],.83) is None
    panel=[r for r in json.loads((data/"panel.json").read_text()) if r["source"]=="logged_mask_box"]
    pairs=[]
    done=set()
    for left in panel:
        for right in panel:
            if left["step"]!=164 or right["step"]!=174 or left["physical_id"]!=right["physical_id"]:
                continue
            a=(data/left["image"]).read_bytes()
            b=(data/right["image"]).read_bytes()
            key=(a,b,tuple(left["box"]),tuple(right["box"]))
            if key not in done:
                pairs.append((left,right,a,b))
                done.add(key)
    assert pairs
    matcher=FrozenDoorMatcher()
    values=[]
    try:
        for left,right,a,b in pairs:
            result=matcher.compare(a,left["box"],b,[right["box"]],math.remainder(heading(right)-heading(left),360.))
            values.append(dict(score=round(result["scores"][0],6),threshold=round(result["threshold"],6),
                               nominated=result["nomination"]==0))
    finally:
        matcher.close()
    print(json.dumps(dict(action_numbers=[165,175],pairs=len(values),nominations=sum(r["nominated"] for r in values),
                          details=values,api_requests=0)))


if __name__=="__main__":
    run(Path(sys.argv[1]))
