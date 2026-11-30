"""Count repeated post-turn camera poses in the unchanged, static-scene recordings."""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def summarize(case):
    frames=json.loads((HERE.parent/f"most_remaining_20261130/private/{case}/details.json").read_text())["frames"]
    prior=defaultdict(list)
    counts=Counter()
    tolerance=math.cos(math.radians(.5))
    for i,frame in enumerate(frames):
        pos=tuple(np.round(frame["p"],5))
        q=np.asarray(frame["rot"],float)
        q/=np.linalg.norm(q)
        matches=[step for old,step in prior[pos] if abs(float(old@q))>=tolerance]
        if i and frames[i-1]["a"] in (2,3):
            counts["observed_after_turn"]+=1
            if matches:
                counts["returned_to_exact_camera_pose"]+=1
                if i-matches[-1]<=2:
                    counts["last_seen_within_two_steps"]+=1
        prior[pos].append((q,i))
    return {k:counts[k] for k in ("observed_after_turn","returned_to_exact_camera_pose","last_seen_within_two_steps")}


if __name__=="__main__":
    out={name:summarize(case) for case,name in [(1,"clock"),(14,"painting"),(21,"mirror")]}
    (HERE/"repeated_views.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)
