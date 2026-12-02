"""Use the existing inference worker to nominate a door for further verification."""
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"jepa_reid_v20/adapter"))
from model_worker import MatcherProcess
from regions import crop_evidence


def nominate(scores,threshold,veto=(),margin=.05):
    """Separate an appearance nomination from an instance merge or report."""
    values=np.asarray(scores,float)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all():
        return None
    allowed=sorted((i for i in range(len(values)) if i not in veto),key=lambda i:-values[i])
    if not allowed or values[allowed[0]]<threshold:
        return None
    if len(allowed)>1 and values[allowed[0]]-values[allowed[1]]<margin:
        return None
    return allowed[0]


class FrozenDoorMatcher:
    def __init__(self):
        self.worker=MatcherProcess(ROOT.parent/"jepa_instance_bench_20261016/policy_env/bin/python",ROOT,
                                  ROOT/"jepa_reid_v20/model/jepa.pt","cpu")

    def close(self):
        self.worker.close()

    def compare(self,old_jpeg,old_box,new_jpeg,boxes,delta_degrees,veto=()):
        old=crop_evidence(old_jpeg,old_box)
        live=[crop_evidence(new_jpeg,b) for b in boxes]
        if old is None or not live or any(v is None for v in live) or not math.isfinite(delta_degrees):
            return dict(nomination=None,unavailable=True)
        outputs=[self.worker.compare(old,candidate,delta_degrees) for candidate in live]
        threshold=outputs[0]["threshold"]
        scores=[result["score"] for result in outputs]
        return dict(nomination=nominate(scores,threshold,veto=veto),scores=scores,threshold=threshold)
