"""Resume a verified horizontal route without reinterpreting unseen movement."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"persistent_revisit_20261201"))
from view_worker import features,frozen


class ResumedPrefix(frozen.DetourPrefix):
    def acknowledge(self,step,executed,pose,epoch,bumped=False):
        if self.pending is None and self.index==0 and self.reason is None:
            return True
        return super().acknowledge(step,executed,pose,epoch,bumped)


def query(worker,packet,meta):
    def current_features(*args):
        return features(*args,budget=meta["remaining"],recovery=bool(meta.get("recover")))
    frozen.features=current_features
    resume=meta.get("resume")
    if resume is not None:
        if not resume:
            return {"action":None,"reason":"observation_pose_reached"}
        worker.key=meta["token"]
        worker.epoch=meta["epoch"]
        worker.scale=float(packet["scale"])
        worker.origin=np.asarray(packet["map_pose"]).copy()
        worker.last_step=meta["step"]-1
        worker.finished=False
        worker.last=None
        worker.cursor=ResumedPrefix(resume,meta["remaining"])
    result=worker.query(packet,meta)
    if result.get("action") is not None:
        result={**result,"remaining_actions":list(worker.cursor.plan[worker.cursor.index+1:])}
    return result


if __name__=="__main__":
    worker=frozen.Worker()
    print("LIVE_READY",flush=True)
    for line in sys.stdin:
        job=json.loads(line)
        with np.load(job["path"]) as packet:
            result=query(worker,packet,job["meta"])
        print("LIVE_RESULT "+json.dumps(result),flush=True)
