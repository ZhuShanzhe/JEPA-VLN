"""Use the frozen selector and weights with a host-verified route suffix."""
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"most_live_revisit"))
from live_worker import Selector


class ResumeSelector(Selector):
    def process(self,packet,meta):
        if self.token==meta["segment"]:
            if meta.get("discard_waypoint"):
                self.plan=[]
                self.commit=None
            elif meta.get("resume_actions") is not None:
                if self.commit is None:raise ValueError("Host tried to resume an unknown waypoint")
                self.plan=list(meta["resume_actions"])
        reply=super().process(packet,meta)
        if reply.get("action") is not None:
            (x,z),h=self.commit
            ox,oy,oh,scale=self.origin
            goal=(ox+(math.sin(oh)*x+math.cos(oh)*z)/scale,
                  oy+(-math.cos(oh)*x+math.sin(oh)*z)/scale,math.remainder(oh+h,math.tau))
            reply.update(remaining_actions=list(map(int,self.plan)),goal_map=list(map(float,goal)),
                         deadline=int(self.deadline))
        return reply


if __name__=="__main__":
    import torch
    torch.set_num_threads(1)
    selector=ResumeSelector()
    print("LIVE_READY",flush=True)
    for line in sys.stdin:
        request=json.loads(line)
        with np.load(request["path"],allow_pickle=False) as packet:
            reply=selector.process(packet,request["meta"])
        print("LIVE_RESULT "+json.dumps(reply),flush=True)
