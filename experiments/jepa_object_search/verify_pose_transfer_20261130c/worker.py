"""A registered observation request may return one safe movement, never a report."""
import json
import math
import sys
import numpy as np
from scoring import HERE,ROOT,FrozenImageEncoder,features
from verification_ranker import VerificationRanker
sys.path[:0]=[str(ROOT/d) for d in ("detour_transfer_20261130","low_memory_20261129","most_live_revisit")]
from planner import DetourPrefix
from low_memory import LowMap
from layout_memory import OccupancyPatch


def relative(p,o,scale):
    dx,dy=(np.asarray(p[:2])-o[:2])*scale
    c,s=math.cos(o[2]),math.sin(o[2])
    return (s*dx-c*dy,c*dx+s*dy,math.remainder(p[2]-o[2],math.tau))


class Worker:
    def __init__(self):
        self.encoder=FrozenImageEncoder()
        self.ranker=VerificationRanker()
        self.key=None

    def query(self,p,m):
        step=m["step"];key=m["token"];scale=float(p["scale"]);epoch=m["epoch"];cur=p["map_pose"]
        restarted=self.key==key and (step<self.last_step or step>self.last_step+1)
        if self.key!=key or restarted or self.epoch!=epoch or not math.isclose(scale,self.scale,rel_tol=.02):
            self.key,self.epoch,self.scale=key,epoch,scale
            self.origin=cur.copy();self.cursor=None;self.finished=False;self.last=None
        self.last_step=step
        if self.last and self.last[0]==step:return self.last[1]
        if self.finished:return {"reason":"verification_move_finished"}
        pose=relative(cur,self.origin,scale)
        if self.cursor:
            if not self.cursor.acknowledge(step,m["previous"],pose,epoch,m["bump"]):
                self.finished=True
                return {"reason":"pose_or_feedback_changed"}
            if self.cursor.index==len(self.cursor.plan):
                self.finished=True
                return {"reason":"observation_pose_reached"}
        if self.cursor is None:
            l,t,r,b=map(int,m["ref_box"]);ref=p["ref_pose"]
            img=p["ref_rgb"];crop=img[t:b,l:r]
            if not crop.size or not math.isclose(float(p["ref_scale"]),scale,rel_tol=.02):
                return {"reason":"reference_unavailable"}
            z0=p["ref_depth"][max(0,(t+b)//2-1):(t+b)//2+2,max(0,(l+r)//2-1):(l+r)//2+2]
            valid=z0[np.isfinite(z0)&(z0>.05)]
            if "ref_anchor_xyz" in p:
                anchor=np.asarray(p["ref_anchor_xyz"],float).copy()
            elif len(valid):
                z=float(np.median(valid));anchor=np.array([((l+r)/2-96)*z/96,(96-(t+b)/2)*z/96,z])
            else:return {"reason":"no_metric_source"}
            if anchor.shape!=(3,) or not np.isfinite(anchor).all() or not .05<anchor[2]<10:return {"reason":"invalid_source_geometry"}
            box=np.array([(l+r)/384,(t+b)/384,(r-l)/192,(b-t)/192,anchor[2]])
            x,z,h=relative(ref,cur,scale)
            rx,rz=anchor[[0,2]]
            anchor[[0,2]]=[x+math.cos(h)*rx-math.sin(h)*rz,z+math.sin(h)*rx+math.cos(h)*rz]
            current,f,plans,allow=features(p["rgb"],crop,box,anchor,p["cells"],self.encoder)
            ids=np.flatnonzero(allow & np.array([len(a)<=m["remaining"] for a in plans]))
            if not len(ids):return {"reason":"no_admitted_observation_pose"}
            s=np.asarray(self.ranker.score(current,f[ids])["utility"]).ravel()
            if s.shape!=ids.shape or not np.isfinite(s).all():raise ValueError("invalid verification utility")
            self.cursor=DetourPrefix(plans[ids[np.argmax(s)]],m["remaining"])
        # The current grid reflects registered low-obstacle memory. Supplement it with
        # an explicit footprint veto from the latest estimated depth in the camera frame.
        from low_memory import SWEEP
        patch=OccupancyPatch(0.,0.,"v",0,step);patch.cells[:]=p["cells"]
        low=LowMap();low.observe(p["depth"],(0.,0.,0.),step=step)
        class Clearance:
            def sweep(self,*args):
                floor=patch.query(SWEEP[:,0],SWEEP[:,1]);v=low.sweep(0.,0.,0.)["state"]
                clear=np.all(floor==1) and v!="blocked"
                return {"state":"clear" if clear else "unknown"}
        action=self.cursor.next_action(step,m["remaining"],pose,Clearance(),epoch)
        if action is None:self.finished=True
        reply={"action":action,"reason":"verify_pose" if action else "no_safe_next_step"}
        self.last=(step,reply)
        return reply


if __name__=="__main__":
    worker=Worker()
    print("LIVE_READY",flush=True)
    for line in sys.stdin:
        req=json.loads(line)
        with np.load(req["path"]) as p:out=worker.query(p,req["meta"])
        print("LIVE_RESULT "+json.dumps(out),flush=True)
