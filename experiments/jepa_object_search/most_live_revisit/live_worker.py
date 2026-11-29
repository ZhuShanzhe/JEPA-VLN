"""CPU-only frozen JEPA scorer. The transport carries original allowed observation evidence only."""
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch as substitute

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/d) for d in ("revisit_pose_20261129","joint_pose_20261129","joint_train_20261129")]
from blocked_inspection import load_blocked_inspection
from low_inspection import LowMap
from layout_memory import OccupancyPatch,DX,DZ


class MapClearance:
    """The native metric occupancy grid is observed geometry. Retain all measured low vetoes."""
    def __init__(self,low,patch):
        self.low=low
        self.patch=patch

    def query(self,x,z):
        return self.low.query(x,z)

    def attempted(self,key):
        return False

    def sweep(self,x,z,h):
        from low_memory import SWEEP
        state=self.low.sweep(x,z,h)
        lateral,fw=SWEEP.T
        gx=x+math.cos(h)*lateral-math.sin(h)*fw
        gz=z+math.sin(h)*lateral+math.cos(h)*fw
        cells=self.patch.query(gx,gz)
        if np.any(cells==2):state["state"]="blocked"
        elif state["state"]=="unknown" and np.all(cells==1):state["state"]="clear"
        return state


class Selector:
    def __init__(self):
        self.actor=load_blocked_inspection()
        import joint_waypoint
        assert Path(joint_waypoint.__file__).parent==ROOT/"revisit_pose_20261129"
        self.policy=joint_waypoint
        self.choose=joint_waypoint.choose
        self.token=None

    def process(self,packet,meta):
        from observation_actor import box_anchor
        from prior_cues_score import visual_input
        token=meta["segment"]
        if self.token!=token:
            self.token=token
            self.low=LowMap()
            self.history=[]
            self.context=None
            self.plan=[]
            self.deadline=None
            self.origin=None
            self.excluded=[]
            self.commit=None
            self.triggered=False
        step=int(meta["step"])
        # map positions are in native SLAM units. Source-relative axes are right and forward.
        mx,my,myaw=packet["map_pose"]
        scale=float(packet["scale"])
        if self.origin is None:
            if "ref_rgb" in packet:
                ref_pose=packet["ref_pose"]
                self.origin=np.r_[ref_pose,float(packet["ref_scale"])]
                self.source={"rgb":packet["ref_rgb"],"depth":packet["ref_depth"]}
                self.box=meta["ref_box"]
            else:
                self.origin=np.array([mx,my,myaw,scale])
                self.source={"rgb":packet["rgb"],"depth":packet["depth"]}
                self.box=meta.get("box")
            self.registered_anchor=None
            if self.box is not None and box_anchor(self.box,self.source["depth"]) is None:
                key="ref_anchor_xyz" if "ref_rgb" in packet else "anchor_xyz"
                if key in packet:
                    anchor=np.asarray(packet[key],float)
                    l,t,r,b=self.box
                    if anchor.shape==(3,) and np.isfinite(anchor).all() and .05<anchor[2]<10.:
                        u=96+96*anchor[0]/anchor[2]
                        v=96-96*anchor[1]/anchor[2]
                        if l<=u<r and t<=v<b:
                            self.registered_anchor=(anchor,[u/192,v/192,(r-l)/192,(b-t)/192,anchor[2]])
            if self.box is None or (self.registered_anchor is None and box_anchor(self.box,self.source["depth"]) is None):
                self.token=None
                return dict(reason="no_source_box_depth")
        ox,oy,oh,oscale=self.origin
        if abs(scale/oscale-1)>.02:
            self.token=None
            return dict(reason="scale_changed")
        native=(np.array([mx,my])-self.origin[:2])*scale
        x=math.sin(oh)*native[0]-math.cos(oh)*native[1]
        z=math.cos(oh)*native[0]+math.sin(oh)*native[1]
        h=math.remainder(myaw-oh,math.tau)
        frame=dict(x=x,z=z,yaw=h,episode=token,floor=0,frame_id=step,
                   bump=meta["bump"],rgb=packet["rgb"],depth=packet["depth"])
        if self.history:
            prev=self.history[-1]
            if step<=prev["frame_id"] or math.hypot(prev["x"]-x,prev["z"]-z)>.30*(step-prev["frame_id"])+.15:
                self.token=None
                return dict(reason="nonconsecutive_metric_origin")
        patch=OccupancyPatch(x,z,token,0,step)
        # The native bridge sends a snapshot centred and aligned at the CURRENT camera.
        # Re-express it in the fixed source coordinate frame used by recurrent route scoring.
        at_camera=OccupancyPatch(0.,0.,token,0,step)
        at_camera.cells[:]=packet["cells"]
        dx,dz=DX+patch.cx-x,DZ+patch.cz-z
        patch.cells[:]=at_camera.query(dx*math.cos(h)+dz*math.sin(h), -dx*math.sin(h)+dz*math.cos(h))
        frame["layout_patch"]=patch
        self.low.observe(frame["depth"],(x,z,h),step=step)
        clearance=MapClearance(self.low,patch)
        self.history.append(frame)
        state=clearance.sweep(x,z,h)["state"]
        trigger=meta["bump"] or meta["stuck"] or (meta["native_action"]==1 and state=="blocked")
        if trigger and self.deadline is None:
            self.deadline=step+min(22,meta["available"])
        if self.deadline is None:
            return dict(reason="tracking_unobstructed",clearance=state)
        remaining=min(self.deadline-step,int(meta["available"]))
        if remaining<1:
            return dict(reason="local_budget_spent")
        if meta["bump"] or (self.plan and self.plan[0]==1 and state!="clear"):
            self.plan=[]
            self.commit=None
        if not self.plan:
            if self.commit is not None:
                self.excluded.append(self.commit)
                self.commit=None
                self.deadline=None
                return dict(reason="completed_waypoint_return_native")
            if self.context is None:
                l,t,r,b=self.box
                rgb=self.source["rgb"]
                self.context=self.actor.encoder.encode([visual_input(rgb),visual_input(rgb[t:b,l:r])]).ravel()
            args=(self.actor.reroute,self.context,self.box,self.source["depth"],self.history,
                  remaining,clearance,{},self.excluded,self.actor.ranker)
            if self.registered_anchor is None:
                dec=self.choose(*args)
            else:
                # The frozen chooser has one source-anchor injection point. Bind it only
                # within this synchronous call in the isolated, single-request worker.
                with substitute.object(self.policy,"box_anchor",new=lambda *unused:self.registered_anchor):
                    dec=self.choose(*args)
            if dec["kind"]!="waypoint":
                return dict(reason="no_admitted_waypoint",candidates=dec["candidates"])
            self.plan=list(dec["actions"])
            self.commit=(dec["goal"],dec["yaw"])
            self.family=dec["family"]
            self.pool=dec["candidates"]
            newly_selected=True
        else:
            newly_selected=False
        next_action=int(self.plan[0])
        if next_action==1 and state!="clear":
            self.plan=[]
            self.commit=None
            return dict(reason="current_clearance_"+state,candidates=self.pool,scored=True)
        self.plan.pop(0)
        return dict(reason="scored_waypoint" if newly_selected else "continuing_waypoint",
                    action=next_action,family=self.family,candidates=self.pool,scored=newly_selected,
                    remaining=len(self.plan),clearance=state,source_geometry=
                    "registered_3d" if self.registered_anchor is not None else "centre_depth")


if __name__=="__main__":
    import torch
    torch.set_num_threads(1)
    selector=Selector()
    print("LIVE_READY",flush=True)
    for line in sys.stdin:
        request=json.loads(line)
        with np.load(request["path"],allow_pickle=False) as f:
            reply=selector.process(f,request["meta"])
        print("LIVE_RESULT "+json.dumps(reply),flush=True)
