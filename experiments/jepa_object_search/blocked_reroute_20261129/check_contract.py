"""Check post-obstruction waypoint selection and paid actions on a deterministic local host."""
import json
import math
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np

from blocked_inspection import load_blocked_inspection
from low_inspection import LowInspection
from check_action_contract import Rig, Head, First
from layout_memory import OccupancyPatch


class NearChair:
    def query(self,x,z):
        x,z=np.broadcast_arrays(x,z)
        return np.where((np.abs(x)<.11)&(np.abs(z-.28)<.12),2,1).astype(np.uint8)
    def sweep(self,x,z,h):
        nx,nz=x-.25*math.sin(h),z+.25*math.cos(h)
        near=self.query(nx,nz)==2
        return {"state":"blocked" if near else "clear","key":(round(nx,2),round(nz,2),round(h,2))}
    def attempted(self,key): return False


class Room(Rig):
    def __init__(self):
        super().__init__()
        self.low = NearChair()
    def frame(self):
        fr=super().frame()
        fr["depth"][87:105,85:107]=2.2
        fr["low_map"]=self.low
        fr["episode"]="test-local"
        fr["frame_id"]=len(self.actions)
        fr["floor"]=0
        mapped=OccupancyPatch(self.x,self.z,"test-local",0,len(self.actions))
        mapped.cells.fill(1)
        fr["layout_patch"]=mapped
        return fr


def main():
    from threadpoolctl import threadpool_limits
    import torch
    torch.set_num_threads(1)
    actor=load_blocked_inspection()
    from new_waypoint import choose,intervening_surface
    actor.initial = First([1,1,1,1])
    actor.verifier = Head
    box=[85,87,107,105]
    rig=Room()
    tested=[]
    def trace(*params):
        chosen=choose(*params)
        if chosen["kind"]=="waypoint":
            point=chosen["goal"]
            assert np.linalg.norm(point-np.array([0.,1.])) >= .23
            target=np.array([0.,2.2])
            turn=chosen["yaw"]-math.atan2(point[0]-target[0],target[1]-point[1])
            assert math.cos(turn)>=math.cos(math.radians(15.01))
            tested.append(len(chosen["actions"]))
        return chosen
    with threadpool_limits(limits=1), tempfile.TemporaryDirectory() as tmp:
        with patch("new_waypoint.choose",side_effect=trace):
            out=actor.run(rig.frame(),box,4,18,rig.act,tmp)
        assert out["low_counts"]["first_recovery_step"]==2
        assert out["actions_used"]==len(rig.actions)<=18 and tested
        assert out["low_counts"].get("recovery_forwards",0)>0
        assert out["low_counts"].get("recovery_reached",0)>0
        # In an open area the new controller must exactly preserve the prior action sequence.
        old=LowInspection(actor,"cached_pitch")
        a,b=Room(),Room()
        a.low.query=lambda x,z:np.ones_like(np.broadcast_arrays(x,z)[0],np.uint8)
        b.low.query=a.low.query
        actor.initial=First([1,1,1,1])
        first=old.run(a.frame(),box,4,6,a.act,tmp)
        second=actor.run(b.frame(),box,4,6,b.act,tmp)
        assert a.actions==b.actions and first["status"]==second["status"]
    eye=np.array([0.,0.]); target=np.array([0.,0.,2.])
    assert intervening_surface(eye,target,{(0,0,8)})
    assert not intervening_surface(eye,target,{(0,-8,8)})
    assert not intervening_surface(eye,target,{(0,0,16)})
    report={"initial_block_detected_after":out["low_counts"]["first_recovery_step"],
            "new_viewpoints_selected":len(tested),"new_views_physically_reached":out["low_counts"]["recovery_reached"],
            "charged_actions":len(rig.actions),"action_cap":18,"open_route_equal":True,
            "target_facing_all":True,"rejected_original_endpoint":True,
            "visibility_ray_respects_obstacle_height":True,
            "fixture":"Controlled map, synthetic RGB-D, deterministic actuator. Uses the trained JEPA and traversability models, replaces the initial proposal and never emits a report."}
    print(report)
    (Path(__file__).parent/"contract.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
