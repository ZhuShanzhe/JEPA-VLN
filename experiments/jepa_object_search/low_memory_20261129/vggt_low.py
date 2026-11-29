"""Optional positive low-obstacle evidence from the existing VGGT-SLAM keyframe transaction."""
import numpy as np
from low_memory import LowMap, lattice, CELL


class NativeLowMap(LowMap):
    def __init__(self):
        super().__init__()
        self.occupied=set()
        self.snapshot=None
        self.geometry_status="no_matched_snapshot"

    def query(self,x,z):
        values=super().query(x,z)
        if not self.occupied:return values
        x,z=np.broadcast_arrays(x,z)
        unknown=(values==0)&np.isfinite(x)&np.isfinite(z)
        ix=lattice(x[unknown],CELL).tolist(); iz=lattice(z[unknown],CELL).tolist()
        values[unknown]=[2 if pair in self.occupied else 0 for pair in zip(ix,iz)]
        return values

    def update_points(self,agent,tap):
        rev=getattr(agent,"_frontier_server_revision",None)
        if not isinstance(rev,dict) or rev!=tap.revision or not tap.frames:
            self.occupied.clear()
            self.snapshot=None
            self.geometry_status="no_matched_snapshot"
            return
        token=(tuple(sorted(rev.items())),float(agent._frontier_scale),round(float(getattr(agent._frontier_grid,"floor_z",None) or 0.),3))
        if self.snapshot==token:return
        self.snapshot=token
        self.occupied.clear()
        grid=agent._frontier_grid
        rot=np.asarray(getattr(agent,"align_R",None))
        scale=float(agent._frontier_scale)
        floor=getattr(grid,"floor_z",None)
        ferr=getattr(grid,"floor_error_units",None)
        self.geometry_status="unsupported_floor_or_scale"
        if floor is None or not np.isfinite(floor) or getattr(grid,"floor_support",0)<100 or (
                ferr is not None and abs(ferr)*scale>.25) or rot.shape!=(3,3) or not np.allclose(rot@rot.T,np.eye(3),atol=.002):
            return
        grouped={int(f["frame_id"]):f for f in tap.frames}
        votes={}
        local_floor=set()
        for f in grouped.values():
            points=np.asarray(f["points"])
            center=np.asarray(f["pose"])[:3,3]@rot.T
            if not np.all(np.isfinite(center)) or not .9<=(center[2]-floor)*scale<=2.:continue
            finite=points[np.isfinite(points).all(axis=1)]@rot.T
            metric=finite*scale
            # Local floor support and nearby finite geometry only. The server masks low confidence to NaN.
            near=np.linalg.norm(metric[:,:2]-center[:2]*scale,axis=1)<=4.
            elev=(finite[:,2]-floor)*scale
            floorpoints=metric[near&(np.abs(elev)<=.055)]
            local_floor.update(zip(lattice(-floorpoints[:,1],.50).tolist(),lattice(floorpoints[:,0],.50).tolist()))
            obj=metric[near&(elev>=.13)&(elev<=.46)]
            keys=set(zip(lattice(-obj[:,1],CELL).tolist(),lattice(obj[:,0],CELL).tolist()))
            where=center[:2]*scale
            for k in keys:
                first=votes.get(k)
                if first is None:votes[k]=where
                elif np.linalg.norm(first-where)>=.18:self.occupied.add(k)
        self.occupied={k for k in self.occupied if tuple(lattice(np.asarray(k)*CELL,.50)) in local_floor}
        self.geometry_status="multi_view_low_hits" if self.occupied else "no_supported_hits"


class GeometryTap:
    """Read the mapper's existing response; issue zero additional network or VLM requests."""
    def __init__(self,client):
        self.client=client
        self.frames=[]
        self.revision=None
    def __getattr__(self,k):
        return getattr(self.client,k)
    def get_frame_points(self,*args,**kwargs):
        frames=self.client.get_frame_points(*args,**kwargs)
        self.frames=frames
        self.revision=getattr(self.client,"last_frame_snapshot_revision",None)
        return frames
