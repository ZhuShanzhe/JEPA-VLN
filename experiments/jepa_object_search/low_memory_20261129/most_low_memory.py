"""Share low geometry from upstream exploration across local requests, aligned to the native metric map."""
from pathlib import Path
import math
import sys
import numpy as np

from low_memory import LowMap
from vggt_low import NativeLowMap,GeometryTap
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"layout_map_bridge_20261129"))
from most_layout_bridge import MostLayoutBridge


class LocalLowView:
    def __init__(self, world, local_pose, world_pose):
        self.world=world
        self.x,self.z,self.yaw=local_pose
        self.wx,self.wz,self.wyaw=world_pose
        self.delta=self.wyaw-self.yaw

    def transform(self,x,z):
        x,z=np.asarray(x)-self.x,np.asarray(z)-self.z
        c,s=math.cos(self.delta),math.sin(self.delta)
        return self.wx+c*x-s*z,self.wz+s*x+c*z

    def query(self,x,z):
        return self.world.query(*self.transform(x,z))

    def sweep(self,x,z,yaw):
        return self.world.sweep(*self.transform(x,z),yaw+self.delta)

    def attempted(self,key):
        return self.world.attempted(key)

    def mark_attempt(self,key):
        self.world.mark_attempt(key)


def yawdiff(a,b):
    return math.atan2(math.sin(a-b),math.cos(a-b))


class MostLowExplorer:
    """Keep one manager through an episode's exploration and all its local inspections."""
    def __init__(self):
        self.episode=None
        self.planes={}
        self.bridges={}
        self.active_floor=None
        self.last_step=-1
        self.stale_episodes=set()
        self.tap=None

    def begin_epoch(self):
        # A signalled map relocalization breaks the previous planar registration.
        for p in self.planes.values():
            p["map"].cells.clear();p["map"].tries.clear();p["map"].occupied.clear()
        self.planes.clear()
        self.bridges.clear()
        if self.tap is not None:
            self.tap.frames=[]
            self.tap.revision=None

    def restart_episode(self):
        """Explicit boundary for repeated experiment runs that recycle the same external episode ID."""
        self.begin_epoch()
        self.episode=None
        self.last_step=-1
        self.active_floor=None
        self.stale_episodes.clear()

    def _record(self, agent, observation, local, *, floor, epoch, track):
        episode,step=str(observation.episode_id),int(observation.step_count)
        if str(agent.episode_id)!=episode or str(local.get("episode",episode))!=episode or local.get("frame_id",step)!=step:
            raise ValueError("upstream observation and metric packet must be synchronous")
        floor=str(floor)
        if str(local.get("floor",floor))!=floor:
            raise ValueError("upstream floor and local packet disagree")
        if self.episode!=episode:
            if episode in self.stale_episodes:
                raise ValueError("late packet for a finished episode")
            if self.episode is not None:self.stale_episodes.add(self.episode)
            self.begin_epoch()
            self.last_step=-1
            self.episode=episode
            self.active_floor=None
        if step<self.last_step:raise ValueError("out-of-order exploration packet")
        if self.active_floor is not None and floor!=self.active_floor:
            # Native upstream supplies a single projected floor without registered multi-floor transforms.
            self.begin_epoch()
        self.last_step=step
        self.active_floor=floor
        pose=np.array([local[k] for k in ("x","z","yaw")],dtype=float)
        if not np.isfinite(pose).all():raise ValueError("invalid local metric odometry")
        depth=local.get("depth")
        pitch=float(local.get("pitch_deg",0.))
        if depth is not None and (np.shape(np.squeeze(depth))!=(192,192) or not np.isclose(float(local.get("camera_height_m",1.31)),1.31) or not np.isclose(float(local.get("horizontal_fov_deg",90)),90)):
            raise ValueError("expected registered calibrated 192-square, H=1.31m, HFOV=90deg metric optical-axis depth")
        prior=self.planes.get(floor)
        current_revision=getattr(agent,"_frontier_revision",None)
        if prior is not None and (epoch!=prior["epoch"] or
                (current_revision is not None and current_revision<prior["revision"])):
            self.begin_epoch()
        if getattr(agent,"client",None) is not None and not isinstance(agent.client,GeometryTap):
            agent.client=GeometryTap(agent.client)
        self.tap=getattr(agent,"client",None) if isinstance(getattr(agent,"client",None),GeometryTap) else None
        bridge=self.bridges.setdefault(floor,MostLayoutBridge())
        patch=bridge.snapshot(agent,observation,pose,floor=floor)
        frame=dict(local,episode=episode,frame_id=step,floor=floor,layout_patch=patch)
        # Callers may pass a frame previously decorated by this adapter.
        # Only reattach a view after independently registering this frame.
        frame.pop("low_map",None)
        if bridge.last_status not in ("observed","no_observed_cells"):
            return frame
        gx,gy,gyaw=agent._frontier_pose
        scale=float(agent._frontier_scale)
        native=np.array([-gy*scale,gx*scale,gyaw])
        revision=agent._frontier_revision
        server=getattr(agent,"_frontier_server_revision",None) or {}
        loops=server.get("num_loop_closures")
        rotation=np.array(getattr(agent,"align_R",np.eye(3)))
        p=self.planes.get(floor)
        reset=p is None
        if p is not None:
            # Routine new point-cloud revisions add observations. Detect discontinuous metric frames.
            reset=epoch!=p["epoch"] or loops!=p["loops"] or revision<p["revision"] or abs(scale/p["scale"]-1)>.02 or np.linalg.norm(rotation-p["rotation"])>.045
            gap=step-p["step"]
            moved=np.linalg.norm(native[:2]-p["native"][:2])
            reset |= moved>.3*gap+.15 or abs(yawdiff(native[2],p["native"][2]))>math.radians(35)*gap+.1
            if track is p["track"]:
                registration=LocalLowView(p["map"],p["local"],p["native"])
                predicted=registration.transform(*pose[:2])
                reset |= np.linalg.norm(np.array(predicted)-native[:2])>.16 or abs(yawdiff(pose[2]+registration.delta,native[2]))>.12
        if reset:
            if p:
                p["map"].cells.clear();p["map"].tries.clear();p["map"].occupied.clear()
            p={"map":NativeLowMap(),"epoch":epoch,"scale":scale,"rotation":rotation.copy(),"loops":loops}
            self.planes[floor]=p
        p.update(local=pose,native=native.copy(),revision=revision,step=step,track=track)
        if isinstance(getattr(agent,"client",None),GeometryTap):
            p["map"].update_points(agent,agent.client)
        if depth is not None:
            p["map"].observe(depth,native,pitch_deg=pitch,step=step)
        frame["low_map"]=LocalLowView(p["map"],pose,native)
        return frame

    def record_exploration(self,agent,observation,metric_frame,*,floor=0,epoch=0):
        """Call after upstream mapping publishes its snapshot. epoch must change after known realignment."""
        return self._record(agent,observation,metric_frame,floor=floor,epoch=epoch,track=self)

    def bind_exploration(self,agent,observe,*,floor=0,epoch=0):
        """Decorate the existing observation callback; each normal exploration step records available low rays."""
        def wrapped(*args,**kwargs):
            observation,frame=observe(*args,**kwargs)
            geometry=self.record_exploration(agent,observation,frame,floor=floor,epoch=epoch)
            return observation,geometry
        return wrapped

    def bind_inspection(self,inspection):
        return LowInspection(self,inspection)


class LowInspection:
    def __init__(self,explorer,inspection):
        self.explorer=explorer
        self.inspection=inspection

    def run(self,agent,observe,move,source_box,forward_steps,budget,directory,*,floor=0,epoch=0):
        track=object()
        local_only=LowMap()
        episode=None
        previous=None
        active_segment=None
        def bind(pair):
            nonlocal episode,previous,local_only,active_segment
            observation,frame=pair
            step=int(observation.step_count)
            if previous is not None and (str(observation.episode_id)!=episode or step!=previous+1):
                raise ValueError("inspection frames must be contiguous within the same episode")
            episode,previous=str(observation.episode_id),step
            out=self.explorer._record(agent,observation,frame,floor=floor,epoch=epoch,track=track)
            registered=out.get("low_map")
            segment=registered.world if registered is not None else "no_native"
            if segment!=active_segment:
                local_only=LowMap();active_segment=segment
            pose=[out[k] for k in ("x","z","yaw")]
            local_only.observe(out.get("depth"),pose,pitch_deg=out.get("pitch_deg",0.),step=step)
            out.setdefault("low_map",local_only)
            return out
        return self.inspection.run(bind(observe()),source_box,forward_steps,budget,
                                   lambda a:bind(move(a)),directory)
