"""Angular RGB coverage near a registered route; this module never chooses translation."""
import math
from collections import Counter
import numpy as np

TURN=math.pi/6
SECTOR=math.pi/12


def wrap(angle):
    return math.remainder(angle,math.tau)


def bin_id(angle):
    return int(math.floor(angle/SECTOR+.5))%24


def world_cell(grid,p,scale):
    x,y=grid.world_to_cell(np.asarray(p)/scale)
    if x<0 or y<0 or y>=grid.obstacle.shape[0] or x>=grid.obstacle.shape[1]:return None
    return y,x


def connected(grid,a,b,scale):
    d=math.dist(a,b)
    if d<.02:return True
    spacing=max(.02,min(.08,grid.res*scale*.5))
    for t in np.linspace(0,1,math.ceil(d/spacing)+1):
        index=world_cell(grid,(1-t)*np.asarray(a)+t*np.asarray(b),scale)
        if index is None or grid.obstacle[index] or not grid.geometry_observed[index]:return False
    return True


def valid_views(rgb):
    frame=np.asarray(rgb)
    if frame.ndim!=3 or frame.shape[2]<3 or frame.dtype!=np.uint8 or min(frame.shape[:2])<32:
        return []
    h,w=frame.shape[:2]
    offsets=[]
    for k in range(-3,4):
        # Increasing map yaw turns left; image x grows right.
        u=round((.5-.5*math.tan(k*SECTOR)/math.tan(math.pi/3))*(w-1))
        half=max(2,w//30)
        a=frame[h//5:4*h//5:8,max(0,u-half):min(w,u+half+1):4,:3]
        if a.size<30:continue
        gray=a.astype(np.float32).mean(2)
        if np.mean((gray>6)&(gray<249))>=.6 and float(gray.std())>=3:
            offsets.append(k)
    return offsets


class CoverageMemory:
    """Keep nearby camera directions for one stable metric coordinate system."""
    def __init__(self):
        self.scope=None
        self.samples={}
        self.recent_peeks=[]
        self.last_peek=-10000
        self.total_peeks=0
        self.last_view=None
        self.counts=Counter()
        self.episode=None

    def bind(self,episode,epoch,scale,floor_m,step):
        if self.episode!=episode:
            self.__init__()
            self.episode=episode
        new=(epoch,scale,floor_m)
        if self.scope is None or self.scope[0]!=epoch or abs(scale/self.scope[1]-1)>.02 or abs(floor_m-self.scope[2])>.7:
            self.samples.clear()
            self.recent_peeks.clear()
            self.last_view=None
            self.scope=new
            self.counts["coordinate_bindings"]+=1

    def observe(self,step,pose_m,rgb,grid,scale):
        x,y,h=map(float,pose_m)
        self.last_view=None
        offsets=valid_views(rgb)
        if not offsets:return False
        self.last_view=(int(step),x,y,h)
        # Keep the most recent actual camera position for each 20 cm cell and heading.
        for k in offsets:
            direction=bin_id(h+k*SECTOR)
            key=(round(x/.20),round(y/.20),direction)
            self.samples[key]=(x,y)
        self.counts["usable_rgb_frames"]+=1
        return True

    def _seen(self,p,grid,scale):
        x,y=p
        out=set()
        for (gx,gy,angle),xy in self.samples.items():
            if angle in out or abs(gx*.20-x)>.62 or abs(gy*.20-y)>.62:continue
            if math.dist(p,xy)<=.52 and connected(grid,p,xy,scale):out.add(angle)
        return out

    @staticmethod
    def _ray(p,h,grid,scale):
        # Stop at the first occluder or unknown area. A measured wall is also a useful view.
        direction=np.array([math.cos(h),math.sin(h)])
        score=0.
        for d in np.arange(.22,2.41,.15):
            ix=world_cell(grid,np.asarray(p)+d*direction,scale)
            if ix is None:break
            if grid.obstacle[ix]:
                if d>=.55:score=max(score,.75)
                break
            if not grid.geometry_observed[ix]:break
            if d<.50:continue
            inspected=getattr(grid,"semantic_coverage_enabled",False) and grid.semantic_inspected[ix]
            score=max(score,.45 if inspected else 1.)
        return score

    def choose(self,step,pose_m,native,remaining,path_m,grid,scale):
        """Return a primitive and its rationale. Only named turn overrides consume a slot."""
        x,y,h=map(float,pose_m)
        p=(x,y)
        if not self.last_view or self.last_view[0]!=step or native not in (1,2,3) or not len(path_m):
            return native,"native_without_registered_view"
        seen=self._seen(p,grid,scale)
        path=np.asarray(path_m,float)
        target=path[0,:2]-np.asarray(p)
        route_angle=math.atan2(target[1],target[0])
        def gain(side):
            # Angular bins newly brought into the useful central field by one 30 degree turn.
            angles=[h+side*k*SECTOR for k in (2,3,4,5)]
            return sum(self._ray(p,a,grid,scale) for a in angles if bin_id(a) not in seen)
        if native in (2,3):
            if abs(abs(wrap(route_angle-h))-math.pi)>math.radians(4):
                return native,"natural_route_turn"
            # Near a half-turn both first commands still require six total primitives.
            current=1 if native==2 else -1
            if gain(-current)>gain(current)+.65:
                return 5-native,"equal_length_turn"
            return native,"natural_route_turn"
        if (remaining<5 or self.total_peeks>=4 or step-self.last_peek<10
                or any(math.dist(p,old)<1.35 and connected(grid,p,old,scale) for old in self.recent_peeks)):
            return native,"route_budget_or_site"
        if abs(wrap(route_angle-h))>TURN/2+.001:return native,"path_will_turn"
        travel=0.
        start=np.asarray(p)
        bends=set()
        for end in path[:,:2]:
            delta=end-start
            length=float(np.linalg.norm(delta))
            if length>.04 and travel<=1.2:
                diff=wrap(math.atan2(delta[1],delta[0])-h)
                if abs(diff)>=math.radians(19):bends.add(1 if diff>0 else -1)
            travel+=length
            start=end
            if travel>1.2:break
        left,right=gain(1),gain(-1)
        if max(left,right)<1.3 or abs(left-right)<.65:return native,"no_distinct_side"
        side=1 if left>right else -1
        if side in bends:return native,"covered_by_upcoming_path"
        self.last_peek=step
        self.recent_peeks.append(p)
        self.total_peeks+=1
        return (2 if side==1 else 3),"bounded_side_view"
