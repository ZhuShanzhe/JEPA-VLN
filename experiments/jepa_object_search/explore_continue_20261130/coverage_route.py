"""Plan short visits to reachable, insufficiently inspected floor using native map evidence."""
import math
import numpy as np
from scipy import ndimage


class SearchWindow:
    """Binds a finite extension to a single episode. No task or report state is modified."""
    max_routes = 3
    max_steps = 48
    def __init__(self):
        self.first = None
        self.epoch = None
        self.visits = []
        self.window_start = None
        self.window_offset = 0
        self.base_area = 0.
        self.successful_forwards = 0
        self.keyframe_places = []
        self.last_observed_step = None
        self.active_follower = None
        self.closed = False

    def can_renew(self,area):
        return self.successful_forwards>=4 and (area-self.base_area>=1. or len(self.keyframe_places)>=2)

    def renew(self,step,area):
        self.window_start=step;self.window_offset=len(self.visits);self.base_area=area
        self.successful_forwards=0;self.keyframe_places=[]

    def add(self, point_m, step, epoch):
        if self.first is None:
            self.first = step
            self.window_start = step
            self.epoch = epoch
        self.visits.append(np.asarray(point_m).copy())


def choose_route(grid, pose, scale, native, recent, history, allowance, step, cooldown_steps, cooldown_m):
    if not grid.semantic_coverage_enabled or not np.isfinite(scale) or scale <= 0:
        return None, "semantic_map_unavailable"
    pos = np.asarray(pose[:2], dtype=float)
    if not np.isfinite(pos).all():
        return None, "pose_unavailable"
    cell = grid.world_to_cell(pos)
    cell_m = grid.res * scale
    # The live native map is robot-inflated and can mark the robot's own feet as unknown.
    # Admit the short entry from an executed trace only with positive traversal evidence,
    # no raw obstacle, and no gap larger than the native endpoint reach tolerance.
    start=None
    cell_array=np.asarray(cell)
    radius=min(20,int(math.ceil(.8/cell_m)))
    candidates=[(x,y) for x in range(cell[0]-radius,cell[0]+radius+1)
                for y in range(cell[1]-radius,cell[1]+radius+1) if grid.traversable((x,y))]
    for c in sorted(candidates,key=lambda xy:np.linalg.norm(grid.cell_to_world(xy)-pos)):
        delta=float(np.linalg.norm(grid.cell_to_world(c)-pos)*scale)
        if delta>.8:break
        bridge=np.rint(np.linspace(cell_array,np.asarray(c),max(abs(cell_array-np.asarray(c)))+1)).astype(int)
        if any(not grid.in_bounds(z) for z in bridge):continue
        xx,yy=bridge.T
        if delta<=.30 or (np.all(grid.free[yy,xx]|grid.traversed[yy,xx]) and not np.any(grid.raw_obstacle[yy,xx])):
            start=c;break
    if start is None:return None,"unreliable_start"
    free = grid.free & ~grid.obstacle
    components, _ = ndimage.label(free)
    reachable = components == components[start[1], start[0]]
    missing = reachable & free & grid.geometry_observed & ~grid.semantic_inspected
    if missing.sum()*cell_m**2 < 1.:
        return None, "little_reachable_uninspected_area"
    min_radius = max(.75, float(cooldown_m))
    protected = [np.asarray(xy)*scale for xy,t in recent if 0<=step-t<=cooldown_steps]
    protected.extend(np.asarray(c["world"][:2])*scale for c in native if c.get("failure_count",0) or c.get("novelty")=="blocked")
    def feasible(xy):
        p = np.asarray(xy,dtype=float)
        return (np.isfinite(p).all() and np.linalg.norm(p-pos)*scale >= 1.0 and
                all(np.linalg.norm(p*scale-v)>=min_radius for v in protected+history))
    def inspect(xy):
        cell_x,cell_y=grid.world_to_cell(xy)
        if not grid.in_bounds((cell_x,cell_y)):
            return 0
        rad=max(1,int(math.ceil(.80/cell_m)))
        ys=slice(max(0,cell_y-rad),cell_y+rad+1)
        xs=slice(max(0,cell_x-rad),cell_x+rad+1)
        return float(missing[ys,xs].sum()*cell_m**2)
    choices = []
    for c in native:
        if c.get("on_cooldown") or c.get("recently_attempted") or c.get("failure_count",0) or c.get("novelty")=="blocked":
            continue
        p=np.asarray(c["world"][:2])
        if feasible(p) and inspect(p)>=.25:
            choices.append((0,-inspect(p),p,c))
    # Use areas of genuinely observed free floor; never promote a raw rejected A* link
    # or the cooled destination just because all native candidates were removed.
    labels, count = ndimage.label(missing)
    sizes=np.bincount(labels.ravel(),minlength=count+1)
    for label in np.argsort(-sizes[1:])[:12]+1:
        if sizes[label]*cell_m**2 < .25:break
        y,x=np.nonzero(labels==label)
        # Interior representative and directional extremes diversify elongated regions.
        center=np.array([x.mean(),y.mean()])
        indices=[np.argmin((x-center[0])**2+(y-center[1])**2),
                 x.argmin(),x.argmax(),y.argmin(),y.argmax()]
        for i in dict.fromkeys(indices):
            p=grid.cell_to_world((x[i],y[i]))
            local=inspect(p)
            if feasible(p) and local>=.25:choices.append((1,-local,p,None))
    options=[]
    for priority,negative_area,p,source in choices:
        path=grid.astar(grid.cell_to_world(start),p,snap_radius=max(1,int(.25/cell_m)))
        if path is None or len(path)<2:continue
        path=np.asarray(path,dtype=float)
        if not np.isfinite(path).all() or np.linalg.norm(path[-1]-p)*scale>.25:continue
        length=float((np.linalg.norm(path[0]-pos)+np.linalg.norm(np.diff(path,axis=0),axis=1).sum())*scale)
        # Always reserve an end action. This is a lower-bound filter, not a promise of arrival.
        if math.ceil(length/.25)+1>allowance:continue
        options.append((priority,negative_area/(1.+length),length,p,path,source))
    if not options:return None,"no_novel_reachable_route"
    priority,negative_utility,length,p,path,source=min(options,key=lambda x:x[:3])
    chosen=dict(source or {})
    chosen.update(world=p.tolist(),path=grid.shortcut(list(path)),scale=scale,path_cost_m=length,
                  inspection_area_m2=inspect(p),reason="reachable_uninspected_floor" if priority else "native_novel_frontier")
    return chosen,chosen["reason"]
