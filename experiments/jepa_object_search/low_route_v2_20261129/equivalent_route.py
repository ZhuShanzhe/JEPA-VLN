"""Search for a supported detour to the same inspection pose before spending a two-action look."""
import heapq
import itertools
import math
import numpy as np

STEP=.25
TURN=math.pi/6
TOL=.14


def spin(h):
    h=(int(h)+6)%12-6
    return ((2,)*h if h>=0 else (3,)*(-h))


def endpoint(x,z,h,plan):
    for a in plan:
        if a==1:x,z=x-STEP*math.sin(h),z+STEP*math.cos(h)
        else:h+=(1 if a==2 else -1)*TURN
    return x,z,h


def find_routes(pose, original, remaining, patch, low):
    """Admissible lower bound on translations. Each bend and final yaw consumes budget."""
    x0,z0,yaw=pose
    gx,gz,ang=endpoint(x0,z0,yaw,original)
    goal_h=round((ang-yaw)/TURN)%12
    limit=min(remaining,len(original)+2)
    dirs=[(-STEP*math.sin(yaw+k*TURN),STEP*math.cos(yaw+k*TURN)) for k in range(12)]
    if limit<1 or np.hypot(gx-x0,gz-z0)<TOL:return []
    def heuristic(x,z):
        return max(0,int(math.ceil((math.hypot(gx-x,gz-z)-TOL)/STEP)))
    # Skip known-impossible first moves; MOST patches can be queried in one vector call.
    def free_cells(xs,zs):
        return np.asarray(patch.query(xs,zs))==1
    serial=itertools.count()
    heap=[(heuristic(x0,z0),0,next(serial),x0,z0,0,())]
    visited={}
    out=[]
    while heap and len(visited)<240 and len(out)<8:
        _,cost,_,x,z,h,actions=heapq.heappop(heap)
        key=(round((x-x0)/.04),round((z-z0)/.04),h)
        if cost>=visited.get(key,limit+1):continue
        visited[key]=cost
        if actions and math.hypot(gx-x,gz-z)<=TOL:
            plan=actions+spin(goal_h-h)
            if len(plan)<=limit and plan!=original:
                out.append(plan)
            continue
        nx=x+np.array([q[0] for q in dirs]);nz=z+np.array([q[1] for q in dirs])
        supported=free_cells(nx,nz)&free_cells((x+nx)/2,(z+nz)/2)
        for k in np.flatnonzero(supported):
            k=int(k);chunk=spin(k-h)+(1,)
            nc=cost+len(chunk)
            optimistic=nc+heuristic(nx[k],nz[k])
            if optimistic>limit:continue
            if low.sweep(x,z,yaw+k*TURN)["state"]!="clear":continue
            heapq.heappush(heap,(optimistic,nc,next(serial),float(nx[k]),float(nz[k]),k,actions+chunk))
    return out


def equivalent(history, original, remaining, patch, low, checker):
    from observation_actor import assess_plans
    from layout_memory import LayoutMap
    current=history[-1]
    merged=LayoutMap.from_depth_history(history,episode=current.get("episode","local-inspection"),
             floor=current.get("floor",0),frame_id=current.get("frame_id",len(history)-1),external=patch)
    xyh=tuple(current[k] for k in ("x","z","yaw"))
    candidates=find_routes(xyh,original,remaining,merged,low)
    if not candidates:return None
    okay,scores=assess_plans(candidates,current["depth"],checker)
    eligible=[(len(p),-float(scores[i]),p) for i,p in enumerate(candidates) if okay[i]]
    return min(eligible)[-1] if eligible else None
