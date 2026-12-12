"""Check predicted sight before replacing a live exploration route.

This applies only to exploratory bearings, not tracked instances. A floor path
can end on the far side of a surface. Use past metric depth to check that a
view along the proposed final ray has actually been observed to be clear.
"""
import numpy as np


def support(eye, target, frames):
    length=np.linalg.norm(eye-target)
    if not np.isfinite(length) or length<=.3:
        return None
    t=np.linspace(0.,1.-.16/length,44)
    points=eye+t[:,None]*(target-eye)
    free=np.zeros(len(points),dtype=bool)
    usable=0
    for frame in frames:
        pose=frame.measured_pose
        if pose is None or not np.isfinite(pose).all():
            continue
        pts=(points-pose[:3,3])@pose[:3,:3]
        z=pts[:,2]
        if not np.any(z>.08):
            continue
        depth=frame.metric_depth()
        if depth is None:
            continue
        h,w=depth.shape
        f=.5*w/np.tan(.5*np.radians(frame.hfov))
        uv=np.floor([.5*w,.5*h]+f*pts[:,:2]/np.maximum(z[:,None],.01)).astype(int)
        ok=(z>.08)&(uv>=0).all(1)&(uv<[w,h]).all(1)
        if not ok.any():
            continue
        u,v=uv[ok].T
        d=depth[v,u]
        free[ok]|=np.isfinite(d)&(d>z[ok]+.045)
        usable+=int(np.isfinite(d).any())
        if free.mean()>=.75:
            break
    return float(free.mean()) if usable>=2 or free.mean()>=.75 else None


def preserve(a,obs,v,data):
    """Return true only for an unsupported reverse detour on a live branch."""
    from local_side import on_side
    from visual_approach import simulate
    job=a._xm.leg
    site=getattr(a,'_site',None)
    if (not job or not job.get('path') or job.get('used',0)<1
            or not job.get('local_extension') or site is None):
        return False
    n=int(obs.step_count)
    if v['stamp']>n or a._low_map.last_step!=n:
        return False
    path,_,cost=data
    if (not path or len(path)<=len(job['path']) or cost<=1.5*v['distance']
            or on_side(site,a._low_pose,path)):
        return False
    target=v['point']
    endpoint=list(simulate(a._low_pose,path))[-1][:2]
    if (v['origin']-target)@(endpoint-target)>=0:
        return False
    frames=a._capture_geometry
    frame=frames.get(n)
    if frame is None or frame.measured_pose is None or frame.step!=n:
        return False
    eye=np.array([endpoint[0],frame.measured_pose[1,3],-endpoint[1]])
    xyz=np.array([target[0],v['altitude'],-target[1]])
    # Evidence on the far side of a partition may have been collected before
    # crossing. Keep global memory for navigation, but don't combine sight
    # samples from opposite sides to justify dropping a live exploration leg.
    cut=max(0,int(getattr(a,'_area_cut',0) or 0))
    seen=support(eye,xyz,(frames[k] for k in sorted(frames,reverse=True) if cut<=k<=n))
    if seen is None or seen>=.75:
        return False
    a._route_log(obs,'unsupported_return_deferred',source_step=v['stamp'],
                 available_steps=len(job['path']),remaining=int(obs.max_steps)-n,
                 new_steps=len(path),cost_m=round(float(cost),3),
                 sight_support=round(seen,3),area_start=cut)
    return True


def patch(source):
    """Extend an experiment copy. The default execution path is untouched."""
    code="            if data and np.linalg.norm(data[1]-v['point'])>1.95:data=None"
    if source.count(code)!=1 or '_guard_return_view' in source:
        raise ValueError('unexpected approach interface')
    new=code+"""
            if data and getattr(self,'_guard_return_view',False):
                from sight_guard import preserve
                if preserve(self,obs,v,data):return"""
    return source.replace(code,new)
