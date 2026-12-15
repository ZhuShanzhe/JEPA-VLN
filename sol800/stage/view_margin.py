"""Supplement the short-range controller with a one-action visibility comparison.

Only the registered metric anchor and live camera are used. This module has
no access to evaluation viewpoints, semantics, category or a report verdict.
"""
import math
import numpy as np


def proposal(depth, ray, pitch, hfov, travel, limit):
    """Compare staying with translating. Distances are metres, angles degrees."""
    if (depth is None or np.ndim(depth)!=2 or not np.isfinite(ray).all()
            or travel<=0 or not 0<hfov<180 or not np.isfinite(pitch)):
        return
    h,w=depth.shape
    x,y,z=map(float,ray)
    sn,cs=math.sin(math.radians(pitch)),math.cos(math.radians(pitch))
    ahead=z*cs+y*sn
    radius=math.hypot(x,ahead)
    nxt=math.hypot(x,ahead-travel)
    near=z-travel*cs
    if (not .30<near<z<=limit or radius<=limit-.5*travel or
            radius-nxt<.5*travel or nxt>limit or ahead<=travel):
        return
    f=.5*w/math.tan(math.radians(hfov/2))
    u0,v0=f*x/z+w/2, f*y/z+h/2
    u1,v1=f*x/near+w/2, f*(y-travel*sn)/near+h/2
    crop=min(135,max(64,int(125/near)))
    if min(u0,v0,w-u0,h-v0)<14 or min(u1,v1,w-u1,h-v1)<crop:
        return
    # Warp measured depth samples into the proposed camera. A closer surface
    # wins in each pixel. Empty cells are not counted as evidence.
    iy,ix=np.nonzero(np.isfinite(depth) & (depth>travel*cs+.02))
    if len(iy)==0:return
    d=depth[iy,ix]
    d1=d-travel*cs
    xx=np.rint((ix-w/2)*d/d1+w/2-u1).astype(np.int32)
    yy=np.rint(((iy-h/2)*d-f*travel*sn)/d1+h/2-v1).astype(np.int32)
    take=(abs(xx)<=13)&(abs(yy)<=13)
    surface=np.full((27,27),np.inf)
    np.minimum.at(surface,(yy[take]+13,xx[take]+13),d1[take])
    tol=max(.16,.13*near)
    support=int((abs(surface-near)<tol).sum())
    blocker=int((surface<near-tol).sum())
    # Surface support at the sides cannot hide a foreground edge on the ray.
    core=surface[11:16,11:16]
    if np.count_nonzero(core<near-tol)>=5 or np.count_nonzero(abs(core-near)<tol)<5:
        return
    present=depth[int(v0)-13:int(v0)+14,int(u0)-13:int(u0)+14]
    base=int((abs(present-z)<max(.16,.13*z)).sum())
    if base<18 or support<18 or support<blocker or support<.5*base:
        return
    # Require the projected gain in subject area to justify a move. The 27x27
    # support check above is a guard against occlusion, not an object score.
    gain=(z/near)**2-1.
    if gain < .15:return
    return dict(horizontal=round(radius,4),next_horizontal=round(nxt,4),
                area_gain=round(gain,3),support=support,foreground=blocker)


def choose(agent,obs,task,cid,view):
    """Return False to review here. A subsequent frame has to pass normal review."""
    from observed_report import REVIEW_DEPTH_M,FORWARD_M,FORWARD_LIMIT_DEG
    from metric_instance_geometry import camera_coordinates,camera_matrix
    n=int(obs.step_count)
    previous=task.get('checked_translation')
    if previous is not None:
        last_step,last_cid,last_range=previous
        if (n!=last_step+1 or cid!=last_cid or obs.previous_action!=1
                or last_range-view[2]<FORWARD_M/2):
            return False
    if (task.get('compared_advance') or task['used']>=14 or task['stale']>=5
            or n+1>=obs.max_steps or agent._last_motion_failed or agent._leg_ready()
            or agent._probe_ready() or view[2]<=REVIEW_DEPTH_M-FORWARD_M/2):
        return False
    anchor=getattr(agent,'_metric_instance_anchors',{}).get(cid)
    frame=agent._metric_instance_camera.frames.get(n)
    if (anchor is None or frame is None or frame.bundle.step!=n or frame.component!=anchor.component
            or agent._clearance(obs,0)!='clear' or agent._foot(0)!='clear'):
        return False
    ray=camera_coordinates(frame.pose,anchor.point)
    if not np.isfinite(ray).all() or ray[2]<=.30:
        return False
    depth=frame.bundle.metric_depth()
    if depth is None:
        return False
    # The live depth test already used by the verifier takes a 27x27 patch.
    # A centred and locally consistent anchor deserves immediate review.
    # Its supporting pixels are not treated as a semantic match.
    if abs(view[0])<=FORWARD_LIMIT_DEG:
        u,v=(camera_matrix(frame.bundle.hfov) @ ray)[:2]/ray[2]
        if not (14 < u < depth.shape[1]-14 and 14 < v < depth.shape[0]-14):
            return False
        current=depth[int(v)-13:int(v)+14,int(u)-13:int(u)+14]
        supported=np.isfinite(current) & (abs(current-ray[2])<max(.16,ray[2]*.13))
        if supported.mean()>=.8 and view[2]<=REVIEW_DEPTH_M and previous is None:
            return False
    plan=proposal(depth,ray,frame.pitch_deg,frame.bundle.hfov,FORWARD_M,REVIEW_DEPTH_M)
    if plan is None:return False
    task['range_attempted']=True
    task['checked_translation']=(n,cid,view[2])
    task['compared_advance']=previous is not None or view[2]<=REVIEW_DEPTH_M
    task['used']+=1
    task.pop('side_heading',None)
    task.pop('side_pending',None)
    agent._precision_clear=(obs.episode_id,n,agent._obstacle_heading)
    agent._route_log(obs,'intent_action',reason='projected_support_gain',instance=task['iid'],
                     candidate=cid,action=1,used=task['used'],forward_clear=True,**plan)
    return True
