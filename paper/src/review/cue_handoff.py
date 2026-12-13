"""Let a corroborated live selection redirect an uncommitted visual approach.

There is no report or registration path here. A raw SAM region and a previous
independent bearing can guide exploration while mapping catches up. They
cannot substitute for the normal source-bound instance review.
"""
from hashlib import sha256
import numpy as np


def bind(hints, view, box, stamp):
    from metric_instance_geometry import camera_matrix, target_ray, transform_point
    pose = view.measured_pose
    if pose is None or not np.isfinite(pose).all():
        return
    h,w = view.rgb.shape[:2]
    rect = np.asarray(box, dtype=float)
    if (rect.shape != (4,) or not np.isfinite(rect).all() or
            np.any(rect < 0) or np.any(rect > 1) or np.any(rect[2:] <= rect[:2])):
        return
    rect = rect * [w,h,w,h]
    origin = pose[[0,2],3] * [1.,-1.]
    matched = []
    for v in hints:
        if v['stamp'] != stamp or v['quality'] < .5 or np.linalg.norm(origin-v['origin']) < .28:
            continue
        xyz = np.array([v['point'][0],v['altitude'],-v['point'][1]])
        p = (xyz-pose[:3,3]) @ pose[:3,:3]
        if not np.isfinite(p).all() or p[2] <= .3:
            continue
        pixel = (camera_matrix(view.hfov) @ p)[:2] / p[2]
        if np.any(pixel < rect[:2]) or np.any(pixel >= rect[2:]):
            continue
        ray = target_ray(view,pixel*1000./[w,h],rect)
        if ray is None:
            continue
        measured = transform_point(pose,ray)
        error = np.linalg.norm(measured-xyz)
        if not np.isfinite(error) or error > .15:
            continue
        point = measured[[0,2]] * [1.,-1.]
        matched.append(dict(v, point=point, altitude=float(measured[1]), origin=origin,
                            stamp=int(view.step), location=tuple(pixel*1000./[w,h]),
                            distance=float(np.linalg.norm(point-origin)), fit=float(error)))
    if len(matched) == 1:
        return matched[0]


def fresh_selection(a, obs, view, key, item):
    from frame_binding import same_live_rgb
    import cv2
    if not isinstance(key,tuple) or key != (item.get('fid'),item.get('mid')):
        return False
    n = int(obs.step_count)
    src = item.get('source')
    if (item.get('step') != n or item.get('status') != 'waiting' or not src
            or sha256(src).hexdigest() != item.get('digest') or not view or view.step!=n):
        return False
    frame = a._cue_frames.get(key[0],{})
    if (frame.get('step') != n or frame.get('rgb')!=src or not frame.get('selected_overlay_hash')
            or not any(key[1] in ids for _,ids in frame.get('groups',[]))):
        return False
    bgr = cv2.imdecode(np.frombuffer(src,np.uint8),cv2.IMREAD_COLOR)
    return bgr is not None and same_live_rgb(bgr[:,:,::-1],view.rgb)


def useful_route(a,obs,job,v):
    from visual_approach import connected_route, simulate
    p=a._low_pose
    n=int(obs.step_count)
    room=min(int(obs.max_steps)-n,job['deadline']-n)
    if room<7 or not 1.85<v['distance']<7.4:
        return
    queued=job['path']
    if (np.linalg.norm(v['point']-job['point'])<1.
            or np.linalg.norm(v['origin']-p[:2])>.15):
        return
    plan=connected_route(a._low_map.cells,p,v['point'],a._obstacle_body_radius,room,
                         a._er_edges,job['stand'])
    if not plan:
        return
    path,goal,cost=plan
    if (not path or len(path)>len(queued) or len(path)>room-5
            or np.linalg.norm(goal-v['point'])>1.95):
        return
    end=list(simulate(p,path))[-1][:2]
    old=list(simulate(p,queued))[-1][:2]
    delta=end-v['point']
    dist=np.linalg.norm(delta)
    # At least one actionable step closer, on the observed face of the
    # surface. Do not exchange one path for another to the same usable view.
    if (not .5<dist<=1.95 or np.linalg.norm(old-v['point'])-dist<.25 or
            np.dot(delta,v['origin']-v['point'])<.5*dist*v['distance']):
        return
    return plan


def try_redirect(a,obs):
    n=int(obs.step_count)
    job=getattr(a,'_va_job',None)
    if (not job or job.get('kind')!='visual_bearing' or job.get('redirected')
            or not job.get('hint') or not job.get('path') or not job.get('used')
            or job['deadline']<=n or a._va_at==n or a._door_track or a._last_motion_failed
            or a._registered_leg() or not a._door_idle() or a._motion_protected(obs)
            or a._low_map.last_step!=n):
        return
    stamp=job['hint']['stamp']
    if not 0<n-stamp<=12 or stamp<getattr(a,'_area_cut',-1):
        return
    hints=[h for h in a._va_rays if h['stamp']==stamp]
    if len(hints)<2:
        return
    bundle=a._capture_geometry.get(n)
    options=[]
    counts=[0,0,0]
    for key,item in getattr(a,'_early_views',{}).items():
        if item.get('step')==n:
            counts[0]+=1
        if not fresh_selection(a,obs,bundle,key,item):
            continue
        counts[1]+=1
        v=bind(hints,bundle,item['box'],stamp)
        if v is None:
            continue
        counts[2]+=1
        plan=useful_route(a,obs,job,v)
        if plan is not None:
            options.append((plan,v,key))
    if counts[0]:
        a._route_log(obs,'visual_selection_check',source_step=stamp,
                     fresh=counts[0],bound_rgb=counts[1],matched=counts[2],
                     usable=len(options))
    if len(options)!=1:
        return
    (path,goal,cost),v,key=options[0]
    original=len(job['path'])
    # Keep the earlier evidence, original birth, consumed steps and deadline.
    # Never transfer the earlier path, its pose prediction or an action lease.
    job.update(point=v['point'].copy(),hint=v,goal=goal,path=path,expected=None,
               align=0,redirected=True)
    a._route_log(obs,'visual_selection_redirect',source_step=stamp,frame=key[0],
                 mask_id=key[1],old_remaining=original,actions=len(path),
                 route_m=round(float(cost),3),residual_m=round(v['fit'],4),
                 available=job['deadline']-n)


class _Redirect:
    def _va_step(self,obs):
        try_redirect(self,obs)
        return super()._va_step(obs)


def install(agent):
    if not isinstance(agent,_Redirect):
        agent.__class__=type('LiveSelectionAgent',(_Redirect,type(agent)),{})
    return agent
