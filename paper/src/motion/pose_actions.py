"""Build executable yaw/pitch alternatives for each reachable body position."""
import math

import numpy as np


STEP_ANGLE = math.pi/6
PITCH_GRID=(-45.,-15.,15.,45.)


def wrap(value):
    return math.remainder(value,math.tau)


def rotations(delta):
    return abs(round(wrap(delta)/STEP_ANGLE))


def align_action(live_yaw, live_pitch, target_yaw, target_pitch):
    yaw_error=wrap(target_yaw-live_yaw)
    if abs(yaw_error)>.55*STEP_ANGLE:
        return 2 if yaw_error>0 else 3
    pitch_error=target_pitch-live_pitch
    if abs(pitch_error)>16.5:
        return 4 if pitch_error>0 else 5
    return None


def local(vector,yaw,pitch):
    x,y,z=vector
    right=x*math.sin(yaw)-y*math.cos(yaw)
    forward=x*math.cos(yaw)+y*math.sin(yaw)
    return np.array([right,math.cos(pitch)*z-math.sin(pitch)*forward,
                     math.sin(pitch)*z+math.cos(pitch)*forward])


def path_cost(path,scale,initial_yaw):
    heading=initial_yaw
    turns=0
    length=0.
    for point,endpoint in zip(path,path[1:]):
        delta=np.asarray(endpoint)[:2]-np.asarray(point)[:2]
        distance=float(np.linalg.norm(delta))
        if distance<=1e-5:
            continue
        next_yaw=math.atan2(delta[1],delta[0])
        turns+=rotations(next_yaw-heading)
        heading=next_yaw
        length+=distance*scale
    return int(math.ceil(length/.25-1e-6))+turns,heading


def ray_support(depth,source_ray,end_in_source,focal):
    if depth is None:
        return 0.,0.
    rays=np.linspace(end_in_source,source_ray,19)[1:-3]
    z=rays[:,2]
    h,w=depth.shape
    x=np.rint(w*(.5+focal[0]*rays[:,0]/np.maximum(z,.05))).astype(int)
    y=np.rint(h*(.5-focal[1]*rays[:,1]/np.maximum(z,.05))).astype(int)
    inside=(z>.05)&(x>=0)&(y>=0)&(x<w)&(y<h)
    measured=np.zeros(len(z))
    measured[inside]=depth[y[inside],x[inside]]
    good=inside&np.isfinite(measured)&(measured>.1)
    return float(good.mean()),float((good&(measured+.12<z)).mean())


def orientation_rows(point,origin,target,source_yaw,source_pitch,body_yaw,body_pitch,
                     path,scale,remaining,focal,depth=None,*,allow_zero=False):
    center=np.r_[point,origin[2]]
    relative=target-center
    facing=math.atan2(relative[1],relative[0])
    target_heading=body_yaw+STEP_ANGLE*round(wrap(facing-body_yaw)/STEP_ANGLE)
    cost,travel_yaw=path_cost(path,scale,body_yaw)
    xyz=local((center-origin)*scale,source_yaw,source_pitch)
    source_ray=local((target-origin)*scale,source_yaw,source_pitch)
    supported,blocked=ray_support(depth,source_ray,xyz,focal)
    proposals=[]
    for offset in (0,-1,1):
        yaw=wrap(target_heading+offset*STEP_ANGLE)
        for pitch in PITCH_GRID:
            alignment=rotations(yaw-travel_yaw)+round(abs(pitch-body_pitch)/30.)
            required=cost+alignment
            if required>remaining or (required==0 and not allow_zero):
                continue
            r=math.radians(pitch)
            projected=local(relative*scale,yaw,r)
            if projected[2]<=.08:
                continue
            aux=[*xyz,math.sin(r),math.cos(r),math.sin(r-source_pitch),math.cos(r-source_pitch),
                 supported,blocked]
            proposals.append(dict(yaw=yaw,tilt=pitch,projected=projected.tolist(),aux=aux,
                                  relative_yaw=wrap(source_yaw-yaw),predicted_actions=required,
                                  alignment_actions=alignment))
    return proposals
