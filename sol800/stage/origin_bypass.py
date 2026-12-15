"""Local approach around a measured obstruction. Plan from registered RGB-D only."""
import math
import cv2
import numpy as np
from capture_geometry import camera_points

SCALE=50
C=210
ANGLES=np.arange(12)*np.pi/6
DELTA=np.stack([np.cos(ANGLES),np.sin(ANGLES)],axis=-1)*.25
OFFSETS=DELTA[:,None,:]*np.arange(1,11)[None,:,None]/10


def observed_clearance(frames,cam_height,body_height):
    live=frames[-1]
    p=math.radians(live.pitch_deg)
    grid=np.ones((2*C+1,2*C+1),np.uint8)
    for frame in frames[-9:]:
        if frame.component!=live.component:continue
        pose=np.linalg.inv(live.pose)@frame.pose
        q=camera_points(frame.bundle.metric_depth(),frame.bundle.hfov,4).reshape(-1,3)
        q=q[np.isfinite(q).all(axis=1)]
        x,y,z=(q@pose[:3,:3].T+pose[:3,3]).T
        level=cam_height+z*math.sin(p)-y*math.cos(p)
        keep=(level>.055)&(level<body_height+.035)
        i=np.rint((z[keep]*math.cos(p)+y[keep]*math.sin(p))*SCALE).astype(int)+C
        j=C-np.rint(x[keep]*SCALE).astype(int)
        ok=(i>=0)&(j>=0)&(i<=2*C)&(j<=2*C)
        grid[i[ok],j[ok]]=0
    return cv2.distanceTransform(grid,cv2.DIST_L2,5)/SCALE


def route(clearance,yaw,flat,radius,forbidden=()):
    # A 30-degree action changes yaw, never position. Unknown space is only
    # a hypothesis. Each individual translation must pass the native live check.
    goal=np.array([math.cos(math.radians(yaw)),math.sin(math.radians(yaw))])*flat
    beam=[(0.,0.,0.,0,())]
    best=None
    for depth in range(9):
        if not beam:break
        pts=np.asarray([[x,y] for _,x,y,_,_ in beam])
        samples=np.rint((pts[:,None,None,:]+OFFSETS[None,:,:,:])*SCALE).astype(int)+C
        free=clearance[samples[:,:,:,0],samples[:,:,:,1]].min(axis=-1)
        nxt={}
        for i,(cost,x,y,h,path) in enumerate(beam):
            for k in np.flatnonzero(free[i]>=radius+.02):
                k=int(k)
                if not path and k in forbidden:continue
                turn=(k-h+6)%12-6
                if path and abs(turn)>4:continue
                a,b=pts[i]+DELTA[k]
                d=float(math.hypot(goal[0]-a,goal[1]-b))
                c=cost+1+.50*abs(turn)+max(0.,.21-float(free[i,k]))*1.8
                seq=path+(k,)
                point=(round(a*10),round(b*10),k)
                rank=c+max(d-.78,0)*5.5
                if d<flat-.15 and (best is None or rank<best[0]):
                    best=(rank,seq,d)
                if d<.78:continue
                if point not in nxt or c<nxt[point][0]:nxt[point]=(c,float(a),float(b),k,seq)
        beam=sorted(nxt.values(),key=lambda v:v[0]+5.5*math.hypot(goal[0]-v[1],goal[1]-v[2]))[:64]
    if best is not None:return best[1]


def bypass(agent,obs,task,view):
    yaw,tilt,flat,_,_=view
    if (agent._last_motion_failed or agent._leg_ready() or agent._probe_ready()
        or flat<.55 or task['used']>=14):return
    step=int(obs.step_count)
    heading=agent._obstacle_heading
    if task.pop('side_pending',False):
        if obs.previous_action!=1:return
        # After each translation, plan from the achieved pose. Do not realign
        # to the object through the same obstacle the previous turn avoided.
        grid=observed_clearance(list(agent._metric_instance_camera.frames.values()),
                          agent._obstacle_camera_height,agent._obstacle_body_height)
        seq=route(grid,yaw,flat,agent._obstacle_body_radius)
        if not seq:return
        difference=(seq[0]*30-yaw+180)%360-180
        if abs(difference)<=16 and (seq[0]!=0 or agent._clearance(obs,0)=='clear'):return
        task.update(side_heading=(heading+seq[0])%12,side_origin=step,side_visited=set())
        agent._route_log(obs,'origin_bypass_plan',instance=task['iid'],offsets=list(seq))
    if 'side_heading' not in task:
        if abs(yaw)>16 or agent._obstacle_down<10 or agent._clearance(obs,0)!='blocked':return
        task['side_heading']=heading
        task['side_origin']=step
        task['side_visited']=set()
    if step-task['side_origin']>=9:
        task.pop('side_heading',None)
        return
    def issue(action,reason):
        task['used']+=1
        task['stale']=0
        agent._route_log(obs,'origin_bypass',instance=task['iid'],action=action,reason=reason,
                         heading=heading,destination=task.get('side_heading'),used=task['used'])
        return action
    for attempt in range(2):
        delta=(task['side_heading']-heading+6)%12-6
        if delta:return issue(2 if delta>0 else 3,'align_to_bypass')
        if agent._clearance(obs,0)=='clear' and agent._foot(0)!='blocked':
            agent._precision_clear=(obs.episode_id,step,heading)
            task.pop('side_heading',None)
            task['side_pending']=True
            return issue(1,'live_clear')
        task['side_visited'].add(heading)
        if attempt:break
        grid=observed_clearance(list(agent._metric_instance_camera.frames.values()),
                          agent._obstacle_camera_height,agent._obstacle_body_height)
        skip={(h-heading)%12 for h in task['side_visited']}
        seq=route(grid,yaw,flat,agent._obstacle_body_radius,skip)
        if not seq:break
        task['side_heading']=(heading+seq[0])%12
        agent._route_log(obs,'origin_bypass_plan',instance=task['iid'],offsets=list(seq))
    task.pop('side_heading',None)
