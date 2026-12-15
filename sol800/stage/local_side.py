"""Select reachable, unvisited viewpoints on the landing side of an inferred entry."""
import numpy as np
from exit_memory import route,STEP,TURN,unit

def inward(poses,step,start):
    def xy(p):return np.array([p[0,3],-p[2,3]],float)
    if step not in poses:return
    home=xy(poses[step])
    for i in range(step-1,max(start-1,step-20),-1):
        if i not in poses:return
        d=home-xy(poses[i])
        if np.linalg.norm(d)>=1.1:return home,d/np.linalg.norm(d)

def on_side(site,pose,path):
    origin,axis=site
    q=np.array(pose[:2],float)
    a=pose[2]
    for cmd in path:
        a+=TURN*((cmd==2)-(cmd==3))
        if cmd==1:
            q+=STEP*unit(a)
            if (q-origin)@axis < -.48:return False
    return True

def local_goal(mem,cells,pose,radius,step,remaining,site):
    if site is None or remaining<4:return
    origin,axis=site
    candidates=[]
    for o in mem.options(cells,pose,radius,step):
        q=o['goal']
        delta=(q-origin)@axis
        length=np.linalg.norm(q-np.array(pose[:2]))
        if delta<-.42 or length>4.5:continue
        path=route(cells,pose,q,radius,limit=min(22,remaining))
        if not path or not on_side(site,pose,path):continue
        utility=o['utility']+.32*min(delta,2)-.10*len(path)
        candidates.append((utility,o,path))
    if not candidates:return
    _,o,path=max(candidates,key=lambda x:x[0])
    return dict(**o,started=step,path=path,used=0,denied=set(),stale=0,last=None,
                origin=np.array(pose[:2]),wait=0,local_extension=True)

class Landing:
    def _area_begin(self,obs,why,arrived=False):
        before=getattr(self,'_area_cut',-1)
        super()._area_begin(obs,why,arrived)
        self._site=None
        if not arrived:return
        n=int(obs.step_count)
        site=inward(self._er_poses,n,max(before,0))
        if site is None:return
        self._site=site
        self._site_count=0
        self._site_tried=-1
        self._site_steps=0
        # Do not keep a candidate behind the crossing line simply because
        # the camera that observed it was within a metre of this station.
        origin,axis=site
        for i in range(n-1,self._area_cut-1,-1):
            pt=self._er_poses.get(i)
            if pt is None or (np.array([pt[0,3],-pt[2,3]])-origin)@axis<-.42:
                self._area_cut=i+1
                self._scope_frontiers()
                self._area_sweep(obs)
                self._scope_instances(obs)
                break
        self._route_log(obs,'landing_context',before=self._area_cut)

    def _advance_landing(self,obs):
        mem=self._xm
        step=int(obs.step_count)
        if (self._site is None or self._site_count>=3 or self._site_steps>=30
                or step-self._area_entry>=50 or self._site_tried==step
                or mem.leg or self._door_track or not self._door_idle() or self._last_motion_failed):
            return
        self._site_tried=step
        job=local_goal(mem,self._low_map.cells,self._low_pose,self._obstacle_body_radius,
                       step,min(30-self._site_steps,obs.max_steps-step),self._site)
        if not job:return
        self._site_count+=1
        mem.leg=job
        mem.at=-1
        self._xm_free_leg()
        self._paused_branch=self._selected_branch=None
        self._route_log(obs,'landing_explore_start',steps=len(job['path']),nearby_cells=job['mass'],
                        novel_m=job['novel'],source=job['source'])
        return self._follow_landing(obs)

    def _follow_landing(self,obs):
        mem=self._xm
        step=int(obs.step_count)
        if mem.at==step:return mem.answer
        if not self._door_idle() or self._last_motion_failed:return
        mem.at=step
        job=mem.leg
        cmd,why=mem.tick(self._low_map.cells,self._low_pose,self._obstacle_body_radius,
                         step,min(30-self._site_steps,obs.max_steps-step),self._xm_clear)
        if cmd is not None and (self._site is None or not on_side(self._site,self._low_pose,[cmd])):
            why='return_across_entry'
            mem.retire(self._low_map.cells,job['goal'],step,why)
            mem.leg=None
            cmd=None
        mem.answer=cmd
        if cmd is not None:
            self._site_steps+=1
            self._route_log(obs,'landing_explore_action',action=cmd,remaining=len(job['path']))
            return cmd
        self._xm_free_leg()
        self._p_signal=step;self._p_flag=False
        self._route_log(obs,'landing_explore_end',reason=why,used=job['used'],
                        displacement=round(float(np.linalg.norm(np.asarray(self._low_pose[:2])-job['origin'])),3))
        return None

    def _door_action(self,obs):
        self._area_init(obs)
        if getattr(self,'_site_tag',None)!=self._area_tag:
            self._site=None
            self._site_tag=self._area_tag
        mem=self._xm
        step=int(obs.step_count)
        if mem.at==step and mem.answer is not None and self._door_idle():return mem.answer
        if mem.leg and mem.leg.get('local_extension'):
            return self._follow_landing(obs)
        if self._site is not None and not mem.leg and not self._door_track:
            act=self._advance_landing(obs)
            if act is not None:return act
        before=mem.leg
        result=super()._door_action(obs)
        if result is None and before and not mem.leg and self._site is not None:
            return self._advance_landing(obs)
        return result

def install_landing(agent):
    if not isinstance(agent,Landing):
        agent.__class__=type('LandingAgent',(Landing,type(agent)),{})
