"""Episode-only exit evidence in the observed, metric, low-obstacle frame."""
import heapq
import itertools
import math
import cv2
import numpy as np
from metric_passage import unit, STEP, TURN
from obstacle_detour import clearance_patch

def key(p):
    return (math.floor(10*p[0]+.500001),math.floor(10*p[1]+.500001))

def route(cells,pose,goal,radius,limit=32,deny=()):
    """A* in actual movement increments. No plans through unseen floor."""
    x,y,yaw=pose
    gx,gy=goal
    vectors=[(-math.sin(yaw+i*TURN),math.cos(yaw+i*TURN)) for i in range(12)]
    lane=radius+.055
    get=cells.get
    def state(x,y):return get((math.floor(x*10+.500001),math.floor(y*10+.500001)),0)
    def clear(x,y,u,v):
        for r in (.085,.17,.25,.34):
            a=x+r*u;b=y+r*v
            if state(a,b)!=3 or state(a+lane*v,b-lane*u)>=4 or state(a-lane*v,b+lane*u)>=4:return False
        return True
    q=[(0.,0,0.,x,y,0,())];seen={};counter=itertools.count(1)
    for _ in range(6000):
        if not q:return ()
        _,_,cost,x,y,h,path=heapq.heappop(q)
        k=round(x*14),round(y*14),h
        if seen.get(k,1.e6)<=cost:continue
        seen[k]=cost
        if math.hypot(x-gx,y-gy)<.23:return path
        if len(path)>=limit:continue
        for a in (1,2,3):
            if a==1:
                u,v=vectors[h]
                if (h in deny and 1 not in path) or not clear(x,y,u,v):continue
                xx,yy,hh=x+STEP*u,y+STEP*v,h
            else:
                if path and path[-1]+a==5:continue
                xx,yy,hh=x,y,(h+(1 if a==2 else -1))%12
            g=cost+(1. if a==1 else 1.10)
            if seen.get((round(xx*14),round(yy*14),hh),1.e6)<=g:continue
            dist=math.hypot(gx-xx,gy-yy)
            u,v=vectors[hh]
            rank=g+1.32*dist/STEP+1.18*(1.-((gx-xx)*u+(gy-yy)*v)/max(.001,dist))
            heapq.heappush(q,(rank,next(counter),g,xx,yy,hh,path+(a,)))
    return ()

class ExitMemory:
    def __init__(self):
        self.rays={};self.visited=set();self.failures=[];self.used=set()
        self.leg=None;self.next_pick=0;self.at=-1;self.answer=None;self.recent=[]
    def summary(self):
        return dict(frames=len(self.rays),rays=sum(map(len,self.rays.values())),cells=len(self.visited),
                    oldest=min(self.rays,default=None),suppressed=len(self.failures))
    def save(self,step,pose,angles):
        if not angles or pose is None:return
        pos=np.array(pose[:2])
        self.rays[step]=[(pos.copy(),unit(pose[2]+a),step) for a in angles if np.isfinite(a)]
    def visit(self,pose):
        self.visited.add(key(pose))
    def stamp(self,cells,p):
        x,y=key(p)
        return {(i,j) for i in range(x-10,x+11) for j in range(y-10,y+11) if cells.get((i,j))==3}
    def retire(self,cells,goal,step,reason):
        stamp=self.stamp(cells,goal)
        record=next((k for k in self.failures if np.linalg.norm(k[0]-goal)<.85),None)
        n=1 if record is None else record[3]+1
        if record is not None:self.failures[:]=[item for item in self.failures if item is not record]
        until=step+min(80,24*n) if n==1 else math.inf
        self.failures.append((np.array(goal),stamp,until,n,reason))
    def blocked(self,cells,goal,step):
        for center,stamp,until,n,why in self.failures:
            if step<until and np.linalg.norm(np.subtract(center,goal))<.85 and len(self.stamp(cells,center)-stamp)<32:return True
        return False
    def behind(self,cells,portal):
        """Require a connected, unvisited landing beyond the opening, not a gap into our trail."""
        c=portal['center'];n=portal['normal'];t=portal['tangent']
        prior=np.array(list(self.visited),float).reshape(-1,2)*.1
        xs=[]
        for d in np.arange(.3,1.81,.1):
            strip=[c+d*n+s*t for s in np.arange(-.30,.301,.1)]
            if any(cells.get(key(q),0)!=3 for q in strip[2:5]):break
            if d>=.59:xs.extend(q for q in strip if cells.get(key(q),0)==3)
        if not xs:return False
        pts=np.array(xs)
        novel=np.ones(len(xs),bool) if not len(prior) else (np.linalg.norm(pts[:,None]-prior,axis=-1).min(1)>.68)
        return bool(novel.sum()>=20 and ((pts[novel]-c)@n).max()>=.98)
    def options(self,cells,pose,radius,step):
        if not self.visited or not cells:return []
        # Connected footprint and clearance. Unknown cells score possible information only,
        # never as navigable or as a proposed waypoint.
        xy=np.array(list(cells),int)
        origin=xy.min(0)-12
        size=xy.max(0)-origin+13
        if size.max()>2400:return []
        grid=np.zeros(tuple(size),np.uint8)
        grid[tuple((xy-origin).T)]=list(cells.values())
        wall_dist=cv2.distanceTransform((grid<4).astype(np.uint8),cv2.DIST_L2,5)
        free=(grid==3)&(wall_dist>radius*10+.4)
        start=tuple(np.array(key(pose))-origin)
        if not all(0<=x<n for x,n in zip(start,size)):return []
        free[start]=True
        _,labels=cv2.connectedComponents(free.astype(np.uint8),connectivity=4)
        valid=labels==labels[start]
        visits=np.ones_like(grid)
        v=np.array(list(self.visited),int)-origin
        v=v[((v>=0)&(v<size)).all(1)]
        visits[tuple(v.T)]=0
        clearance=cv2.distanceTransform(visits,cv2.DIST_L2,5)*.1
        unseen=valid&(clearance>.78)
        # Cluster free space that has yet to be entered, across all older views.
        count,clusters,stats,_=cv2.connectedComponentsWithStats(unseen.astype(np.uint8),connectivity=4)
        boundary=(grid<3).astype(np.float32)
        edge=cv2.boxFilter(boundary,-1,(11,11))
        area=cv2.boxFilter(unseen.astype(np.float32),-1,(13,13))
        out=[];allrays=[item for views in self.rays.values() for item in views]
        for i in range(1,count):
            mass=int(stats[i,cv2.CC_STAT_AREA])
            if mass<32:continue
            idx=np.argwhere((clusters==i)&(clearance>1.04)&(wall_dist>=radius*10+1.35)&(area>.16))
            if not len(idx):continue
            pts=(idx+origin)*.1
            history=clearance[tuple(idx.T)]
            near=np.linalg.norm(pts-np.asarray(pose[:2]),axis=1)
            supports=np.zeros(len(pts));which=np.full(len(pts),-1,int)
            for start0,ray,src in allrays:
                rel=pts-start0
                distance=np.linalg.norm(rel,axis=1)
                cosine=(rel@ray)/np.maximum(.1,distance)
                ok=(cosine>.88)&(distance<5.5)&(distance>.5)
                supports[ok]+=np.clip((cosine[ok]-.88)/.12,.0,1.)
                which[ok]=src
            score=(1.50*np.minimum(history,3.5)+1.5*np.minimum(edge[tuple(idx.T)],.4)
                    +area[tuple(idx.T)]+.9*np.minimum(supports/2,1)+.16*np.minimum(wall_dist[tuple(idx.T)],5)
                    +.5*min(mass/150,1)-.23*near)
            for j in np.argsort(-score):
                q=pts[j]
                if any(np.linalg.norm(q-k['goal'])<1.05 for k in out):continue
                if self.blocked(cells,q,step):continue
                out.append(dict(goal=q,source=int(which[j]),mass=mass,novel=round(float(history[j]),2),
                                utility=round(float(score[j]),3),support=round(float(supports[j]),2)))
                if len(out)>=24:break
        return sorted(out,key=lambda a:-a['utility'])
    def choose(self,cells,pose,radius,step,remaining,edges=()):
        fallback=None
        for opt in self.options(cells,pose,radius,step)[:10]:
            path=route(cells,pose,opt['goal'],radius,limit=min(38,remaining))
            if path:
                job=dict(**opt,started=step,path=path,used=0,denied=set(),stale=0,last=None,
                            origin=np.array(pose[:2]),wait=0)
                from evidence_rooms import cut_plane
                pt=np.array(pose[:2]);yaw=pose[2];reenter=False
                for cmd in path:
                    yaw+=TURN*((cmd==2)-(cmd==3))
                    if cmd!=1:continue
                    nxt=pt+STEP*unit(yaw)
                    if any(cut_plane(e,pt,nxt) for e in edges):reenter=True;break
                    pt=nxt
                if not reenter:return job
                if fallback is None:fallback=job
        return fallback

    def tick(self,cells,pose,radius,step,remaining,check):
        job=self.leg
        if job is None:return None,'idle'
        q=np.array(pose[:2]);last=job['last']
        if last is not None:
            # An intervening review or a guard substitution invalidates the action suffix.
            ts,expected,heading=last
            if step!=ts+1 or np.linalg.norm(q-expected)>.07 or abs(math.remainder(pose[2]-heading,math.tau))>.10:
                job['path']=()
                if step==ts+1 and job.get('cmd')==1:
                    job['denied'].add(int(round(pose[2]/TURN))%12)
            elif job.get('cmd')==1:
                job['stale']=0;job['denied'].clear()
            job['last']=None
        reason=None
        if np.linalg.norm(q-job['goal'])<=.23:reason='reached_observation_site'
        elif job['used']>=42 or job['stale']>=8 or remaining<=0 or step-job['started']>65:reason='bounded_attempt'
        else:
            for _ in range(3):
                if not job['path']:
                    k=int(round(pose[2]/TURN))%12
                    job['path']=route(cells,pose,job['goal'],radius,limit=min(42-job['used'],remaining),
                                      deny={(d-k)%12 for d in job['denied']})
                    if not job['path']:break
                cmd=job['path'][0]
                if cmd==1 and check()!='clear':
                    job['denied'].add(int(round(pose[2]/TURN))%12)
                    job['path']=();continue
                job['path']=job['path'][1:]
                job['last']=(step,q+STEP*unit(pose[2]) if cmd==1 else q,pose[2]+TURN*((cmd==2)-(cmd==3)))
                job['used']+=1;job['cmd']=cmd;job['stale']+=1
                return cmd,'follow'
            reason='live_clearance_unavailable'
        self.retire(cells,job['goal'],step,reason)
        self.leg=None
        self.next_pick=step+(4 if reason=='reached_observation_site' else 1)
        return None,reason

class ObservationArchive:
    def _observe_low_obstacles(self,obs):
        super()._observe_low_obstacles(obs)
        if getattr(self,'_xm_floor',None) is not self._low_map:
            self._xm_floor=self._low_map
            self._xm=ExitMemory()
        if self._low_pose is not None:self._xm.visit(self._low_pose)

    def _observe_openings(self,obs,room):
        self._xm_source=int(obs.step_count)
        try:return super()._observe_openings(obs,room)
        finally:self._xm_source=None

    def _door_bearings(self,rgb,yaw,hfov):
        values=list(super()._door_bearings(rgb,yaw,hfov))
        stamp=getattr(self,'_xm_source',None)
        if stamp is not None and self._low_pose is not None and abs(yaw)<1.e-5:
            self._xm.save(stamp,self._low_pose,values)
        return iter(values)

class ExitPolicy:
    def _xm_clear(self):
        patch=clearance_patch(self._obstacle_depth,self._obstacle_camera_height,
            math.radians(self._obstacle_down),self._room_camera_hfov,self._obstacle_body_radius,self._obstacle_body_height)
        return self._can_move_heading(self._last_observation,patch,0)

    def _xm_free_leg(self):
        self._p_leg=None;self._p_guard=-1;self._explore_follower=None
        self._active_branch_key=self._active_frontier_key=None
        self._last_explore_plan=-10**9

    def _door_find(self,obs):
        # Keep the existing short passage controller and its own physical safety checks.
        self._door_cache.update(self._xm.rays)
        super()._door_find(obs)
        job=self._door_track
        if not job or job.get('backtracking'):return
        m=self._xm;step=int(obs.step_count)
        if m.blocked(self._low_map.cells,job['center'],step) or not m.behind(self._low_map.cells,job):
            self._route_log(obs,'exit_landing_rejected',source=job['source'])
            self._door_close(obs,'no_unvisited_landing')

    def _door_close(self,obs,why):
        job=self._door_track
        if job and not job.get('backtracking') and why!='crossed':
            self._xm.retire(self._low_map.cells,job['center'],int(obs.step_count),why)
        return super()._door_close(obs,why)

    def _door_action(self,obs):
        self._door_init(obs)
        if self._door_track is not None:return super()._door_action(obs)
        if not self._door_idle() or self._last_motion_failed:return None
        mem=self._xm;step=int(obs.step_count)
        if mem.at==step:return mem.answer
        if not mem.leg and (step<mem.next_pick or not self._p_pref(obs)):return super()._door_action(obs)
        mem.at=step;mem.answer=None
        if not mem.leg:
            available=self._low_map.cells
            job=mem.choose(available,self._low_pose,self._obstacle_body_radius,step,obs.max_steps-step,
                           edges=self._er_edges)
            if not job:
                mem.next_pick=step+4
                self._route_log(obs,'exit_search_no_new_path',**mem.summary())
                mem.answer=super()._door_action(obs)
                return mem.answer
            mem.leg=job
            self._xm_free_leg()
            self._paused_branch=None
            self._room_state(obs).approach_goal=None
            self._route_log(obs,'exit_search_commit',source=job['source'],support=job['support'],
                            unvisited_cells=job['mass'],novel_m=job['novel'],steps=len(job['path']),**mem.summary())
        job=mem.leg
        cmd,why=mem.tick(self._low_map.cells,self._low_pose,self._obstacle_body_radius,step,
                         obs.max_steps-step,self._xm_clear)
        mem.answer=cmd
        if cmd is not None:
            self._route_log(obs,'exit_search_action',action=cmd,remaining=len(job['path']),source=job['source'])
            return cmd
        self._route_log(obs,'exit_search_end',reason=why,used=job['used'],source=job['source'],
                        displacement=round(float(np.linalg.norm(np.asarray(self._low_pose[:2])-job['origin'])),3))
        self._xm_free_leg()
        if why=='reached_observation_site':
            self._room_state(obs).entry_pending=True
            self._p_signal=step;self._p_flag=False
        return None

    def _select_relook(self,obs,jobs):
        # Keep speculative jobs queued during a short navigation leg, never defer
        # a registered target or an active review. Release at regular checkpoints.
        m=getattr(self,'_xm',None)
        if m and m.leg and self._door_idle() and m.leg['used']%9!=0:return None
        return super()._select_relook(obs,jobs)

    def _route_action(self,obs,slot):
        if slot=='explore' and self._xm.leg and self._door_idle():return None
        return super()._route_action(obs,slot)

    def _p_blocked(self,row,step):
        if row.get('reason') in ('surveyed_opening_approach','surveyed_passage'):
            m=getattr(self,'_xm',None)
            src=row.get('observed')
            if m and src is not None and any(z[0]==src and z[1]>step for z in m.recent):return True
        return super()._p_blocked(row,step)

    def _p_drop(self,obs,reason):
        owner=getattr(self,'_door_owner',None)
        if owner and owner[0]==self._active_frontier_key and owner[1] is not None:
            self._xm.recent.append((owner[1],int(obs.step_count)+24))
        return super()._p_drop(obs,reason)

def install_observer(agent):
    agent.__class__=type('ExitObserver',(ObservationArchive,type(agent)),{})

def install_search(agent):
    agent.__class__=type('ExitSearchAgent',(ExitPolicy,type(agent)),{})
