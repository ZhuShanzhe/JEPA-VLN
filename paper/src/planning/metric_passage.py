"""Short-range doorway alignment from RGB opening cues and the observed low-obstacle map."""
import heapq
import itertools
import math
import numpy as np

STEP=.25
TURN=math.pi/6

def unit(yaw):
    return np.array([-math.sin(yaw),math.cos(yaw)])

def gaps(cells,pose,rays,radius):
    """Test supported gaps between two collinear shoulders. Unknown space is not a doorway."""
    here=np.asarray(pose[:2])
    if not rays:return []
    walls=np.array([k for k,v in cells.items() if v>=4 and abs(k[0]*.1-here[0])<2.7 and abs(k[1]*.1-here[1])<2.7],float)*.1
    if len(walls)<4:return []
    def state(p):
        return cells.get((int(math.floor(p[0]*10+.500001)),int(math.floor(p[1]*10+.500001))),0)
    # Evaluate edge pairs at arbitrary wall orientations; both ends must have
    # measured support continuing away from the gap.
    hits=[]
    for j,a in enumerate(walls):
        d=walls[j+1:]-a
        lengths=np.linalg.norm(d,axis=1)
        for k in np.flatnonzero((lengths>=max(.54,2*radius+.27))&(lengths<=1.55)):
            width=lengths[k];b=walls[j+1+k];t=d[k]/width
            c=(a+b)/2
            if np.linalg.norm(c-here)>2.1:continue
            n=np.array([-t[1],t[0]])
            evidence=None
            for origin,direction,stamp in rays:
                vec=c-origin
                extent=np.linalg.norm(vec)
                if not .23<extent<4.5 or vec@direction<.91*extent:continue
                if abs(vec@n)<.27*extent:continue
                score=(vec@direction)/extent
                if evidence is None or score>evidence[0]: evidence=(score,stamp,1 if vec@n>0 else -1)
            if not evidence:continue
            n=n*evidence[2]
            side=(here-c)@n
            if side>.19:continue
            if not all(sum(any(state(base+sgn*t*u+n*v)>=4 for v in (0.,-.075,.075)) for u in (.1,.2,.3))>=2 for base,sgn in ((a,-1),(b,1))):continue
            if any(state(base+sgn*t*u)>=4 for base,sgn in ((a,1),(b,-1)) for u in (.1,.18)):continue
            line=[state(c+t*u) for u in np.linspace(-width*.5+.11,width*.5-.11,max(5,int(width/.075)))]
            if max(line)>=4 or sum(v==3 for v in line)<.65*len(line):continue
            zone=[state(c+n*v+t*u) for v in (-.2,-.1,0.,.1,.2,.3,.4,.5,.6) for u in (-radius-.04,0,radius+.04)]
            if max(zone)>=4 or zone.count(3)<.74*len(zone):continue
            if any(state(c+n*v)!=3 for v in (0,.2,.4,.6)):continue
            # Prefer alignment with the image, direct free-space support and easy access.
            quality=evidence[0]+.35*zone.count(3)/len(zone)-.1*np.linalg.norm(c-here)
            hits.append(dict(center=c,normal=n,tangent=t,width=float(width),source=evidence[1],score=float(quality)))
    out=[]
    for p in sorted(hits,key=lambda q:-q['score']):
        if not any(np.linalg.norm(p['center']-e['center'])<.38 for e in out):out.append(p)
    return out

def progress(portal,xy):
    v=np.asarray(xy[:2])-portal['center']
    return float(v@portal['normal']),abs(float(v@portal['tangent']))

def plan(cells,pose,portal,radius,*,deny=(),limit=14):
    """Search the actual 30-degree, 25-cm motion lattice, never teleport or cut corners."""
    start=np.array(pose[:2]);yaw=pose[2]
    c=portal['center'];n=portal['normal'];t=portal['tangent']
    goal=c+n*.64
    def metric(p):return float(np.linalg.norm(p-goal))
    def key(p,h):return (round(p[0]*25),round(p[1]*25),h%12)
    def get(p):return cells.get((math.floor(p[0]*10+.500001),math.floor(p[1]*10+.500001)),0)
    def safe(a,b,h):
        v=unit(yaw+h*TURN);side=np.array([v[1],-v[0]])*(radius+.05)
        for r in (.085,.165,.25,.35):
            p=a+v*r
            if get(p)!=3 or get(p+side)>=4 or get(p-side)>=4:return False
            d,l=progress(portal,p)
            if abs(d)<.18 and l>portal['width']/2-radius-.06:return False
        return True
    seq=itertools.count()
    q=[(0.,next(seq),0.,start,0,())];seen={}
    for _ in range(2200):
        if not q:break
        _,_,cost,p,h,path=heapq.heappop(q)
        state=key(p,h)
        if seen.get(state,1e9)<=cost:continue
        seen[state]=cost
        d,l=progress(portal,p)
        if d>=.52 and l<=min(.28,portal['width']/2-radius-.035):return path
        if len(path)>=limit:continue
        for cmd in (1,2,3):
            if cmd==1:
                if (h%12 in deny and 1 not in path):continue
                v=unit(yaw+h*TURN)
                xy=p+STEP*v
                if not safe(p,xy,h):continue
                newh=h
            else:
                if path and path[-1]+cmd==5:continue
                xy=p;newh=h+(1 if cmd==2 else -1)
            g=cost+1+(.12 if cmd!=1 else 0)
            if seen.get(key(xy,newh),1e9)<=g:continue
            # Encourage an approach toward the middle when the next move enters the jamb.
            d,l=progress(portal,xy)
            align=max(0.,1.-float(unit(yaw+newh*TURN)@n))
            heuristic=metric(xy)/STEP+.55*align+.45*l*(abs(d)<.42)
            heapq.heappush(q,(g+heuristic,next(seq),g,xy,newh,path+(cmd,)))
    return ()

def vertical_support(portal,frames,floor):
    """A floor-level gap between furniture is not necessarily a wall aperture."""
    c=portal['center'];n=portal['normal'];t=portal['tangent']
    width=portal['width']
    usable=[f for f in frames.values() if f.measured_pose is not None]
    if not usable:return False,0
    # Independent camera epochs, with the source frame included when available.
    sample=usable[::-4]
    if portal['source'] in frames and frames[portal['source']].measured_pose is not None:
        sample=[frames[portal['source']]]+[f for f in sample if f.step!=portal['source']]
    support=np.zeros((2,2),int)
    occlusion=0
    for f in sample:
        camera=f.measured_pose
        if np.linalg.norm(camera[[0,2],3]*[1,-1]-c)>5.:continue
        depth=f.metric_depth()
        h,w=depth.shape
        y,x=np.mgrid[2:h:6,2:w:6]
        z=depth[y,x]
        focal=.5*w/math.tan(math.radians(f.hfov)/2)
        world=np.stack([(x+.5-w/2)*z/focal,(y+.5-h/2)*z/focal,z],-1)@camera[:3,:3].T+camera[:3,3]
        dx=world[...,0]-c[0];dz=-world[...,2]-c[1]
        side=dx*t[0]+dz*t[1]
        height=world[...,1]-floor
        slab=(z>.12)&(np.abs(dx*n[0]+dz*n[1])<.13)
        for j,sign in enumerate((-1,1)):
            shoulder=slab&(side*sign>width/2-.10)&(side*sign<width/2+.28)
            for k,(lo,hi) in enumerate(((.55,.98),(1.13,1.58))):
                if np.count_nonzero(shoulder&(height>lo)&(height<hi))>=4:support[j,k]+=1
        if np.count_nonzero(slab&(abs(side)<min(.18,width*.23))&(height>.1)&(height<1.40))>=5:
            occlusion+=1
    return bool(support.min()>=2 and occlusion<2),int(support.min())

def source_rays(agent,steps):
    """Recheck RGB bearings from the bounded camera buffer in the low-map frame."""
    rays=[]
    for step in sorted(steps,reverse=True)[:10]:
        if step not in agent._door_cache:
            f=agent._capture_geometry.get(step)
            if f is None or f.measured_pose is None:continue
            pose=f.measured_pose
            if abs(pose[1,3]-agent._obstacle_camera_height-agent._low_floor)>.2:continue
            origin=np.array([pose[0,3],-pose[2,3]])
            yaw=math.atan2(-pose[0,2],-pose[2,2])
            try:offsets=list(agent._door_bearings(f.rgb,0,f.hfov))
            except (RuntimeError,EOFError,ValueError,TimeoutError,OSError):continue
            agent._door_cache[step]=[(origin,unit(yaw+a),step) for a in offsets]
        rays.extend(agent._door_cache[step])
    return rays

class MetricPassage:
    def _door_init(self,obs):
        tag=(obs.episode_id,id(self._low_map))
        if tag==getattr(self,'_door_tag',None):return
        self._door_tag=tag
        self._door_track=None
        self._door_cache={}
        self._door_until={}
        self._door_mark=-1
        self._door_cmd=None
        self._door_avoid=[]
        self._door_after=-1

    def _door_idle(self):
        return (self.mode=='explore' and self.target_instance_id is None and self.target_point is None
            and not self._approach and not self._adjusting and not self._scanning
            and not self._active_review and not self._adjust_owner and not self._inbox
            and not getattr(self,'_cue_ready_instances',()) and not getattr(self,'_returning',None) and not getattr(self,'_acquire_lease',None)
            and not getattr(self,'_early_return',None) and not self._explore_recovery_queue
            and not self._explore_recovery_stage and self._low_pose is not None
            and not self._leg_ready() and not self._probe_ready())

    def _door_close(self,obs,why):
        job=self._door_track
        good=why=='crossed'
        self._door_avoid.append((job['center'].copy(),int(obs.step_count)+(70 if good else 18)))
        self._door_until[job['source']]=int(obs.step_count)+(70 if good else 18)
        self._door_after=int(obs.step_count)+(10 if good else 3)
        self._route_log(obs,'passage_end',source=job['source'],reason=why,attempts=job['used'],forward=job['forward'])
        if good:
            room=self._room_state(obs)
            room.entry_pending=True
            self._p_signal=int(obs.step_count)
            self._p_flag=False
            self._p_wait=[]
        self._door_track=None
        self._door_cmd=None
        self._last_explore_plan=-10**9

    def _activate_frontier(self,obs,cluster,source):
        ok=super()._activate_frontier(obs,cluster,source)
        if ok:
            self._door_owner=(cluster.get('key'),cluster.get('observed'),int(obs.step_count),obs.episode_id)
        return ok

    def _door_find(self,obs):
        step=int(obs.step_count)
        if step<self._door_after or not self._p_pref(obs):return
        room=self._room_state(obs)
        active=self._active_frontier_key
        if not active or active[0]!='surveyed_opening_approach':return
        sources={int(row['observed']) for row in self._last_frontier_clusters
                 if row.get('key')==active and row.get('observed') is not None}
        owner=getattr(self,'_door_owner',None)
        if owner and owner[0]==active and owner[3]==obs.episode_id and owner[1] is not None:
            sources={int(owner[1])}
        sources={k for k in sources if self._door_until.get(k,0)<=step}
        if not sources:return
        rays=source_rays(self,sources)
        if not rays:return
        available=gaps(self._low_map.cells,self._low_pose,rays,self._obstacle_body_radius)
        for candidate in available:
            if any(until>step and np.linalg.norm(ctr-candidate['center'])<.62 for ctr,until in self._door_avoid):continue
            if progress(candidate,self._low_pose)[0]>.01:continue
            upright,views=vertical_support(candidate,self._capture_geometry,self._low_floor)
            if not upright:
                self._route_log(obs,'passage_missing_shoulders',source=candidate['source'],views=views)
                continue
            path=plan(self._low_map.cells,self._low_pose,candidate,self._obstacle_body_radius,limit=min(13,obs.max_steps-step))
            if not path:continue
            # The room cue is now owned by this short local route. Keep the
            # visual evidence queue, but retire stale follower anchors.
            self._door_track=dict(candidate,used=0,started=step,forward=0,last=None,deny=set(),watch=0,
                                  crossed_line=False)
            self._route_log(obs,'passage_start',source=candidate['source'],width=round(candidate['width'],2),
                            route=list(path),supported=len(available),rgb_rays=len(rays),height_views=views)
            self._p_leg=None
            self._p_guard=-1
            self._explore_follower=None
            self._active_frontier_key=None
            self._active_branch_key=None
            self._last_explore_plan=-10**9
            room.approach_goal=None
            self._paused_branch=None
            return
        self._route_log(obs,'passage_deferred',rgb_rays=len(rays),supported=len(available))
        self._door_after=step+2

    def _feed_frame(self,obs):
        result=super()._feed_frame(obs)
        self._door_init(obs)
        task=self._door_track
        if task is None or self._low_pose is None:return result
        step=int(obs.step_count)
        last=task['last']
        if last and last[0]+1==step:
            task['last']=None
            if obs.previous_action==1:
                distance=np.linalg.norm(np.asarray(self._low_pose[:2])-last[1])
                u,_=progress(task,last[1]);v,_=progress(task,self._low_pose)
                if u<=.01<v and .12<=distance<=.30:
                    hit=last[1]+np.clip(-u/(v-u),0.,1.)*(np.asarray(self._low_pose[:2])-last[1])
                    if progress(task,hit)[1]<task['width']/2-self._obstacle_body_radius:
                        task['crossed_line']=True
                if distance>=.12:
                    task['forward']+=1
                    task['deny'].clear()
                    task['watch']=0
                else:task['deny'].add(last[2])
            elif obs.previous_action!=last[3]:
                self._route_log(obs,'passage_yield',actual=int(obs.previous_action))
        d,w=progress(task,self._low_pose)
        if task['crossed_line'] and d>=.52 and w<=task['width']/2:
            self._door_close(obs,'crossed')
        elif step-task['started']>=24 or task['used']>=15 or task['watch']>=7:
            self._door_close(obs,'bounded_retry')
        return result

    def _door_action(self,obs):
        self._door_init(obs)
        if not self._door_idle() or self._last_motion_failed:return None
        step=int(obs.step_count)
        if self._door_mark==step:return self._door_cmd
        self._door_mark=step
        self._door_cmd=None
        if self._door_track is None:self._door_find(obs)
        job=self._door_track
        if job is None:return None
        pose=self._low_pose
        d,w=progress(job,pose)
        for _ in range(2):
            deny={(h-self._obstacle_heading)%12 for h in job['deny']}
            path=plan(self._low_map.cells,pose,job,self._obstacle_body_radius,deny=deny,limit=min(15-job['used'],obs.max_steps-step))
            if not path:break
            cmd=path[0]
            if cmd==1:
                from obstacle_detour import clearance_patch
                patch=clearance_patch(self._obstacle_depth,self._obstacle_camera_height,
                    math.radians(self._obstacle_down),self._room_camera_hfov,self._obstacle_body_radius,self._obstacle_body_height)
                state=self._can_move_heading(obs,patch,0)
                if state!='clear':
                    job['deny'].add(self._obstacle_heading)
                    self._route_log(obs,'passage_veto',reason=state,heading=self._obstacle_heading)
                    continue
            job['last']=(step,np.asarray(pose[:2]).copy(),self._obstacle_heading,cmd)
            job['used']+=1
            job['watch']+=1
            self._door_cmd=int(cmd)
            self._route_log(obs,'passage_command',action=cmd,remaining=len(path),source=job['source'],axial=round(d,3),side=round(w,3))
            return self._door_cmd
        self._door_close(obs,'no_safe_route')
        return None

    def _explore_follow(self,obs):
        action=self._door_action(obs)
        return action if action is not None else super()._explore_follow(obs)

    def _explore_action(self,obs):
        action=self._door_action(obs)
        return action if action is not None else super()._explore_action(obs)

    def _continue_exploration_branch(self,obs):
        action=self._door_action(obs)
        return action if action is not None else super()._continue_exploration_branch(obs)

    def _select_relook(self,obs,jobs):
        if getattr(self,'_door_track',None) and self._door_idle():
            # Finish the short crossing before starting another speculative look.
            # Active reviews, registration and reporting retain their owners.
            return None
        return super()._select_relook(obs,jobs)

    def _route_action(self,obs,slot):
        if slot=='explore' and getattr(self,'_door_track',None) and self._door_idle():return None
        return super()._route_action(obs,slot)

    def _p_blocked(self,row,step):
        if row.get('reason')=='surveyed_opening_approach' and getattr(self,'_door_until',{}).get(row.get('observed'),0)>step:return True
        return super()._p_blocked(row,step)

def install_passage(agent):
    if not isinstance(agent,MetricPassage):
        agent.__class__=type('PassageAgent',(MetricPassage,type(agent)),{})
