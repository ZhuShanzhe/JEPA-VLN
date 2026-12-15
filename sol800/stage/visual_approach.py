"""Receding RGB-D path to a likely viewing area. Hints cannot authorize reports."""
import math
import numpy as np
import cv2,heapq,itertools
from exit_memory import key,unit,STEP,TURN
from metric_instance_geometry import transform_point,camera_matrix

def bearing_hint(bundle,xy,box):
    if bundle is None or bundle.measured_pose is None or xy is None or box is None or len(xy)!=2 or len(box)!=4:return
    u,v=map(float,xy)
    l,t,r,b=map(float,box)
    if not(0<=l<r<=1 and 0<=t<b<=1 and 0<=u<1000 and 0<=v<1000):return
    if (r-l)*(b-t)>.018:return
    z=bundle.metric_depth()
    h,w=z.shape
    a=int(l*w);c=int(t*h);d=int(math.ceil(r*w));e=int(math.ceil(b*h))
    x,y=int(u*w/1000.),int(v*h/1000.)
    patch=z[max(c,y-5):min(e,y+6),max(a,x-5):min(d,x+6)]
    good=patch[np.isfinite(patch)&(patch>.18)&(patch<7.4)]
    if good.size<6:return
    # A small visible foreground surface in front of an unrelated background is
    # a direction hypothesis. Never use it for a measured instance anchor.
    front=np.quantile(good,.20)
    same=good[abs(good-front)<max(.08,.04*front)]
    if len(same)<max(.20*len(good),4):return
    z=float(np.median(same))
    ray=np.linalg.solve(camera_matrix(bundle.hfov),np.array([u*w/1000,v*h/1000,1.]))
    world=transform_point(bundle.measured_pose,ray*z)
    point=world[[0,2]]*np.array([1.,-1.])
    origin=bundle.measured_pose[[0,2],3]*np.array([1.,-1.])
    distance=float(np.linalg.norm(point-origin))
    if not 1.85<distance<7.4:return
    return dict(point=point,origin=origin,stamp=bundle.step,altitude=float(world[1]),distance=distance,
                location=(u,v),quality=round(len(same)/len(good),3))

def field(cells,pose,point,radius,stand=1.20):
    if len(cells)<20:return
    ij=np.array(list(cells),int);offset=ij.min(0)-6;extent=ij.max(0)-offset+7
    if max(extent)>1800:return
    grid=np.zeros(tuple(extent),np.uint8)
    grid[tuple((ij-offset).T)]=list(cells.values())
    here=tuple(np.array(key(pose))-offset)
    if min(here)<0 or not all(a<b for a,b in zip(here,extent)):return
    clear=cv2.distanceTransform((grid<4).astype('uint8'),cv2.DIST_L2,5)
    free=(grid==3)&(clear>radius*10+.05)
    free[here]=1
    _,lbl=cv2.connectedComponents(free.astype('uint8'),connectivity=4)
    ok=lbl==lbl[here]
    idx=np.argwhere(ok)
    if len(idx)<9:return
    pts=(idx+offset)*.1
    dist=np.linalg.norm(pts-point,axis=1)
    margin=clear[tuple(idx.T)]
    # Stop short of the predicted surface. Allow intermediate known floor
    # at a bend rather than assuming the direct line is walkable.
    scores=np.maximum(dist-stand,0.)+np.maximum(stand-dist,0.)*1.6+.15*np.maximum(0.,2.8-margin)
    center=tuple(idx[np.argmin(scores)])
    g=np.full(grid.shape,np.inf)
    g[center]=0.
    q=[(0.,*center)]
    while q:
        val,x,y=heapq.heappop(q)
        if val>g[x,y]:continue
        for dx,dy in ((1,0),(0,1),(-1,0),(0,-1),(1,1),(-1,-1),(1,-1),(-1,1)):
            i,j=x+dx,y+dy
            if not ok[i,j] or (dx and dy and not (ok[i,y] and ok[x,j])):continue
            d=val+(.1414 if dx and dy else .1)+.012*max(0.,2.7-clear[i,j])
            if d>=g[i,j]:continue
            g[i,j]=d
            heapq.heappush(q,(d,i,j))
    return g,clear,offset,np.array(center+offset)*.1,float(g[here])

def path_for(cells,pose,point,radius,denied=(),limit=45,stand=1.20):
    state=field(cells,pose,point,radius,stand)
    if not state:return (),None,None
    g,clear,offset,goal,initial=state
    if initial<.22 or not math.isfinite(initial):return (),goal,initial
    x,y,yaw=pose
    vectors=[(-math.sin(yaw+i*TURN),math.cos(yaw+i*TURN)) for i in range(12)]
    ox,oy=map(int,offset)
    def ij(x,y):return math.floor(10*x+.500001)-ox,math.floor(10*y+.500001)-oy
    heap=[(0.,0,0.,x,y,0,())];costs={};seq=itertools.count(1)
    best=(initial,())
    for _ in range(10500):
        if not heap:break
        _,_,cost,x,y,h,path=heapq.heappop(heap)
        k=(round(x*28),round(y*28),h)
        if costs.get(k,1e8)<=cost:continue
        costs[k]=cost
        here=g[ij(x,y)]
        if here<best[0]:best=(here,path)
        if here<.25:return path,goal,initial
        if len(path)>=limit:continue
        for a in (1,2,3):
            if a==1:
                u,v=vectors[h]
                if h in denied and 1 not in path:continue
                if not all(math.isfinite(g[ij(x+r*u,y+r*v)]) for r in (.065,.125,.19,.25)):continue
                xx,yy,hh=x+STEP*u,y+STEP*v,h
            else:
                if path and path[-1]+a==5:continue
                xx,yy,hh=x,y,(h+(1 if a==2 else -1))%12
            i,j=ij(xx,yy)
            cost1=cost+(1 if a==1 else 1.05)+.12*max(0.,2.4-clear[i,j])
            if costs.get((round(xx*28),round(yy*28),hh),1e8)<=cost1:continue
            value=cost1+1.23*g[i,j]/STEP
            heapq.heappush(heap,(value,next(seq),cost1,xx,yy,hh,path+(a,)))
    return (best[1] if best[0]<initial-.42 else ()),goal,initial

from pose_actions import align_action
from evidence_rooms import cut_plane
from frame_binding import same_live_rgb

def paired(samples,now,cut):
    recent=[a for a in samples if max(now-12,cut)<=a['stamp']<=now]
    out=[]
    for a in recent:
        if a['quality']<.5:continue
        for b in recent:
            if a is b:continue
            gap=np.linalg.norm(a['point']-b['point'])
            multi=(a['stamp']!=b['stamp'] and np.linalg.norm(a['origin']-b['origin'])>.28 and gap<.40)
            joint=(a['stamp']==b['stamp'] and .32<gap<1.7 and abs(a['altitude']-b['altitude'])<.50 and
                   abs(a['distance']-b['distance'])<1.05 and np.linalg.norm(np.subtract(a['location'],b['location']))>42)
            if (multi or joint) and b['quality']>=.35:
                out.append((a['quality']+.03*(a['stamp']-now)-.0004*abs(a['location'][0]-500),a))
    return max(out,key=lambda x:x[0])[1] if out else None

def simulate(pose,path):
    x,y,yaw=pose
    for a in path:
        if a==1:
            x-=STEP*math.sin(yaw);y+=STEP*math.cos(yaw)
        else:yaw+=(int(a==2)-int(a==3))*TURN
        yield np.array([x,y,yaw])

def connected_route(cells,pose,point,radius,remain,edges,stand):
    path,goal,cost=path_for(cells,pose,point,radius,limit=min(48,remain-5),stand=stand)
    if not path or len(path)>remain-5 or goal is None:return
    prev=np.array(pose[:2])
    for pp in simulate(pose,path):
        if any(cut_plane(edge,prev,pp[:2]) for edge in edges):return
        prev=pp[:2]
    if np.linalg.norm(prev-goal)>.38:return
    return path,goal,cost

def frontier(mem,cells,pose,radius,now,remain,edges,site,tried):
    # Densely observed free floor, with substantial distance from the trajectory.
    options=mem.options(cells,pose,radius,now)
    candidates=[o for o in options if o['mass']>=140 and o['novel']>=2.25 and
        not any(np.linalg.norm(o['goal']-old)<1.3 for old in tried) and
        (site is None or (o['goal']-site[0])@site[1]>=-.25)]
    candidates.sort(key=lambda o:(min(o['mass'],400),o['novel'],o['utility']),reverse=True)
    for o in candidates[:4]:
        data=connected_route(cells,pose,o['goal'],radius,remain,edges,.15)
        if data is None:continue
        if np.linalg.norm(data[1]-o['goal'])>.68:continue
        return data,o

class VisualApproach:
    def _va_init(self,obs):
        self._area_init(obs)
        if getattr(self,'_va_tag',None)==self._area_tag:return
        self._va_tag=self._area_tag
        self._va_job=None;self._va_rays=[];self._va_tried=[]
        self._va_next=-1;self._va_at=-1;self._va_answer=None
        self._va_origin=-1
        self._va_last=None

    def _area_begin(self,obs,why,arrived=False):
        self._va_init(obs)
        if self._va_job:self._va_close(obs,'area_changed')
        if not arrived:
            self._va_origin=int(obs.step_count)
            self._va_rays.clear()
        super()._area_begin(obs,why,arrived)
        if arrived:
            self._va_next=int(obs.step_count)
            # Keep only a projected bearing obtained in transit and still ahead.
            # Never import an old image job, object claim or follower endpoint.
            site=self._site
            self._va_rays=[v for v in self._va_rays if v['stamp']>=self._va_origin
                           and v['stamp']>=int(obs.step_count)-12 and
                           (v['stamp']>=self._area_cut or
                            (site is not None and (v['point']-site[0])@site[1]>.20))]

    def _store_relook_hint(self,obs,job,hint,rgb,overlay=None):
        super()._store_relook_hint(obs,job,hint,rgb,overlay)
        self._va_init(obs)
        fid=job['fid']
        ts=self._geometry_frame_steps.get(fid,self._cue_frames.get(fid,{}).get('step',job.get('step')))
        bundle=self._capture_geometry.get(ts)
        if bundle is None or ts<self._area_cut or int(obs.step_count)-ts>12:return
        src=cv2.imdecode(np.frombuffer(rgb,np.uint8),cv2.IMREAD_COLOR)
        if src is None or not same_live_rgb(cv2.cvtColor(src,cv2.COLOR_BGR2RGB),bundle.rgb):return
        v=bearing_hint(bundle,hint.get('xy'),hint.get('box'))
        if v is None:return
        self._va_rays=[a for a in self._va_rays if ts-a['stamp']<=22][-23:]+[v]
        self._route_log(obs,'approach_ray_saved',source_step=int(ts),frame=fid,range_m=round(v['distance'],2),quality=v['quality'])

    def _va_close(self,obs,why):
        j=self._va_job
        if j is None:return
        step=int(obs.step_count)
        self._va_job=None
        self._va_at=-1;self._va_answer=None
        self._va_next=step+7
        self._va_last=step
        self._va_tried.append(j['point'])
        self._xm_free_leg()
        self._xm.next_pick=max(self._xm.next_pick,step+5)
        self._p_signal=step;self._p_flag=False
        self._route_log(obs,'approach_leg_end',reason=why,kind=j['kind'],used=j['used'],
            net_m=round(float(np.linalg.norm(np.subtract(self._low_pose[:2],j['start']))),2) if self._low_pose is not None else None)

    def _va_begin(self,obs):
        n=int(obs.step_count);p=self._low_pose;rem=int(obs.max_steps)-n
        if n<self._va_next or rem<10 or self._door_track or not self._door_idle() or self._last_motion_failed:return
        if self._va_job or self._registered_leg():return
        mem=self._xm
        v=paired(self._va_rays,n,self._va_origin)
        if v is not None and any(np.linalg.norm(q-v['point'])<1. for q in self._va_tried):v=None
        data=None
        if v is not None and np.linalg.norm(v['point']-p[:2])>2.0:
            data=connected_route(self._low_map.cells,p,v['point'],self._obstacle_body_radius,rem,self._er_edges,1.2)
            if data and np.linalg.norm(data[1]-v['point'])>1.95:data=None
            if data and getattr(self,'_guard_return_view',False):
                from trail_guard import preserve
                if preserve(self,obs,v,data):return
        if data:
            kind='visual_bearing';point=v['point'];stand=1.2
        else:
            if mem.leg or not self._area_landed or n-self._area_entry<6:return
            self._va_next=n+4
            val=frontier(mem,self._low_map.cells,p,self._obstacle_body_radius,n,rem,self._er_edges,
                         getattr(self,'_site',None),self._va_tried)
            if val is None:return
            data,o=val
            point=o['goal'];kind='unvisited_floor';v=None;stand=.15
        path,goal,cost=data
        if mem.leg:
            self._route_log(obs,'approach_replace_exploration',source=mem.leg.get('source'),remaining=len(mem.leg['path']))
            mem.leg=None
        mem.at=-1;mem.answer=None
        self._xm_free_leg()
        self._room_state(obs).approach_goal=None
        self._va_job=dict(kind=kind,point=point,stand=stand,hint=v,start=np.array(p[:2]),goal=goal,
            path=path,used=0,expected=None,tries=0,born=n,deadline=n+min(rem-1,len(path)+15),align=0)
        self._route_log(obs,'approach_leg_start',kind=kind,actions=len(path),route_m=round(cost,2),
            source_step=v['stamp'] if v else None,remaining=rem)

    def _va_step(self,obs):
        j=self._va_job
        n=int(obs.step_count)
        if n>=j['deadline']:return self._va_close(obs,'budget')
        if not self._door_idle() or self._registered_leg() or self._door_track:return
        if n==self._va_at:return self._va_answer
        p=self._low_pose
        if j['expected'] is not None:
            q=j['expected']
            if np.linalg.norm(q[:2]-p[:2])>.105 or abs(math.remainder(q[2]-p[2],math.tau))>.16:
                j['path']=()
        if not j['path'] and np.linalg.norm(j['goal']-p[:2])>.38:
            j['tries']+=1
            if j['tries']>2:return self._va_close(obs,'deviation')
            data=connected_route(self._low_map.cells,p,j['point'],self._obstacle_body_radius,j['deadline']-n,self._er_edges,j['stand'])
            if not data:return self._va_close(obs,'no_continuation')
            j['path'],j['goal'],_=data
        if j['path']:
            cmd=j['path'][0]
            if cmd==1:
                if self._clearance(obs,0)!='clear':
                    return self._va_close(obs,'blocked_before_move')
                if self._foot(0)=='clear':
                    self._precision_clear=(obs.episode_id,n,self._obstacle_heading)
                if self._xm_clear()!='clear':return self._va_close(obs,'not_verified')
            j['path']=j['path'][1:]
        else:
            if not j['align']:
                here=np.array(p[:2])
                recent=[a for a in self._va_rays if a['stamp']>=j['born'] and n-a['stamp']<=18
                         and .5<np.linalg.norm(a['point']-here)<min(3.5,a['distance']-.2)]
                if j['hint'] is None and recent:
                    j['hint']=max(recent,key=lambda a:a['quality']-.1*np.linalg.norm(a['point']-here))
            v=j['hint']
            if v is None or j['align']>=4:return self._va_close(obs,'observation_site')
            dx,dy=v['point']-p[:2]
            cam=self._capture_geometry.get(n)
            if cam is None or cam.measured_pose is None:return self._va_close(obs,'missing_pose')
            tilt=np.degrees(math.atan2(v['altitude']-cam.measured_pose[1,3],math.hypot(dx,dy)))
            cmd=align_action(p[2],-self._obstacle_down,math.atan2(-dx,dy),np.clip(tilt,-45.,45.))
            if cmd is None:return self._va_close(obs,'aligned')
            j['align']+=1
        j['expected']=next(simulate(p,[cmd]))
        j['used']+=1
        self._va_at=n;self._va_answer=cmd
        self._route_log(obs,'approach_leg_action',action=cmd,kind=j['kind'],remaining=len(j['path']),used=j['used'])
        return cmd

    def _door_action(self,obs):
        self._va_init(obs)
        n=int(obs.step_count)
        if self._va_job is None:self._va_begin(obs)
        if self._va_job:
            cmd=self._va_step(obs)
            if cmd is not None or self._va_job:return cmd
        before=self._xm.leg
        out=super()._door_action(obs)
        if out is None and before and not self._xm.leg and not self._va_job:
            self._va_begin(obs)
            if self._va_job:return self._va_step(obs)
        return out

    def _route_action(self,obs,slot):
        if slot=='explore' and getattr(self,'_va_job',None) and self._door_idle():return None
        return super()._route_action(obs,slot)

    def _select_relook(self,obs,jobs):
        j=getattr(self,'_va_job',None)
        if j and self._door_idle() and len(j['path'])>2 and int(obs.step_count)<j['deadline']:
            return None
        return super()._select_relook(obs,jobs)

def install_approach(agent):
    if not isinstance(agent,VisualApproach):
        agent.__class__=type('VisualApproachAgent',(VisualApproach,type(agent)),{})
