"""Temporary camera-relative planning for unresolved geometry. No report or identity decisions."""
import math, json, subprocess, tempfile
from hashlib import sha256
from pathlib import Path
import cv2
import numpy as np
from pose_actions import orientation_rows,wrap,STEP_ANGLE
from obstacle_detour import clearance_patch,swept_state
from reacquire_relook import raw_depth_for
from unselected_relook import observation_key
from confirmation_priority import needs_map_evidence
ROOT=Path(__file__).resolve().parent.parent

def footprint(depth,down,hfov,height,radius,body,turns=0):
    d=np.asarray(depth).squeeze()
    if d.ndim!=2:return 'unknown'
    h,w=d.shape
    v,u=np.mgrid[:h:2,:w:2]
    z=d[::2,::2]
    f=w/(2*math.tan(math.radians(hfov)/2))
    right=(u+.5-w/2)*z/f
    high=(h/2-v-.5)*z/f
    p=math.radians(down)
    forward=z*math.cos(p)+high*math.sin(p)
    alt=height+high*math.cos(p)-z*math.sin(p)
    t=turns*STEP_ANGLE
    side=right*math.cos(t)+forward*math.sin(t)
    a=forward*math.cos(t)-right*math.sin(t)
    good=(z>.045)&(z<9.95)&np.isfinite(z)&(a>0)
    hit=good&(alt>.055)&(alt<body+.035)&(np.hypot(side,np.maximum(0,a-.25))<radius+.02)
    if hit.any():return 'blocked'
    # Re-check a coarse collision only when actual depth covers both flanks
    # and the centre, including a low band, at this heading.
    if abs(turns)>1 or down<10:return 'unknown'
    for lo,hi in ((.06,.53),(.53,body+.10)):
        valid=good&(alt>=lo)&(alt<hi)&(a>.25+radius+.02)
        for ratio in [-.25,0,.25]:
            if np.count_nonzero(valid&(abs(side/a.clip(.001)-ratio)<.085))<6:return 'unknown'
    return 'clear'

def menu(raw,box,depth,hfov,pitch,remaining,clearance,current=None,offset=0):
    img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if img is None or len(box)!=4 or not np.isfinite(box).all():return []
    box=np.asarray(box).clip(0.,1.)
    cx,cy=(box[:2]+box[2:])/2
    shrink=(box[2:]-box[:2])*.25
    h,w=depth.shape
    l,t,r,b=np.rint((box+np.r_[shrink,-shrink])*[w,h,w,h]).astype(int)
    z=depth[t:b,l:r];z=z[np.isfinite(z)&(z>.1)&(z<9.95)]
    if z.size<5:return []
    y,x=img.shape[:2]
    l,t,r,b=np.rint(box*[x,y,x,y]).astype(int)
    if min(r-l,b-t)<3:return []
    f=.5/math.tan(math.radians(hfov)/2)
    focal=[f,f*w/h]
    ray=np.array([(cx-.5)/f,(.5-cy)/focal[1],1.])*np.median(z)
    p=math.radians(pitch)
    target=np.array([ray[2]*math.cos(p)-ray[1]*math.sin(p),-ray[0],ray[2]*math.sin(p)+ray[1]*math.cos(p)])
    rows=[]
    body_pitch=pitch if current is None else current
    bearing=math.atan2(target[1],target[0])
    for k in range(-3,4):
        state=clearance(k)
        if state=='blocked':continue
        probe=(state=='unknown' and body_pitch>0)
        yaw=(k+offset)*STEP_ANGLE
        q=.25*np.array([math.cos(yaw),math.sin(yaw)])
        for row in orientation_rows(q,np.zeros(3),target,0.,p,offset*STEP_ANGLE,body_pitch,[np.zeros(2),q],1.,remaining,focal,depth):
            a,beta,c=row['projected']
            extent=max(abs(a/c)*focal[0],abs(beta/c)*focal[1])
            if extent>.42 or row['aux'][-1]>.35:continue
            dy=round(wrap(row['yaw']-yaw)/STEP_ANGLE)
            dp=round((row['tilt']-body_pitch)/30)
            actions=[2 if k>0 else 3]*abs(k)+[1]+[2 if dy>0 else 3]*abs(dy)+[4 if dp>0 else 5]*abs(dp)
            if len(actions)+2*int(probe)>remaining:continue
            row.update(k=k,actions=actions,extent=extent,known=state=='clear')
            rows.append(row)
    if not rows:return []
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        packet=Path(tmp)/'views.npz'
        np.savez(packet,crop=cv2.cvtColor(img[t:b,l:r],cv2.COLOR_BGR2RGB),box=box,source=ray,
          views=[q['projected'] for q in rows],yaw=[q['relative_yaw'] for q in rows],
          aux=[q['aux'] for q in rows],focal=focal)
        output=subprocess.check_output([str(ROOT/'mapping_runtime/env/bin/python'),'-B',
                    str(ROOT/'jepa_joint_pose_20261209/score_menu.py'),str(packet)],text=True,timeout=95)
    scores=json.loads(next(s.split(' ',1)[1] for s in output.splitlines() if s.startswith('REVISIT_VIEWS ')))['scores']
    if len(scores)!=len(rows):return []
    options=[]
    for r,score in zip(rows,scores):
        if not np.isfinite(score) or score<=.08:continue
        lost=max(0.,abs(wrap((r['k']+offset)*STEP_ANGLE-bearing))-math.radians(hfov/2-8))
        utility=score-.28*r['extent']-.012*len(r['actions'])+.12*int(r['known'])-.18*lost
        options.append(dict(k=r['k'],actions=r['actions'],utility=float(utility),score=float(score)))
    return sorted(options,key=lambda r:-r['utility'])

class LocalParallax:
    def _acquire_state(self,obs):
        old=getattr(self,'_acquire_owner',None)
        super()._acquire_state(obs)
        if old!=self._acquire_owner or not hasattr(self,'_parked_geometry'):
            self._parked_geometry={}
            self._precision_clear=None

    def _foot(self,k):
        return footprint(self._obstacle_depth,self._obstacle_down,self._room_camera_hfov,
            self._obstacle_camera_height,self._obstacle_body_radius,self._obstacle_body_height,k)

    def _clearance(self,obs,k):
        pos=self._obstacle_previous
        prev=self._blocked_headings.get((self._obstacle_heading+k)%12)
        if prev is not None and (pos is None or np.linalg.norm(prev-pos)<.28):return 'blocked'
        if self._obstacle_depth is None:return 'unknown'
        precision=self._foot(k)
        if precision=='blocked':return 'blocked'
        cells=clearance_patch(self._obstacle_depth,self._obstacle_camera_height,math.radians(self._obstacle_down),
                             self._room_camera_hfov,self._obstacle_body_radius,self._obstacle_body_height)
        normal=super()._can_move_heading(obs,cells,k)
        if normal=='clear' or precision=='clear':return 'clear'
        return 'unknown'

    def _can_move_heading(self,obs,cells,turns):
        state=super()._can_move_heading(obs,cells,turns)
        if (state!='clear' and not turns and getattr(self,'_precision_clear',None)==(obs.episode_id,int(obs.step_count),self._obstacle_heading)
            and self._clearance(obs,0)=='clear' and self._foot(0)=='clear'):
            self._route_log(obs,'local_clearance_rechecked',coarse=state)
            return 'clear'
        return state

    def _start_local(self,obs,lease,pointing,depth):
        active=self._active_review
        if not active or self._obstacle_previous is None:return
        left=active['budget']-self._cue_groups[active['group']].used
        if left<1:return
        raw,box=pointing
        tried=lease.setdefault('checked_headings',set())
        def check(k):
            return 'blocked' if (self._obstacle_heading+k)%12 in tried else self._clearance(obs,k)
        try:
            options=menu(raw,box,depth,self._room_camera_hfov,-self._obstacle_down,left,check)
        except (OSError,RuntimeError,ValueError,StopIteration,subprocess.SubprocessError) as e:
            self._route_log(obs,'local_pose_unavailable',reason=type(e).__name__);return
        self._route_log(obs,'local_pose_options',budget=left,count=len(options),best=options[:2])
        if not options:return
        lease['local']=dict(commands=options[0]['actions'].copy(),origin=self._obstacle_previous.copy(),
                         expected=None,probe=False,moved=False,heading=self._obstacle_heading,
                         initial=(raw,box,depth,self._room_camera_hfov,-self._obstacle_down))
        return self._continue_local(obs,lease)

    def _continue_local(self,obs,lease):
        plan=lease['local']
        pos=self._obstacle_previous
        if pos is None or (plan['expected'] is not None and obs.previous_action!=plan['expected']):
            return self._complete_acquire(obs,lease,'map_evidence_pending')
        if plan['expected']==1:
            plan['moved']=np.linalg.norm(pos-plan['origin'])>.12
            if not plan['moved']:return self._complete_acquire(obs,lease,'map_evidence_pending')
        if not plan['commands']:
            fid=self._tool_capture_frame().get('frame_id')
            registered=False
            if type(fid) is int and plan['moved']:
                _,raw=self.client.get_frame_image(fid)
                if raw_depth_for(obs,raw) is not None:
                    row=dict(fid=fid,step=int(obs.step_count),raw=raw,digest=sha256(raw).hexdigest())
                    self.client.flush_map()
                    registered=self._handoff_retained_frame(obs,lease['original'],row)
            self._route_log(obs,'local_pose_review',frame=fid,meters=float(np.linalg.norm(pos-plan['origin'])),
                            sent_for_native_review=registered)
            if registered:self._acquire_used.add(observation_key(lease['original']))
            return self._complete_acquire(obs,lease,'local_view_submitted' if registered else 'map_evidence_pending')
        cmd=plan['commands'][0]
        if cmd==1:
            state=self._clearance(obs,0)
            if state=='unknown' and not plan['probe'] and self._obstacle_down<10:
                plan['probe']=True
                plan['commands'][:1]=[5,1,4];cmd=5
            elif state!='clear':
                lease['checked_headings'].add(self._obstacle_heading)
                self._route_log(obs,'local_step_withheld',status=state,heading=self._obstacle_heading)
                active=self._active_review
                left=active['budget']-self._cue_groups[active['group']].used if active else 0
                if left>=2 and np.linalg.norm(pos-plan['origin'])<.02 and not plan.get('reranked'):
                    plan['reranked']=True
                    def check(k):
                        return 'blocked' if (self._obstacle_heading+k)%12 in lease['checked_headings'] else self._clearance(obs,k)
                    offset=(self._obstacle_heading-plan['heading']+6)%12-6
                    try:
                        alt=menu(*plan['initial'],left,check,current=-self._obstacle_down,offset=offset)
                    except (OSError,RuntimeError,ValueError,StopIteration,subprocess.SubprocessError) as e:
                        self._route_log(obs,'local_pose_unavailable',reason=type(e).__name__)
                        alt=[]
                    if alt:
                        self._route_log(obs,'local_alternative',choice=alt[0],remaining=left)
                        plan['commands']=alt[0]['actions'].copy()
                        return self._continue_local(obs,lease)
                if left>=2 and plan['heading']!=self._obstacle_heading and not plan.get('side_checked'):
                    # At the edge of an obstruction recheck one adjacent heading using live depth.
                    # Never move until the new forward sweep passes at execution time.
                    sign=1 if (self._obstacle_heading-plan['heading'])%12<6 else -1
                    if self._clearance(obs,sign)=='clear':
                        plan['side_checked']=True
                        restore=[3 if sign>0 else 2]+plan['commands'][1:]
                        if left>=2+len(restore):
                            plan['commands']=[2 if sign>0 else 3,1]+restore
                            return self._continue_local(obs,lease)
                return self._complete_acquire(obs,lease,'map_evidence_pending')
            else:self._precision_clear=(obs.episode_id,int(obs.step_count),self._obstacle_heading)
        if plan['expected'] in (2,3,4,5) and self._active_review:
            self._active_review['idle']=0
        if not self._relook_motion(obs,lease['source'],cmd):
            return self._complete_acquire(obs,lease,'map_evidence_pending')
        plan['expected']=plan['commands'].pop(0)
        lease['moves']+=1
        self._route_log(obs,'reacquire_acquisition_action',source_frame=lease['original']['frame'],action=cmd,local=True)
        return cmd

    def _complete_acquire(self,obs,lease,reason):
        j=lease['original']
        group=j.get('queue_group')
        if (reason in ('map_evidence_pending','shared_cue_budget','native_collision_recovery')
            and group is not None and needs_map_evidence(lease.get('last_geometry_failure'))):
            pos=self._obstacle_previous
            self._parked_geometry[group]=dict(job=j,step=int(obs.step_count),position=None if pos is None else pos.copy(),
                scale=self._metric_scale_value(),depth=lease['source'].get('bound_depth'),source=lease['source'])
            self._route_log(obs,'geometry_parked',group=group,frame=j['frame'])
        if self._registered_leg():
            self._acquire_lease=None
            self._finish_queued_relook(obs,'registered_leg')
            return
        return super()._complete_acquire(obs,lease,reason)

    def _available_review_sources(self,obs):
        jobs=super()._available_review_sources(obs)
        parked=self._parked_geometry
        if not parked:return jobs
        fresh=[j for j in jobs if self._job_group(obs,j) not in parked]
        for g,item in list(parked.items()):
            j=item['job']
            link=self._linked_instance(j)
            if link is not None or self._cue_groups[g].used>=8 or j.get('geometry_retry'):
                self._review_closed.add(g);parked.pop(g);continue
            before=item['position'];now=self._obstacle_previous
            ready=(not item['scale'] and bool(self._metric_scale_value())) or (
                before is not None and now is not None and np.linalg.norm(before-now)>=.22)
            if not ready or int(obs.step_count)<=item['step']+1:continue
            self._review_closed.discard(g);self._review_group_deferred.pop(g,None)
            fresh.append(dict(j,geometry_retry=True))
        return fresh

    def _select_relook(self,obs,jobs):
        j=super()._select_relook(obs,jobs)
        if j and j.get('geometry_retry'):
            g=j['queue_group'];self._parked_geometry.pop(g,None)
            group=self._cue_groups[g]
            group.ceiling=min(8,group.used+self._active_review['budget'])
            self._active_review['budget']=group.ceiling
            self._route_log(obs,'geometry_resumed',group=g,remaining=group.ceiling-group.used)
        return j
