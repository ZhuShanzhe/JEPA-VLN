"""Keep measured views, local review goals and traversed openings in one sensor frame."""
import math
from collections import defaultdict
import numpy as np
from metric_passage import unit,progress,plan,STEP
from metric_instance_geometry import target_ray, camera_matrix, transform_point, camera_coordinates
from obstacle_detour import clearance_patch

def camera(pose, height, pitch):
    x,z,yaw=pose
    c,s=math.cos(yaw),math.sin(yaw)
    u,v=math.cos(pitch),math.sin(pitch)
    m=np.eye(4)
    m[:3,:3]=np.array([[c,0,s],[0,1,0],[-s,0,c]])@np.array([[1,0,0],[0,u,-v],[0,v,u]])@np.diag([1.,-1.,-1.])
    m[:3,3]=(x,height,-z)
    return m

def pixel_hit(view,world):
    pose,k,mask,depth,pt=view
    q=camera_coordinates(pose,world)
    if q[2]<=.1:return False
    x,y=np.floor((k@q)[:2]/q[2]).astype(int)
    h,w=mask.shape
    if not (0<=x<w and 0<=y<h) or not mask[y,x]:return False
    z=depth[y,x]
    return bool(np.isfinite(z) and abs(z-q[2])<.06+.035*q[2])

def compare_views(a,b):
    if a is None or b is None:return {'basis':'unverified','mutual_depth_mask_match':False}
    pa,pb=a[-1],b[-1]
    ca,cb=a[0][:3,3],b[0][:3,3]
    gap=pa-pb
    facts=dict(basis='original_rgbd_gps_compass',horizontal_m=round(float(np.linalg.norm(gap[[0,2]])),3),
               vertical_m=round(abs(float(gap[1])),3),mutual_depth_mask_match=pixel_hit(a,pb) and pixel_hit(b,pa))
    U=pa-ca;V=pb-cb
    U=U/np.linalg.norm(U);V=V/np.linalg.norm(V)
    if np.linalg.norm(ca-cb)>.12 and np.linalg.norm(np.cross(U,V))>.12:
        t,u=np.linalg.lstsq(np.column_stack((U,-V)),cb-ca,rcond=None)[0]
        if min(t,u)>.1:
            p=ca+t*U;q=cb+u*V
            miss=np.linalg.norm(p-q)
            joint=.5*(p+q)
            facts.update(ray_gap_m=round(float(miss),3),
                joint_depth_mask_match=bool(miss<.09 and pixel_hit(a,joint) and pixel_hit(b,joint)))
    return facts

def shared_surface(facts):
    return ((facts.get('mutual_depth_mask_match') or facts.get('joint_depth_mask_match'))
            and math.hypot(facts.get('horizontal_m',10.),facts.get('vertical_m',10.))<.32)

def cut_plane(edge,x,y):
    u,_=progress(edge,x);v,_=progress(edge,y)
    if (u>=0)==(v>=0) or abs(u-v)<1e-6:return False
    hit=x+(y-x)*u/(u-v)
    return progress(edge,hit)[1]<edge['width']/2+.08

def review_risk(pos,end,aim,edges):
    for edge in edges:
        if cut_plane(edge,pos,end) and (aim is None or not cut_plane(edge,pos,aim)):
            return True
    return False

class SensorHistory:
    def _observe_low_obstacles(self,obs):
        super()._observe_low_obstacles(obs)
        if self._er_ep!=obs.episode_id:
            self._er_ep=obs.episode_id
            self._er_poses={};self._er_views={};self._er_pairs={}
            self._er_edges=[];self._er_room=0;self._er_enter=0;self._er_prev=None
            self._er_owner={};self._er_visits=defaultdict(set);self._er_pending={}
            self._er_cooldown=0;self._er_choice=None;self._er_room_info={}
        if self._low_pose is None:return
        step=int(obs.step_count)
        self._er_poses[step]=camera(self._low_pose,float(self._obstacle_previous[1])+self._obstacle_camera_height,
                                    math.radians(-self._obstacle_down))
        self._er_owner[step]=self._er_room
        p=np.array(self._low_pose[:2])
        previous=self._er_prev
        self._er_prev=p
        if self._er_on and previous is not None and np.linalg.norm(p-previous)<.35 and not getattr(self,'_door_track',None):
            for i,e in enumerate(self._er_edges):
                if self._er_room not in e['ends'] or not cut_plane(e,previous,p):continue
                sign=1 if self._er_room==e['ends'][0] else -1
                if sign*progress(e,p)[0]>0:self._er_pending[i]=sign
                else:self._er_pending.pop(i,None)
            for i,sign in list(self._er_pending.items()):
                e=self._er_edges[i]
                if progress(e,p)[0]*sign>.30:
                    self._er_switch(obs,e,sign,'physical_crossing')
                    break
        self._er_visits[self._er_room].add(tuple(np.round(p/.30).astype(int)))

class Rooms:
    def _er_switch(self,obs,edge,sign,why):
        src=self._er_room
        self._er_room=edge['ends'][int(sign>0)]
        self._er_enter=int(obs.step_count)
        self._er_owner[self._er_enter]=self._er_room
        self._er_pending.clear()
        self._er_choice=None
        if self._er_on:
            self._p_signal=self._er_enter
            self._p_flag=False
            self._route_log(obs,'room_memory_transition',origin=src,destination=self._er_room,
                            mode_detail=why,covered_cells=len(self._er_visits[src]))
            if why=='physical_crossing':
                self._room_state(obs).entry_pending=True

    def _door_close(self,obs,why):
        job=self._door_track
        if why=='crossed':
            edge=next((e for e in self._er_edges if self._er_room in e['ends'] and
                       np.linalg.norm(job['center']-e['center'])<.50 and abs(e['normal']@job['normal'])>.8),None)
            if edge is None:
                edge={k:job[k] for k in ('source','center','normal','tangent','width')}
                edge['ends']=(self._er_room,len(self._er_edges)+1)
                self._er_edges.append(edge)
            self._er_switch(obs,edge,1 if edge['ends'][0]==self._er_room else -1,
                            'planned_return' if job.get('backtracking') else 'passage')
        if job.get('backtracking') and why!='crossed':self._er_cooldown=int(obs.step_count)+10
        return super()._door_close(obs,why)

    def _er_fresh(self,row):
        when=row.get('observed')
        return (row.get('reason') in ('surveyed_opening_approach','surveyed_passage') and
                self._er_owner.get(when)==self._er_room and
                not any(e['source']==when for e in self._er_edges))

    def _sort_exploration_stages(self,obs):
        super()._sort_exploration_stages(obs)
        if not self._er_on or not self._er_edges:return
        step=int(obs.step_count)
        self._last_frontier_clusters.sort(key=lambda x:(
            self._p_blocked(x,step),self._p_flag and not self._er_fresh(x),
            x.get('observed') is not None and self._er_owner.get(x['observed'],self._er_room)!=self._er_room))

    def _door_find(self,obs):
        if not self._er_on or not self._er_edges:return super()._door_find(obs)
        step=int(obs.step_count)
        if not self._p_pref(obs) or step<max(self._er_cooldown,self._door_after):return
        from progress_leg import coverage
        cov=coverage(self._frontier_grid,self._frontier_pose,self._frontier_scale,self._room_state(obs))
        if not cov:return
        fresh=[row for row in self._last_frontier_clusters if self._er_fresh(row) and not self._p_blocked(row,step)]
        self._er_room_info[self._er_room]=dict(cov,untried=len(fresh),seen_cells=len(self._er_visits[self._er_room]))
        parent=next((e for e in self._er_edges if e['ends'][1]==self._er_room),None)
        if parent is None or fresh or cov['inspected']<.5 or step-self._er_enter<10:
            return super()._door_find(obs)
        if self._registered_leg() or self._active_review or self._inbox:return
        portal=dict(parent,normal=-parent['normal'])
        path=plan(self._low_map.cells,self._low_pose,portal,self._obstacle_body_radius,limit=min(13,obs.max_steps-step))
        if not path:
            self._er_cooldown=step+4
            self._route_log(obs,'return_path_unavailable',room=self._er_room)
            return super()._door_find(obs)
        self._door_track=dict(portal,used=0,started=step,forward=0,last=None,deny=set(),watch=0,
                              crossed_line=False,backtracking=True)
        self._route_log(obs,'planned_room_return',room=self._er_room,route=list(path),quiet=step-self._p_signal,
                        coverage=self._er_room_info[self._er_room])
        self._p_leg=None;self._p_guard=-1;self._explore_follower=None
        self._active_branch_key=self._active_frontier_key=self._paused_branch=None
        self._room_state(obs).approach_goal=None
        self._last_explore_plan=-10**9

    def _er_bound(self,source):
        from frame_binding import same_live_rgb
        import cv2
        ob=source['observation'];cid=ob.candidate_id
        key=(cid,ob.frame_id,source['entry'].get('raw_hash'))
        if key in self._er_views:return self._er_views[key]
        data=self._metric_instance_inputs.get(cid)
        if not data or data[0]!=ob.frame_id:return None
        fid,pixel,box=data
        step=self._geometry_frame_steps.get(fid)
        if step is None:step=self._cue_frames.get(fid,{}).get('step')
        frame=self._metric_instance_camera.frames.get(step)
        pose=self._er_poses.get(step)
        if frame is None or pose is None:return None
        bundle=frame.bundle
        img=cv2.imdecode(np.frombuffer(source['raw'],np.uint8),cv2.IMREAD_COLOR)
        if img is None or not same_live_rgb(cv2.cvtColor(img,cv2.COLOR_BGR2RGB),bundle.rgb):return None
        mask=source['mask']
        if mask.shape!=bundle.rgb.shape[:2]:return None
        point=target_ray(bundle,pixel,box,mask)
        if point is None:return None
        value=(pose,camera_matrix(bundle.hfov),mask,bundle.metric_depth(),transform_point(pose,point))
        self._er_views[key]=value
        return value

    def _er_pair(self,obs,o,n,oid,iid):
        features=compare_views(self._er_bound(o),self._er_bound(n))
        self._er_pairs[oid,iid]=features
        self._route_log(obs,'sensor_pair_check',oid=oid,iid=iid,features=features)
        return features

    def _compare(self,oid,iid):
        evidence=super()._compare(oid,iid)
        if not self._er_on or evidence.get('relation')!='unknown':return evidence
        review=self._sol_pair_review(oid,iid) or {}
        if (review.get('relation')=='same' and review.get('new_part_bound') and
            review.get('new_evidence')==review.get('old_evidence')=='object' and shared_surface(self._er_pairs.get((oid,iid),{}))):
            return dict(relation='same',reason='source_bound_visual_and_local_rgbd_agree')
        return evidence

    def _er_aim(self,job):
        step=self._geometry_frame_steps.get(job.get('frame'),job.get('step'))
        frame=self._metric_instance_camera.frames.get(step)
        pose=self._er_poses.get(step)
        if frame is None or pose is None or job.get('xy') is None:return None
        point=target_ray(frame.bundle,job['xy'])
        if point is None:return None
        q=transform_point(pose,point)
        return np.array([q[0],-q[2]])

    def _er_forward(self,job):
        if self._low_pose is None or self._obstacle_depth is None:return 'missing_current_geometry'
        x=np.array(self._low_pose[:2])
        if review_risk(x,x+STEP*unit(self._low_pose[2]),self._er_aim(job),self._er_edges):return 'wrong_side_of_opening'
        patch=clearance_patch(self._obstacle_depth,self._obstacle_camera_height,math.radians(self._obstacle_down),
            self._room_camera_hfov,self._obstacle_body_radius,self._obstacle_body_height)
        return self._can_move_heading(self._last_observation,patch,0)

    def _er_candidate(self,job,option,current,heading,scale):
        if not option['moving']:return True
        if self._low_pose is None:return False
        delta=np.asarray(option['xy'])[:2]-current
        offset=math.atan2(delta[1],delta[0])-heading
        origin=np.asarray(self._low_pose[:2])
        endpoint=origin+unit(self._low_pose[2]+offset)*np.linalg.norm(delta)*scale
        if review_risk(origin,endpoint,self._er_aim(job),self._er_edges):return False
        # Reject a first leg through the live obstruction. Longer routes will
        # be checked again after each actual change of pose.
        route=option['path']
        first=next((np.array(q)[:2]-current for q in route if np.linalg.norm(np.array(q)[:2]-current)*scale>.10),delta)
        diff=math.remainder(math.atan2(first[1],first[0])-heading,math.tau)
        if abs(diff)<math.radians(16) and self._er_forward(job)!='clear':return False
        if job.get('_er_retry') and np.linalg.norm(delta)*scale>STEP*max(1,option['predicted_actions']):return False
        return True

    def _sightline_action(self,obs,job,proposed,arrived):
        if self._er_on and job.get('snapshot_direct') and proposed==1 and not arrived:
            state=self._er_forward(job)
            if state!='clear':
                self._detour_prefix.clear();self._probe_recheck_pending=False
                self._route_log(obs,'review_rerank',frame=job['frame'],reason=state)
                if job.get('_er_retry')==obs.step_count or not job.get('bounded_view'):
                    return self._finish_sightline(obs,job,False,'blocked_without_better_view')
                job['_er_retry']=int(obs.step_count)
                return self._replan_sightline(obs,job,np.array([self.follower.x,self.follower.y]))
        return super()._sightline_action(obs,job,proposed,arrived)

    def _leg_ready(self):
        if self._er_on and self._returning and self._active_review:
            return False
        return super()._leg_ready()

    def _probe_ready(self):
        if self._er_on and self._returning and self._active_review:return False
        return super()._probe_ready()

    def _rank_detour(self,obs,cells,forward_state):
        if self._er_on and self._returning and self._active_review:
            # Last-resort check if the live guards disagreed with the planner.
            # No inherited three-step detour. Reacquire from the next observation.
            job=self._returning
            self._detour_prefix.clear();self._probe_recheck_pending=False
            aim=self._er_aim(job)
            if aim is not None and self._low_pose is not None:
                delta=aim-np.asarray(self._low_pose[:2])
                error=math.remainder(math.atan2(-delta[0],delta[1])-self._low_pose[2],math.tau)
            else:error=math.remainder(job.get('yaw',0)-self.follower.yaw,math.tau)
            self._route_log(obs,'review_single_realign',frame=job['frame'],reason=forward_state)
            return 2 if error>=0 else 3
        return super()._rank_detour(obs,cells,forward_state)

def record_sensors(agent):
    agent._er_ep=None
    agent._er_on=False
    agent.__class__=type('SensorHistoryAgent',(SensorHistory,type(agent)),{})

def record_rooms(agent,enabled=False):
    agent.__class__=type('RoomEvidenceAgent',(Rooms,type(agent)),{})
    agent._er_on=enabled
