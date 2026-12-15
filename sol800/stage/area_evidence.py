"""Sensor-only room handoff and conservative claim admission for a frozen policy."""
from category_evidence import judge,prompt_for
from category_history import ClassHistory
from hashlib import sha256
from local_dispatch import install_local_dispatch
import numpy as np

OPEN=('waiting','remembered','unmapped')

class Area:
    def _area_init(self,obs):
        tag=(obs.episode_id,str(obs.goal_text),id(self.instance_store))
        if tag==getattr(self,'_area_tag',None):return
        self._area_tag=tag
        self._area_cut=-1
        self._area_entry=-1
        self._area_denied={}
        self._class_history=ClassHistory()
        self._area_paused=set()
        self._area_allow={}
        self._area_landed=False

    def _area_time(self,j):
        ref=j.get('source_ref')
        if isinstance(ref,dict) and ref is not j:
            ts=self._xm_time(ref)
            if ts is not None:return int(ts)
        ts=self._xm_time(j)
        return int(ts) if ts is not None else None

    def _past_job(self,j):
        if j.get('status')=='archived_area':return True
        if getattr(self,'_area_cut',-1)<0:return False
        ts=self._area_time(j)
        return ts is None or ts<self._area_cut

    def _past_instance(self,n):
        if n is None or n.reported:return False
        if tuple(n.observation_ids)==self._area_denied.get(n.iid):return True
        if self._area_cut<0:return False
        for oid in n.observation_ids:
            o=self.instance_store.get_observation(oid)
            if o is None:continue
            ts=self._geometry_frame_steps.get(o.frame_id,o.step)
            if ts is not None and ts>=self._area_cut:return False
        return True

    def _scope_instances(self,obs):
        if not hasattr(self,'_area_tag'):return
        active={n.iid for n in self.instance_store.nodes if self._past_instance(n)}
        self._cue_ready_instances.difference_update(active)
        for iid in active:
            self._inbox.pop(iid,None)
            if iid not in self._unreachable_instance_ids:
                self._area_paused.add(iid)
                self._unreachable_instance_ids.add(iid)
        for iid in self._area_paused-active:
            self._unreachable_instance_ids.discard(iid)
        self._area_paused.intersection_update(active)
        if self._approach and self._approach['iid'] in active:
            self._release(obs,'inactive_evidence')
        if self.target_instance_id in active:
            self._clear_current_target()
            self.mode='explore'
            self._adjusting=False
            self._adjust_owner=None

    def _sync_pending(self,obs):
        self._area_init(obs)
        super()._sync_pending(obs)
        self._scope_instances(obs)

    def _ordered_memory_nodes(self):
        return [n for n in super()._ordered_memory_nodes() if not hasattr(self,'_area_tag') or not self._past_instance(n)]

    def _area_sweep(self,obs):
        if getattr(self,'_area_cut',-1)<0:return {}
        counts={}
        for name in ('_hint_jobs','_retained','_early_views'):
            for j in list(getattr(self,name,{}).values()):
                if j.get('status') in OPEN and self._past_job(j):
                    j['status']='archived_area'
                    counts[name]=counts.get(name,0)+1
        parked=getattr(self,'_parked_geometry',{})
        for key,item in list(parked.items()):
            if self._past_job(item['job']):
                parked.pop(key,None)
                counts['pending_geometry']=counts.get('pending_geometry',0)+1
        if counts:self._route_log(obs,'area_jobs_archived',before=self._area_cut,counts=counts)
        return counts

    def _area_begin(self,obs,why,arrived=False):
        self._area_init(obs)
        step=int(obs.step_count)
        cut=step
        if arrived:
            # Retain only new observations acquired in the immediate landing vicinity,
            # never an old request attached to global memory. Walk backwards along the
            # contiguous camera path, stopping at a map gap or the departure boundary.
            here=self._er_poses.get(step)
            if here is not None:
                for k in range(step-1,max(self._area_cut-1,-1),-1):
                    pt=self._er_poses.get(k)
                    if pt is None or np.linalg.norm(pt[:3,3]-here[:3,3])>1.15:break
                    cut=k
            self._area_entry=step
            self._area_landed=True
        else:
            self._area_landed=False
        self._area_cut=max(cut,self._area_cut)
        self._scope_frontiers()
        self._paused_branch=self._selected_branch=None
        self._pending_resume=False
        self._er_choice=None
        self._er_pending.clear()
        self._scope_park={}
        room=self._room_state(obs)
        room.approach_goal=None
        room.active=None
        room.entry_pending=bool(arrived)
        self._p_signal=step
        self._p_flag=False
        self._area_sweep(obs)
        self._scope_instances(obs)
        self._route_log(obs,'area_transition',reason=why,before=self._area_cut,arrived=arrived,
                        archived_instances=len(self._area_paused),claims=len(self.instance_store.report_claims),
                        saved_openings=len(self._xm.rays),stored_cells=len(self._low_map.cells))

    def _door_find(self,obs):
        before=self._door_track
        super()._door_find(obs)
        if self._door_track and before is not self._door_track:
            self._area_begin(obs,'passage_commit')

    def _er_switch(self,obs,edge,sign,why):
        super()._er_switch(obs,edge,sign,why)
        if not self._registered_leg() and not self._active_review and not self._approach:
            self._area_begin(obs,why,True)

    def _door_action(self,obs):
        self._area_init(obs)
        old=self._xm.leg
        action=super()._door_action(obs)
        if self._xm.leg and old is not self._xm.leg:
            self._area_begin(obs,'exit_commit')
        elif old and self._xm.leg is None and self._room_state(obs).entry_pending:
            self._area_begin(obs,'observation_site',True)
        return action

    def _p_pref(self,obs):
        result=super()._p_pref(obs)
        # Fresh local geometry has priority over a high coverage estimate inherited
        # from the last room. Preserve geometric exits for later replanning.
        if result and getattr(self,'_area_landed',False):
            age=int(obs.step_count)-self._area_entry
            if age<20:
                fresh=any((x.get('observed') is not None and x['observed']>=self._area_cut
                   and x.get('exploration_stage') not in ('exit','exit_probe')
                   and not self._p_blocked(x,int(obs.step_count))) for x in self._last_frontier_clusters)
                if fresh or self._room_state(obs).entry_pending:
                    self._p_flag=False
                    return False
        return result

    def _inactive_opening(self,row):
        # A stored bearing may vote for NEW geometry in the metric map.
        # It cannot recreate an observation job from the preceding room.
        if row.get('reason') not in ('surveyed_opening_approach','surveyed_passage'):return False
        when=row.get('observed')
        return getattr(self,'_area_cut',-1)>=0 and (when is None or when<self._area_cut)

    def _scope_frontiers(self):
        rows=getattr(self,'_last_frontier_clusters',None)
        if isinstance(rows,list):
            rows[:]=[x for x in rows if not self._inactive_opening(x)]

    def _p_blocked(self,row,step):
        return self._inactive_opening(row) or super()._p_blocked(row,step)

    def _activate_frontier(self,obs,cluster,source):
        if self._inactive_opening(cluster):
            self._route_log(obs,'old_opening_task_rejected',observed=cluster.get('observed'),before=self._area_cut)
            return False
        return super()._activate_frontier(obs,cluster,source)

    def _sort_exploration_stages(self,obs):
        self._scope_frontiers()
        super()._sort_exploration_stages(obs)
        if getattr(self,'_area_cut',-1)>=0 and not self._p_flag:
            self._last_frontier_clusters.sort(key=lambda x:(
                self._p_blocked(x,int(obs.step_count)),
                x.get('observed') is not None and x['observed']<self._area_cut))

    def _available_review_sources(self,obs):
        self._area_sweep(obs)
        return [j for j in super()._available_review_sources(obs) if not self._past_job(j)]

    def _retain_is_open(self,j):
        return not self._past_job(j) and super()._retain_is_open(j)

    def _select_relook(self,obs,jobs):
        return super()._select_relook(obs,[j for j in jobs if not self._past_job(j)])

    def _can_relook(self,obs,job,*,continuing=False):
        return not self._past_job(job) and super()._can_relook(obs,job,continuing=continuing)

    def _category_check(self,obs,node,images,source,cid=None):
        self._area_init(obs)
        key=(int(obs.step_count),node.iid,tuple(node.observation_ids),source)
        if key in self._area_allow:return self._area_allow[key]
        cat=(getattr(obs,'extras',None) or {}).get('object_category')
        self.vlm.set_trace_context(episode=str(obs.episode_id),step=int(obs.step_count),event="task_category_review")
        from unit_context import packet,verify
        prompt,packet_images,context=packet(self,obs,cid,images,prompt_for(obs.goal_text,cat))
        res=self.vlm.chat_json(prompt,packet_images,trace_kind="taxonomy_review")
        appearance=verify(res,context,judge(res,obs.goal_text,cat))
        if context is not None:
            self._route_log(obs,'wider_unit_review',instance=node.iid,context=context,decision=appearance)
        from object_boundary import boundary
        unit=boundary(res)
        self._route_log(obs,'object_boundary_review',instance=node.iid,origin=source,
                        status=unit,verdict=res if isinstance(res,dict) else {})
        # A new aligned view may clarify a positive identification with uncertain ownership.
        unclear_positive=unit=='unresolved' and isinstance(res,dict) and res.get('exact_match') is True
        if context is None and unit!='other' and (unclear_positive or appearance=="different_category" or (appearance=="uncertain" and isinstance(res,dict)
                and res.get("confidence")=="medium" and res.get("exact_match") is True)) and source=="observed" and hasattr(self,"_independent_class_review"):
            res,appearance=self._independent_class_review(obs,node,images,cat,res,appearance)
        pose=getattr(self,'_er_poses',{}).get(int(obs.step_count))
        current=next((b for k,b in images if k=='current_view'),None)
        digest=sha256(current).hexdigest() if isinstance(current,(bytes,bytearray)) else None
        outcome=self._class_history.consider(node.iid,node.observation_ids,appearance,int(obs.step_count),
                                              digest,None if pose is None else pose[:3,3])
        self._route_log(obs,'category_evidence_review',instance=node.iid,decision=outcome,origin=source,
                        requested=cat,appearance=appearance,verdict=res if isinstance(res,dict) else {})
        self._area_allow[key]=ok=outcome=='confirmed'
        if ok or outcome=='independent_view_pending':
            self._area_denied.pop(node.iid,None)
        else:
            self._area_denied[node.iid]=tuple(node.observation_ids)
        return ok

    def _ask_observed_report(self,obs,evidence):
        base=super()._ask_observed_report(obs,evidence)
        if not isinstance(base,dict) or not all(base.get(k) is True for k in ('same_instance','clear_evidence','report_now')):
            return base
        node=evidence['node']
        names=('original_view','original_crop','image','current_crop')
        labels=('registered_source','registered_object','current_view','current_region')
        images=[(k,self.vlm.encode_rgb(evidence[n])) for k,n in zip(labels,names)]
        if self._category_check(obs,node,images,'observed',evidence.get('cid')):return base
        return dict(base,report_now=False,task_class_deferred=True)

    def _native_class(self,obs,node):
        for row in sorted(self._metric_node_observations(node),key=lambda x:x.step,reverse=True):
            saved=getattr(self,'_metric_instance_visual_refs',{}).get(row.candidate_id)
            if saved:
                images=list(zip(('registered_source','registered_object'),saved[1]))
                images.append(('current_view',self.vlm.encode_rgb(obs.rgb)))
                return self._category_check(obs,node,images,'native_arrival',row.candidate_id)
        self._route_log(obs,'category_missing_reference',instance=node.iid)
        return False

    def _report_found(self,instance_id=None):
        obs=self._last_observation
        self._area_init(obs)
        node=self.instance_store.get(instance_id)
        if node is not None and not node.reported:
            key=(int(obs.step_count),node.iid,tuple(node.observation_ids),'observed')
            verified=getattr(self,'_verified_emission',None)==(id(obs),node.iid)
            arrival=getattr(self,'_arrival_transition_active',False) and node.iid==self.target_instance_id
            if self._past_instance(node) or (verified and not self._area_allow.get(key,False)) or (
                    arrival and not verified and not self._native_class(obs,node)):
                self._stamp_pending_outcome('blocked:task_category_unconfirmed','Keep evidence without a claim.')
                self._route_log(obs,'category_report_held',instance=node.iid)
                # Use the existing rescan / navigation path for a rejected native arrival.
                self._scope_instances(obs)
                return 2
        return super()._report_found(instance_id)

    def _priority_action(self,obs):
        result=super()._priority_action(obs)
        if getattr(self,'_area_denied',None):
            task=self._approach
            self._scope_instances(obs)
            if task and task['iid'] in self._area_denied and self._approach is None and result in (1,2,3,4,5):
                return None
        return result

def install_area(agent):
    install_local_dispatch(agent)
    if not isinstance(agent,Area):
        agent.__class__=type('AreaEvidenceAgent',(Area,type(agent)),{})
