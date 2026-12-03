"""Review novel observations through the original full-frame masks and native candidate ledger."""
from collections import deque
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'native_selection_route_20261203'),str(ROOT/'door_color_revisit_20261202')]
from native_route_agent import NativeRouteAgent
from frame_binding import same_live_rgb,vggt_rgb
from decision.vlm import VLMDecisionClient


def thumbnail(rgb):
    return cv2.resize(rgb[...,:3],(32,32),interpolation=cv2.INTER_AREA).astype(np.int16)


def novelty(current,recent):
    if not recent:return None
    return min(float(np.abs(current-old).mean()) for old in recent)


def local_change(current,recent):
    if not recent:return False
    for old in recent:
        delta=current-old
        residual=np.abs(delta-np.median(delta,axis=(0,1)))
        blocks=residual.reshape(8,4,8,4,-1).mean(axis=(1,3,4))>=30
        if not (np.any(blocks[1:]&blocks[:-1]) or np.any(blocks[:,1:]&blocks[:,:-1])):
            return False
    return True


def digest(data):
    return hashlib.sha256(data).hexdigest()


class NativeCueQueueAgent(NativeRouteAgent):
    def _init_cues(self):
        if getattr(self,'_cue_session',None) is self._proposal_queue:return
        self._cue_session=self._proposal_queue
        self._cue_frames={}
        self._cue_owned={}
        self._cue_known={}
        self._cue_tracked={}
        self._cue_recent=deque(maxlen=4)
        self._cue_last_sample=-1000
        self._cue_flush_step=-1000
        self._cue_last_step=None
        self._cue_ready_instances=set()
        self._cue_registering=None

    def _note(self,obs,event,job,**fields):
        self._route_log(obs,event,frame_id=job['fid'],source_step=job['step'],**fields)

    def _register_picked_candidates(self,resp,query,goal_index):
        self._init_cues()
        suppressed=[]
        if self._cue_registering is not None:
            fid,ids=self._cue_registering
            def new(row):
                cid=str(row.get('candidate_id') or '')
                if (row.get('frame_id')!=fid or row.get('mask_id') not in ids or
                        cid in self._proposal_queue or cid in self.instance_store._candidate_to_observation):
                    suppressed.append(cid);return False
                return True
            resp=dict(resp,candidates=[row for row in resp.get('candidates',[]) if new(row)])
        out=super()._register_picked_candidates(resp,query,goal_index)
        if suppressed:out['protected_native_candidates']=suppressed
        fid=out.get('frame_id')
        for row in out.get('proposals',[]):
            if fid is not None and row.get('mask_id') is not None:
                self._cue_known[(int(fid),int(row['mask_id']))]=str(row['candidate_id'])
        return out

    def _process_queued_picks(self):
        self._init_cues()
        # The native polling method drops entries on a transient FRAME_NOT_READY after its
        # coarse readiness watermark. Poll only our own saved entries through native pick_segment,
        # which can distinguish that condition and preserve the exact same frame and IDs.
        saved={}
        for fid,owner in list(self._cue_owned.items()):
            if self._queued_picks.get(fid) is owner:
                saved[fid]=self._queued_picks.pop(fid)
        try:super()._process_queued_picks()
        finally:
            for fid,owner in saved.items():self._queued_picks.setdefault(fid,owner)
        obs=self._last_observation
        if obs is None or not getattr(self.vlm,'enabled',False):return
        step=int(obs.step_count)
        if self._cue_last_step==step:return
        self._cue_last_step=step
        self._route_state(obs)
        self._sample_frame(obs)
        selected=reviewed=False
        for job in self._cue_frames.values():
            if job['due']>step or job['phase']=='done':continue
            if job['goal']!=obs.goal_text:
                job['phase']='done'
                owner=self._cue_owned.pop(job['fid'],None)
                if owner is not None and self._queued_picks.get(job['fid']) is owner:self._queued_picks.pop(job['fid'])
                job.pop('live',None);job.pop('rgb',None)
                self._note(obs,'cue_discard',job,reason='task_changed')
                continue
            try:
                if job['phase']=='select' and not selected:
                    selected=True
                    self._review_source(obs,job)
                if job['phase']=='pick':self._submit_pick(obs,job)
                if job['phase']=='evidence' and not reviewed:
                    reviewed=True
                    self._review_evidence(obs,job)
            except (OSError,RuntimeError,TimeoutError,EOFError,ValueError,cv2.error) as exc:
                self._retry(obs,job,type(exc).__name__)
            if job['phase']=='done':
                job.pop('rgb',None)
                job.pop('live',None)

    def _sample_frame(self,obs):
        step=int(obs.step_count)
        gap=step-self._cue_last_sample
        if gap<3 or not isinstance(obs.goal_text,str) or not obs.goal_text.strip():return
        thumb=thumbnail(obs.rgb)
        distance=novelty(thumb,self._cue_recent)
        local=local_change(thumb,self._cue_recent)
        if distance is not None and distance<(8 if gap>=8 else 16) and not local:return
        info=self._last_feed_info or {}
        fid=info.get('frame_id') if info.get('is_keyframe') else None
        if fid is None:fid=self._tool_capture_frame().get('frame_id')
        if fid is None or int(fid) in self._cue_frames:return
        fid=int(fid)
        self._cue_last_sample=step
        self._cue_recent.append(thumb)
        self._cue_frames[fid]=dict(fid=fid,step=step,live=vggt_rgb(obs.rgb),goal=obs.goal_text,
                                    phase='select',due=step,retries=0,ids=[],cids=[],polled=False)
        self._note(obs,'cue_captured',self._cue_frames[fid],novelty=distance,local_change=local)

    def _retry(self,obs,job,why):
        job['retries']+=1
        job['due']=int(obs.step_count)+min(8,2**min(job['retries'],3))
        self._note(obs,'cue_hold',job,reason=why,phase=job['phase'],retry_after_step=job['due'])

    def _chat(self,obs,job,kind,prompt,images):
        self.vlm.set_trace_context(episode=str(obs.episode_id),step=int(obs.step_count),
            goal_text=job['goal'],event=kind,source_frame=job['fid'],source_step=job['step'])
        try:
            return self.vlm.chat_json(prompt,images=images,trace_kind=kind)
        finally:
            self.vlm.set_trace_context(episode=str(obs.episode_id),step=int(obs.step_count),goal_text=obs.goal_text)

    def _review_source(self,obs,job):
        fid=job['fid']
        if 'rgb' not in job:
            header,data=self.client.get_frame_image(fid)
            if not header.get('found') or not data:
                self._retry(obs,job,'source_pixels_not_ready');return
            if header.get('frame_id',fid)!=fid:
                self._retry(obs,job,'incorrect_source_receipt');return
            im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            if im is None or not same_live_rgb(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),job['live']):
                job['phase']='done';self._note(obs,'cue_discard',job,reason='live_source_mismatch');return
            job['rgb']=data
            job.pop('live')
        source=self._tool_propose_candidates(fid,job['goal'])
        if source.get('error'):
            self._retry(obs,job,'native_proposal_unavailable');return
        masks=source.get('masks') or []
        overlays=source.get('_tool_images') or []
        if not masks:
            job['phase']='done';self._note(obs,'cue_discard',job,reason='no_native_masks');return
        if not overlays:
            self._retry(obs,job,'missing_native_overlay');return
        goal_images=self._goal_images_payload()
        # The ordinary image-goal flow also manages credit across multiple goal images.
        # Keep explicit index binding for this supplemental call.
        instruction=(' Include goal_index matching the numbered goal image for each selection.' if goal_images else '')
        prompt=(f"Navigation task: {job['goal']}. Review only the attached original frame {fid} and its native "
                "numbered SAM overlay. Which numbered regions visibly represent a possible instance requested by the task? "
                "Give one best mask per distinct plausible instance. Exclude unrelated surfaces and lookalikes. "
                "When the target is absent or no offered segment delineates it, return an empty list. "
                f"Allowed numbered regions with area fractions: {masks}. Return JSON "
                '{"selected":[{"mask_id":integer,"goal_index":null}]}.'+instruction)
        self._note(obs,'cue_review',job,masks=masks,rgb_sha256=digest(job['rgb']),
                   overlay_sha256=digest(overlays[0][1]),pending_mapping=source.get('pending_mapping',False))
        images=[('source_frame',job['rgb']),*overlays,*goal_images]
        sent={label for label,_,_ in VLMDecisionClient._image_parts(images)}
        if 'source_frame' not in sent or overlays[0][0] not in sent or (goal_images and not any(k in sent for k,_ in goal_images)):
            self._retry(obs,job,'required_images_not_delivered');return
        answer=self._chat(obs,job,'native_cue_select',prompt,images)
        if not isinstance(answer,dict) or not isinstance(answer.get('selected'),list):
            self._retry(obs,job,'invalid_selection_response');return
        allowed={r['mask_id'] for r in masks}
        groups={}
        for row in answer['selected']:
            if not isinstance(row,dict):continue
            mid=row.get('mask_id')
            if type(mid) is not int or mid not in allowed:continue
            ix=self._validate_goal_index(row.get('goal_index')) if goal_images else None
            if goal_images and (ix is None or f'goal_image_{ix}' not in sent):continue
            if not any(mid in ids for ids in groups.values()):groups.setdefault(ix,[]).append(mid)
        job.update(groups=list(groups.items()),phase='pick' if groups else 'done',retries=0)
        self._note(obs,'cue_selection',job,selected_ids=[m for ids in groups.values() for m in ids])

    def _submit_pick(self,obs,job):
        fid=job['fid'];step=int(obs.step_count)
        index,ids=job['groups'][0]
        held=self._queued_picks.get(fid)
        if held is not None:
            if held is not self._cue_owned.get(fid):
                self._note(obs,'cue_hold',job,reason='independent_native_queue_has_priority')
                return
            cur,_=self._frame_ids_from_feed()
            if not self._frame_registration_ready(fid,cur):
                if step-job['step']>=2 and step-self._cue_flush_step>=5:
                    self._cue_flush_step=step;self.client.flush_map()
                self._note(obs,'cue_hold',job,reason='original_frame_waiting_for_map')
                return
        # Never adopt an independent pick/rejection merely because it occupies this same frame.
        fresh=[mid for mid in ids if (fid,mid) not in self._cue_known]
        if not fresh:
            if held is self._cue_owned.get(fid) and held is not None:self._queued_picks.pop(fid)
            self._cue_owned.pop(fid,None)
            self._finish_group(job)
            self._note(obs,'cue_hold',job,reason='already_owned_by_native_candidate');return
        if held is not None:self._queued_picks.pop(fid)
        self._cue_registering=fid,set(fresh)
        try:result=self._tool_pick_segment(fid,fresh,job['goal'],index)
        finally:self._cue_registering=None
        self._note(obs,'cue_pick',job,selected_ids=fresh,queued=bool(result.get('queued')),
                   proposals=result.get('proposals',[]),error=result.get('error'),
                   protected_native_candidates=result.get('protected_native_candidates',[]))
        if result.get('queued'):
            self._cue_owned[fid]=self._queued_picks[fid]
            job['polled']=True;return
        self._cue_owned.pop(fid,None)
        if result.get('error'):
            self._retry(obs,job,'native_pick_error');return
        if job['polled']:
            self._queued_pick_results.append({'frame_id':fid,'out':result})
        for row in result.get('proposals',[]):
            cid=row.get('candidate_id');native=self._proposal_queue.get(cid,{})
            if (row.get('mask_id') in fresh and native.get('frame_id')==fid and native.get('status')=='pending'
                    and native.get('goal_index')==index):
                job['cids'].append(cid)
                self._cue_tracked[cid]=(fid,None)
        self._finish_group(job)

    @staticmethod
    def _finish_group(job):
        job['groups'].pop(0)
        job['polled']=False
        if not job['groups']:job['phase']='evidence' if job['cids'] else 'done'

    def _review_evidence(self,obs,job):
        fid=job['fid']
        def pending(cid):
            row=self._proposal_queue.get(cid,{})
            return row.get('frame_id')==fid and row.get('status')=='pending' and cid not in self.instance_store._candidate_to_observation
        ids=[cid for cid in job['cids'] if pending(cid)]
        if not ids:job['phase']='done';self._note(obs,'cue_hold',job,reason='native_ledger_already_resolved');return
        cid=ids[0]
        header,panel=self.client.get_candidate_evidence(cid)
        if not header.get('found') or not panel:self._retry(obs,job,'native_evidence_panel_missing');return
        if header.get('frame_id',fid)!=fid or header.get('candidate_id',cid)!=cid:
            self._retry(obs,job,'incorrect_native_evidence_receipt');return
        ix=self._proposal_queue[cid].get('goal_index')
        prompt=(f"Task: {job['goal']}. Review the original frame and native candidate evidence panel for {cid}."
                f" Bound goal image index if any: {ix}. ACCEPT only if the selected segment itself belongs to the requested "
                "object and its requested appearance is supported; REJECT if it clearly shows another object or "
                "surface. If too small, occluded, ambiguous or the panel does not isolate the object, use UNCERTAIN. "
                'Return {"verdict":"ACCEPT|REJECT|UNCERTAIN","reason":"brief visual reason"}.')
        goals=[v for v in self._goal_images_payload() if v[0]==f'goal_image_{ix}']
        if ix is not None and not goals:
            self._note(obs,'cue_discard',job,reason='bound_goal_no_longer_requested',cid=cid)
            job['cids'].remove(cid)
            if not job['cids']:job['phase']='done'
            return
        images=[('source_frame',job['rgb']),('proposal_'+str(cid),panel),*goals]
        if len(VLMDecisionClient._image_parts(images))!=len(images):
            self._retry(obs,job,'required_evidence_images_not_delivered');return
        answer=self._chat(obs,job,'native_cue_commit',prompt,images)
        verdict=answer.get('verdict') if isinstance(answer,dict) else None
        if verdict not in ('ACCEPT','REJECT','UNCERTAIN'):
            self._retry(obs,job,'invalid_evidence_response');return
        if not pending(cid):
            self._note(obs,'cue_hold',job,reason='native_candidate_changed_before_commit');return
        result=self._tool_commit_candidates([dict(candidate_id=cid,verdict=verdict,
            reason=str(answer.get('reason') or '')[:300])],job['goal'])
        self._note(obs,'cue_evidence',job,cid=cid,verdict=verdict,evidence_sha256=digest(panel),
                   rgb_sha256=digest(job['rgb']),reason=answer.get('reason'),
                   receipt={k:v for k,v in result.items() if k in ('instances','accepted_count','uncertain','rejected',
                           'geometry_rejections','already_registered','duplicate_review','error')})
        if result.get('error') and pending(cid):self._retry(obs,job,'native_commit_error');return
        for node in result.get('instances',[]):
            if node.get('instance_id') is not None and not node.get('reported'):
                self._cue_ready_instances.add(int(node['instance_id']))
        job['cids'].remove(cid)
        job.update(phase='evidence' if job['cids'] else 'done',retries=0)

    def _explore_follow(self,observation):
        self._init_cues()
        ids=sorted(i for i in self._cue_ready_instances if
                   (node:=self.instance_store.get(i)) is not None and not node.reported)
        self._cue_ready_instances.intersection_update(ids)
        if (ids and self.mode=='explore' and not self._adjusting and not self._scanning and not self._explore_recovery_stage
                and self.decision_loop is not None and not self._last_motion_failed):
            self._cue_ready_instances.clear()
            self._route_log(observation,'cue_native_target_consultation',instance_ids=ids)
            action=self._choose_high_level_target(observation,'world_state_updated')
            self._route_log(observation,'cue_native_target_choice',instance_ids=ids,target=self.target_instance_id,action=action)
            return action
        return super()._explore_follow(observation)

    def _record_and_update(self,observation,action):
        super()._record_and_update(observation,action)
        self._init_cues()
        store=self.instance_store
        for cid,(fid,old) in self._cue_tracked.items():
            row=self._proposal_queue.get(cid,{})
            oid=store._candidate_to_observation.get(cid)
            iid=store._observation_to_instance.get(oid)
            node=store.get(iid) if iid is not None else None
            current=(row.get('status'),iid,bool(node and node.reported),self.target_instance_id)
            if current==old:continue
            self._cue_tracked[cid]=(fid,current)
            self._note(observation,'cue_navigation_eligibility',self._cue_frames[fid],cid=cid,
                native_status=current[0],instance_id=iid,reported=current[2],active_target=current[3],
                nav_mode=self.mode,instance_selected=iid is not None and iid==self.target_instance_id)
