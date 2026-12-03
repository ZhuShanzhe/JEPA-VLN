"""Give source-bound pending observations a native review before the next physical action."""
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'appearance_consensus_20261203'))
from consensus_agent import AppearanceConsensusAgent
from color_hold_agent import VLMDecisionClient,decode,encode
from surface_agent import APPEARANCE_POLICY,SURFACE_RULE
from decision.agent_loop import DecisionLoop
from decision.prompts import build_decider_system


KINDS={'semantic':'native_pending_review','identity':'native_pending_identity'}


def identity_attachments(images,ids):
    if len(VLMDecisionClient._image_parts(images))==len(images):return images
    decoded=[decode(payload) for _,payload in images[1:]]
    if any(v is None for v in decoded):return []
    height=max(v.shape[0] for v in decoded);width=max(v.shape[1] for v in decoded)
    canvas=np.full((((len(ids)+1)//2)*(height+25),2*width,3),235,np.uint8)
    for index,(im,iid) in enumerate(zip(decoded,ids)):
        y,x=(index//2)*(height+25),(index%2)*width
        cv2.putText(canvas,'Instance '+str(iid),(x+4,y+18),cv2.FONT_HERSHEY_SIMPLEX,.53,(0,0,0),1)
        canvas[y+25:y+25+im.shape[0],x:x+im.shape[1]]=im
    return [images[0],('existing_instances_labelled',encode(canvas))]


class PendingDispatchAgent(AppearanceConsensusAgent):
    def _init_cues(self):
        super()._init_cues()
        if getattr(self,'_dispatch_session',None) is not self._proposal_queue:
            self._dispatch_session=self._proposal_queue
            self._dispatch_jobs={}
            self._dispatch_done=set()
            self._dispatch_receipts=deque(maxlen=8)
            self._dispatch_step=None

    def _note(self,obs,event,job,**fields):
        super()._note(obs,event,job,**fields)
        if event!='cue_evidence' or fields.get('verdict')!='ACCEPT':return
        cid=fields.get('cid')
        bind=self._surface.get(cid,{})
        raw=job.get('rgb')
        if (not raw or bind.get('fid')!=job['fid'] or bind.get('raw_hash')!=hashlib.sha256(raw).hexdigest() or
            not bind.get('pair') or not bind.get('measurement',{}).get('mask_valid')):
            self._route_log(obs,'dispatch_skipped',cid=cid,reason='unbound_native_pixels')
            return
        self._enqueue(obs,'semantic',cid,job['fid'],job['step'],job['goal'],
                      {'rgb':raw,'digest':bind['raw_hash'],'pair':bind['pair'],
                       'mask_id':bind['mid'],'measurement':dict(bind['measurement']),
                       'ix':self._proposal_queue.get(cid,{}).get('goal_index')})

    def _enqueue(self,obs,phase,cid,fid,source_step,goal,values):
        key=(phase,cid)
        if key in self._dispatch_done or key in self._dispatch_jobs:return
        now=int(obs.step_count)
        self._dispatch_jobs[key]=dict(phase=phase,cid=cid,fid=fid,step=source_step,goal=goal,
            episode=str(obs.episode_id),created=now,due=now,attempts=0,**values)
        self._route_log(obs,'dispatch_enqueued',phase=phase,cid=cid,source_frame=fid,source_step=source_step)

    def _done(self,obs,job,reason,**extra):
        key=(job['phase'],job['cid'])
        self._dispatch_jobs.pop(key,None)
        self._dispatch_done.add(key)
        self._route_log(obs,'dispatch_disposition',phase=job['phase'],cid=job['cid'],
                        source_frame=job['fid'],attempts=job['attempts'],reason=reason,**extra)

    def _retry(self,obs,job,why):
        if job.get('phase') not in KINDS:return super()._retry(obs,job,why)
        if job['attempts']>=2:
            self._done(obs,job,'returned_to_native_queue',detail=why)
        else:
            job['due']=int(obs.step_count)+1
            self._route_log(obs,'dispatch_retry',phase=job['phase'],cid=job['cid'],reason=why)

    def _valid(self,obs,job):
        if job['episode']!=str(obs.episode_id) or job['goal']!=obs.goal_text:return False
        if job['ix'] is not None and job['ix'] in self._goal_found:return False
        cid=job['cid'];row=self._proposal_queue.get(cid,{})
        if row.get('frame_id')!=job['fid']:return False
        if job['phase']=='identity':
            return (self.instance_store._candidate_to_observation.get(cid)==job['oid'] and
                    job['oid'] in self._dup_ledger and
                    self.instance_store.instance_for_observation(job['oid']) is None)
        entry=self._held.get(cid,{})
        return (bool(entry) and row.get('status')=='pending' and entry.get('advice')=='ACCEPT' and
                self._held_valid(obs,cid,entry) and row.get('goal_index')==job['ix'])

    def _chat(self,obs,job,kind,prompt,images):
        if kind not in KINDS.values():return super()._chat(obs,job,kind,prompt,images)
        system=build_decider_system(self.decision_loop.max_tool_rounds,image_mode=bool(self._image_goal_mode),goal=job['goal'])
        self.vlm.set_trace_context(episode=str(obs.episode_id),step=int(obs.step_count),goal_text=job['goal'],
            event=kind,source_frame=job['fid'],source_step=job['step'],candidate_id=job['cid'])
        try:return self.vlm.chat_json(prompt,images=images,trace_kind=kind,system_prompt=system)
        finally:self.vlm.set_trace_context(episode=str(obs.episode_id),step=int(obs.step_count),goal_text=obs.goal_text)

    def _request(self,obs,job,prompt,images):
        delivered=VLMDecisionClient._image_parts(images)
        if [v[0] for v in delivered]!=[v[0] for v in images]:
            self._retry(obs,job,'mandatory_images_omitted');return None
        self._route_log(obs,'dispatch_native_request',phase=job['phase'],cid=job['cid'],source_frame=job['fid'],
            attempt=job['attempts'],source_step=job['step'],nav_mode=self.mode,active_target=self.target_instance_id,
            images={key:hashlib.sha256(value).hexdigest() for key,value in images})
        answer=self._chat(obs,job,KINDS[job['phase']],prompt,images)
        if not self._valid(obs,job):
            self._done(obs,job,'native_state_changed_before_commit');return None
        if isinstance(answer,dict) and answer.get('defer') is True:
            self._done(obs,job,'native_deferred');return None
        tool=DecisionLoop._extract_tool_call(answer) if isinstance(answer,dict) else None
        if not isinstance(tool,dict):
            self._retry(obs,job,'no_explicit_native_tool_call');return None
        return tool

    def _semantic(self,obs,job):
        cid=job['cid'];ix=job['ix']
        goals=[v for v in self._goal_images_payload() if v[0]==f'goal_image_{ix}']
        if ix is not None and not goals:
            self._done(obs,job,'bound_image_goal_unavailable');return
        images=[('source_frame',job['rgb']),(f'selected_{cid}',job['pair']),*goals]
        prompt=(f"Native pending proposal review before the next movement. Task: {job['goal']}. Review a single "
                f"native candidate {cid}, frame {job['fid']}, numbered SAM region {job['mask_id']}, goal image index {ix}. "
                "The first picture is the bound original RGB. In the two-pane picture, the left pane shows the selected "
                "surface in its original color with surroundings gray. The right shows only its surroundings. Make your "
                "own semantic judgment from these images. "+APPEARANCE_POLICY+' '+SURFACE_RULE+
                f" Measurements from the selected source pixels only: {json.dumps(job['measurement'],sort_keys=True)}. "
                "Number requested refers to the episode. "
                "Return the official commit_candidates tool call with exactly this candidate_id, one ACCEPT, REJECT "
                "or UNCERTAIN verdict and reason. This turn is reserved for proposal review. Navigation, reporting "
                "and resolving identities remain separate decisions.")
        tool=self._request(obs,job,prompt,images)
        if tool is None:return
        rows=tool.get('reviews')
        if (tool.get('name')!='commit_candidates' or not isinstance(rows,list) or len(rows)!=1 or not isinstance(rows[0],dict)
                or rows[0].get('candidate_id')!=cid or rows[0].get('verdict') not in ('ACCEPT','REJECT','UNCERTAIN')
                or not isinstance(rows[0].get('reason'),str) or not rows[0]['reason'].strip()):
            self._retry(obs,job,'out_of_scope_native_commit');return
        row=rows[0]
        result=self.decision_loop.tools['commit_candidates']([dict(candidate_id=cid,verdict=row['verdict'],reason=row['reason'][:300])],
                  str(tool.get('label') or job['goal'])[:300])
        if not isinstance(result,dict) or result.get('error'):
            self._retry(obs,job,'native_commit_error');return
        self._done(obs,job,'native_commit',verdict=row['verdict'],native_reason=row['reason'][:300],
                   native_status=self._proposal_queue.get(cid,{}).get('status'),
                   accepted_count=result.get('accepted_count',0),instances=result.get('instances',[]),
                   duplicate_review=result.get('duplicate_review',[]),geometry_rejections=result.get('geometry_rejections',[]),
                   already_registered=result.get('already_registered',[]))
        self._summarize(job,'native_commit',verdict=row['verdict'],instances=result.get('instances',[]))
        self._ready(result.get('instances',[]))
        oid=self.instance_store._candidate_to_observation.get(cid)
        offers=result.get('duplicate_review') or []
        owned=next((entry for entry in offers if oid is not None and entry.get('observation_id')==oid),None)
        if owned:
            neighbors=owned.get('neighbors') or []
            labels={f'dup_new_obs{oid}',*(f"dup_existing_{n['instance_id']}" for n in neighbors)}
            self._enqueue(obs,'identity',cid,job['fid'],job['step'],job['goal'],
                {'oid':oid,'ix':ix,'neighbors':neighbors,'provided':{k:v for k,v in result.get('_tool_images',[]) if k in labels}})

    def _summarize(self,job,result,**extra):
        self._dispatch_receipts.append(((job['episode'],job['goal']),dict(frame_id=job['fid'],candidate_id=job['cid'],result=result,**extra)))

    def _ready(self,nodes):
        for n in nodes:
            if n.get('instance_id') is not None and not n.get('reported'):self._cue_ready_instances.add(int(n['instance_id']))

    def _identity(self,obs,job):
        oid=job['oid'];cid=job['cid']
        neighbors=list(job['neighbors'])
        # Use all neighbors present in the native outstanding record, including any
        # truncated from the compact immediate receipt. Never declare NEW if one is missing.
        live=self._dup_ledger.get(oid,{})
        if not isinstance(live,dict):
            self._done(obs,job,'missing_native_identity_record');return
        neighbors=live.get('neighbors',neighbors) or []
        ids=[n['instance_id'] for n in neighbors]
        if not ids or len(set(ids))!=len(ids):
            self._done(obs,job,'missing_native_neighbors');return
        imgs=job['provided'].copy()
        label=f'dup_new_obs{oid}'
        if not imgs.get(label):
            hdr,data=self.client.get_candidate_evidence(cid,wide_only=True)
            if hdr.get('found') and hdr.get('frame_id',job['fid'])==job['fid'] and hdr.get('candidate_id',cid)==cid:imgs[label]=data
        for iid in ids:
            k=f'dup_existing_{iid}'
            if not imgs.get(k):imgs[k]=self._tool_view_instance(iid,wide_only=True)
        labels=[label]+[f'dup_existing_{i}' for i in ids]
        if not all(imgs.get(k) for k in labels):
            self._retry(obs,job,'native_identity_evidence_missing');return
        prompt=(f"Independent native identity review for observation {oid}, frame {job['fid']}. "
                f"Task: {job['goal']}. Native neighbor distances and identifiers: {json.dumps(neighbors,default=str)}. "
                "Compare the new wide view to each corresponding existing instance view and use their map distances. "
                "If the same physical object is supported, return resolve_duplicate with decision DUPLICATE and its "
                "existing instance_id in duplicate_of. Only choose NEW if you can distinguish it from every neighbor. "
                'If evidence is insufficient return {"defer":true}. Do not report, navigate or edit other observations.')
        evidence=identity_attachments([(k,imgs[k]) for k in labels],ids)
        if not evidence:
            self._retry(obs,job,'cannot_bind_all_native_identity_views');return
        self._route_log(obs,'dispatch_identity_sources',cid=cid,observation_id=oid,neighbors=ids,
                        images={k:hashlib.sha256(imgs[k]).hexdigest() for k in labels})
        tool=self._request(obs,job,prompt,evidence)
        if tool is None:return
        choice=tool.get('decision');other=tool.get('duplicate_of')
        if (tool.get('name')!='resolve_duplicate' or type(tool.get('observation_id')) is not int or tool['observation_id']!=oid
                or choice not in ('NEW','DUPLICATE') or (choice=='DUPLICATE' and (type(other) is not int or other not in ids))
                or (choice=='NEW' and other is not None)):
            self._retry(obs,job,'out_of_scope_native_identity');return
        result=self.decision_loop.tools['resolve_duplicate'](oid,choice,other,str(tool.get('text') or '')[:300])
        if not isinstance(result,dict) or result.get('error'):
            self._retry(obs,job,'native_identity_error');return
        self._done(obs,job,'native_identity',decision=choice,instance_id=result.get('instance_id'),reported=result.get('reported'))
        self._summarize(job,'native_identity',observation_id=oid,decision=choice,instance_id=result.get('instance_id'))
        self._ready([result])

    def _process_queued_picks(self):
        super()._process_queued_picks()
        self._init_cues()
        obs=self._last_observation
        if obs is None or self.decision_loop is None or not self.vlm.enabled:return
        now=int(obs.step_count)
        if self._dispatch_step==now:return
        self._dispatch_step=now
        for job in list(self._dispatch_jobs.values()):
            if not self._valid(obs,job):self._done(obs,job,'native_or_task_already_settled')
        ready=sorted((v for v in self._dispatch_jobs.values() if v['due']<=now),
                     key=lambda v:(v['due'],v['created'],v['step'],v['cid']))
        if not ready:return
        job=ready[0];job['attempts']+=1
        # This phase has no action output. The ordinary NavAgent still makes and
        # records its one movement/report/finish decision afterwards.
        try:
            if job['phase']=='semantic':self._semantic(obs,job)
            else:self._identity(obs,job)
        except (OSError,RuntimeError,TimeoutError,EOFError,ValueError) as exc:
            self._retry(obs,job,type(exc).__name__)

    def _build_decider_input(self,observation,local_map=False):
        state,raster=super()._build_decider_input(observation,local_map)
        owner=(str(observation.episode_id),observation.goal_text)
        rows=[row for context,row in self._dispatch_receipts if context==owner]
        if rows:state=dict(state,completed_native_candidate_reviews=rows)
        return state,raster
