"""Retain provisional observations until native navigation can safely inspect them."""
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'native_cue_queue_20261203'))
from cue_queue_agent import NativeCueQueueAgent, VLMDecisionClient, digest
from native_route_agent import HERE as ROUTE_DIR, usable_box


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None


def encode(image):
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('cannot encode evidence image')
    return data.tobytes()


def raw_crop(source_bytes, bbox):
    source = decode(source_bytes)
    if source is None or not usable_box(bbox):
        raise ValueError('missing original image or measured segmentation bounds')
    h, w = source.shape[:2]
    l, t, r, b = np.asarray(bbox, float)
    if not (0 <= l < r <= w and 0 <= t < b <= h):
        raise ValueError('segmentation is outside its native source raster')
    # SAM boxes are inclusive pixel extrema. Spare original pixels give local context.
    r, b = min(w, int(np.floor(r)) + 1), min(h, int(np.floor(b)) + 1)
    l, t = int(l), int(t)
    dx, dy = max(1, round((r-l)*.15)), max(1, round((b-t)*.15))
    crop_rect = [max(0,l-dx), max(0,t-dy), min(w,r+dx), min(h,b+dy)]
    x, y, X, Y = crop_rect
    return source[y:Y,x:X], crop_rect


def build_appearance_review(source_bytes, bbox, goal, cid, goal_index=None, native_panel=None):
    crop, rect = raw_crop(source_bytes, bbox)
    imgs = [('source_frame',source_bytes), ('unmarked_crop',encode(crop))]
    panel = decode(native_panel)
    if panel is not None:
        imgs.append(('shape_locator_grayscale',encode(cv2.cvtColor(panel,cv2.COLOR_BGR2GRAY))))
    prompt = (f'Task: {goal}. Assess exactly ONE proposed instance ({cid}, goal image index {goal_index}). '
              'A requested count is for the entire episode. A crop need only show one matching instance. '
              f'The unmarked crop is from source pixel rectangle {rect}, surrounding the selected '
              f'segment bounding box {list(bbox)}. Its background is context, not the candidate. '
              'Use source_frame and unmarked_crop for real color and appearance. If present, '
              'shape_locator_grayscale shows only which region SAM selected; marks or brightness '
              'in that locator are not object colors. ACCEPT if the outlined segment belongs to one '
              'requested instance with the specified attributes. REJECT only if the selected region '
              'clearly belongs to an incompatible object or surface. If the boundary, identity, or '
              'attribute is ambiguous use UNCERTAIN. Return {"verdict":"ACCEPT|REJECT|UNCERTAIN",'
              '"reason":"brief visual evidence"}.')
    return prompt, imgs, rect


def native_attachment(raw, panel, bbox):
    """One native image slot with clearly separated real appearance and shape evidence."""
    crop, _ = raw_crop(raw,bbox)
    locator = decode(panel)
    if locator is None:
        return encode(crop)
    locator = cv2.cvtColor(cv2.cvtColor(locator,cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR)
    tile = np.full((412,768,3),245,np.uint8)
    for i, (label, image) in enumerate((('Original color / one candidate',crop),
                                       ('SAM location only / grayscale',locator))):
        scale = min(376/image.shape[1], 376/image.shape[0])
        width,height = max(1,round(image.shape[1]*scale)),max(1,round(image.shape[0]*scale))
        x,y = i*384+(384-width)//2,30+(376-height)//2
        tile[y:y+height,x:x+width] = cv2.resize(image,(width,height),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
        cv2.putText(tile,label,(i*384+5,19),cv2.FONT_HERSHEY_SIMPLEX,.53,(0,0,0),1,cv2.LINE_AA)
    return encode(tile)


class RouteReceipt:
    def __init__(self, agent, previous=None):
        self.agent,self.channel = agent,previous

    def infer_pair(self, packet, ref, meta):
        if self.channel is None:
            from pair_channel import PairChannel
            self.channel = PairChannel(worker_path=ROUTE_DIR/'route_worker.py')
        a=self.agent
        a._route_log(a._last_observation,'held_worker_call',cid=a._route_key,remaining=meta['remaining'])
        reply=self.channel.infer_pair(packet,ref,meta)
        a._route_log(a._last_observation,'held_worker_reply',cid=a._route_key,
                     actions=reply.get('actions'),reason=reply.get('reason'))
        return reply

    def close(self):
        if self.channel is not None and hasattr(self.channel,'close'):
            return self.channel.close()


class NativeColorHoldAgent(NativeCueQueueAgent):
    def _init_cues(self):
        super()._init_cues()
        if getattr(self,'_held_session',None) is not self._proposal_queue:
            self._held_session=self._proposal_queue
            self._held={}
            self._held_last_ask=-1000
            self._held_slot_state=None
            self._held_trial={}
            self._held_owner=None
            self._held_out_of_task=set()

    def _register_picked_candidates(self,resp,query,goal_index):
        out=super()._register_picked_candidates(resp,query,goal_index)
        fid=out.get('frame_id')
        if fid is None or not out.get('proposals'):
            return out
        job=self._cue_frames.get(fid,{})
        raw=job.get('rgb')
        if raw is None:
            meta,data=self.client.get_frame_image(fid)
            if meta.get('found') and meta.get('frame_id',fid)==fid:
                raw=data
        if not raw:
            return out
        panels=dict(out.get('_tool_images') or [])
        for row in out['proposals']:
            cid=row['candidate_id']
            native=self._proposal_queue.get(cid,{})
            if native.get('frame_id')!=fid:continue
            label='proposal_'+cid
            try:
                panels[label]=native_attachment(raw,panels.get(label),native.get('bbox'))
            except (ValueError,cv2.error):
                continue
        if panels:
            out['_tool_images']=list(panels.items())
            out['next'] += '. For appearance/color use the original-color crop. The grayscale panel only locates the selected segment. Review one candidate at a time.'
        if self._cue_registering is not None:
            self._held_pick_result=out
        return out

    def _submit_pick(self,obs,job):
        self._held_pick_result=None
        super()._submit_pick(obs,job)
        out=self._held_pick_result
        if out and out.get('proposals') and not any(item.get('out') is out for item in self._queued_pick_results):
            self._queued_pick_results.append({'frame_id':job['fid'],'out':out})
        self._held_pick_result=None

    def _review_evidence(self,obs,job):
        fid=job['fid']
        def pending(cid):
            row=self._proposal_queue.get(cid,{})
            return row.get('frame_id')==fid and row.get('status')=='pending' and cid not in self.instance_store._candidate_to_observation
        job['cids']=[cid for cid in job['cids'] if pending(cid)]
        if not job['cids']:
            job['phase']='done'
            return
        cid=job['cids'][0]
        row=self._proposal_queue[cid]
        ix=row.get('goal_index')
        goals=[v for v in self._goal_images_payload() if v[0]==f'goal_image_{ix}']
        if ix is not None and not goals:
            self._note(obs,'cue_discard',job,cid=cid,reason='bound_goal_no_longer_requested')
        else:
            header,panel=self.client.get_candidate_evidence(cid)
            if not header.get('found') or not panel or header.get('frame_id',fid)!=fid or header.get('candidate_id',cid)!=cid:
                self._retry(obs,job,'original_candidate_panel_unavailable');return
            try:
                prompt,images,rect=build_appearance_review(job['rgb'],row.get('bbox'),job['goal'],cid,ix,panel)
            except (ValueError,cv2.error):
                self._note(obs,'cue_hold',job,cid=cid,reason='unusable_source_crop_native_decision_preserved')
            else:
                images.extend(goals)
                if len(VLMDecisionClient._image_parts(images))!=len(images):
                    self._retry(obs,job,'required_original_observations_not_delivered');return
                ans=self._chat(obs,job,'native_cue_appearance',prompt,images)
                verdict=ans.get('verdict') if isinstance(ans,dict) else None
                if verdict not in ('ACCEPT','REJECT','UNCERTAIN'):
                    self._retry(obs,job,'invalid_appearance_response');return
                if pending(cid):
                    self._held[cid]=dict(goal=job['goal'],episode=str(obs.episode_id),fid=fid,ix=ix,
                                         bbox=list(row['bbox']),source_step=job['step'],step=int(obs.step_count),
                                         advice=verdict,reason=str(ans.get('reason') or '')[:300],crop=images[1][1])
                self._note(obs,'cue_evidence',job,cid=cid,advisory=True,verdict=verdict,reason=ans.get('reason'),
                           rgb_sha256=digest(job['rgb']),evidence_sha256=digest(images[1][1]),
                           native_locator_sha256=digest(panel),bbox=row.get('bbox'),crop_rect=rect,
                           ledger_status=row.get('status'),receipt={})
        job['cids'].remove(cid)
        job.update(phase='evidence' if job['cids'] else 'done',retries=0)

    def _held_valid(self,obs,cid,entry):
        row=self._proposal_queue.get(cid,{})
        if (entry['goal']!=obs.goal_text or entry['episode']!=str(obs.episode_id) or row.get('frame_id')!=entry['fid']
                or row.get('status') not in ('pending','uncertain') or row.get('goal_index')!=entry['ix']
                or cid in self.instance_store._candidate_to_observation):
            return False
        if entry['ix'] is not None and entry['ix'] in self._goal_found:
            return False
        spot=row.get('pixel_norm')
        return bool(spot and self._registered_spot_at(entry['fid'],spot) is None and not self._spot_rejected(entry['fid'],spot))

    def _held_options(self,obs):
        self._init_cues()
        owner=(str(obs.episode_id),obs.goal_text)
        if self._held_owner is not None and owner!=self._held_owner:
            self._held_out_of_task.update(cid for cid,e in self._held.items() if (e['episode'],e['goal'])!=owner)
        self._held_owner=owner
        rank={'ACCEPT':0,'UNCERTAIN':1,'REJECT':2}
        valid=[(cid,e) for cid,e in self._held.items() if self._held_valid(obs,cid,e)]
        return sorted(valid,key=lambda p:(rank[p[1]['advice']],self._held_trial.get(p[0],-1),-p[1]['step'],p[0]))

    def _route_source(self,obs):
        if self.target_instance_id is not None:
            # No provisional cue may override an explicit target, including a reported/invalid one.
            node=self.instance_store.get(self.target_instance_id)
            return super()._route_source(obs) if node is not None and not node.reported else None
        candidates=[(cid,e) for cid,e in self._held_options(obs) if cid not in self._route_used and e['advice']!='REJECT']
        if candidates:
            pair=next((p for p in candidates if self._route_progress is not None and p[0]==self._route_key),candidates[0])
            cid,e=pair
            return dict(cid=cid,fid=e['fid'],bbox=e['bbox'],iid=None,step=self._proposal_queue[cid]['step'])
        native=super()._route_source(obs)
        if native:
            cid=native['cid']
            row=self._proposal_queue.get(cid,{})
            spot=row.get('pixel_norm')
            if (cid in self._held_out_of_task or
                    (cid in self._held and not self._held_valid(obs,cid,self._held[cid])) or
                    (spot and (self._registered_spot_at(native['fid'],spot) is not None or self._spot_rejected(native['fid'],spot)))):
                return None
        return native

    def _route_action(self,obs,slot):
        self._route_state(obs)
        # An earlier no-geometry dispatch had no issued leg to interrupt; rotating to
        # another cue must not exhaust the first cue's lifetime.
        if self._route_progress is None and self._route_first_action is None:
            self._route_key=None
        return super()._route_action(obs,slot)

    def _route_inputs(self,obs,src):
        cid=src['cid']
        self._held_trial[cid]=int(obs.step_count)
        self._route_log(obs,'held_geometry_requested',cid=cid,source_frame=src['fid'],source_kind='advisory' if cid in self._held else 'native')
        value,why=super()._route_inputs(obs,src)
        if value is not None and not isinstance(getattr(self,'_route_channel',None),RouteReceipt):
            self._route_channel=RouteReceipt(self,getattr(self,'_route_channel',None))
        return value,why

    def _build_decider_input(self,observation,local_map=False):
        state,map_png=super()._build_decider_input(observation,local_map=local_map)
        rows=self._held_options(observation)
        self._pending_decision_images[:]=[(k,v) for k,v in self._pending_decision_images if not k.startswith('original_color_')]
        if rows:
            state=dict(state)
            state['candidate_appearance_advice']={
                'meaning':'Independent first-pass advice only. You decide. Inspect one instance per candidate; original color crops show appearance and grayscale SAM locators show geometry only.',
                'candidates':[dict(candidate_id=cid,frame_id=e['fid'],advice=e['advice'],reason=e['reason'],
                                   status=self._proposal_queue[cid]['status']) for cid,e in rows[:12]]}
            # Include a single clean color crop in the outgoing native attachment list. Use a
            # single slot; preserve current RGB, goal images, map and native action selection.
            cid,e=rows[0]
            label='original_color_'+cid
            if not self._goal_images_payload():
                self._pending_decision_images.append((label,e['crop']))
                state['candidate_appearance_advice']['original_color_image']=label
        return state,map_png

    def _explore_follow(self,observation):
        self._route_state(observation)
        opts=[(c,e) for c,e in self._held_options(observation) if c not in self._route_used and e['advice']!='REJECT']
        safe=(self.mode=='explore' and not self._scanning and not self._adjusting and not self._last_motion_failed
              and not self._explore_recovery_stage and self.target_instance_id is None)
        slot=(safe,self._explore_follower is not None,tuple(c for c,e in opts))
        if slot!=self._held_slot_state:
            self._held_slot_state=slot
            self._route_log(observation,'held_slot',safe=safe,follower=self._explore_follower is not None,
                            candidates=list(slot[2]),target=self.target_instance_id)
        if (opts and safe and self._explore_follower is None and self.decision_loop is not None and
                int(observation.step_count)-self._held_last_ask>=self.max_leg):
            self._held_last_ask=int(observation.step_count)
            self._route_log(observation,'held_native_consult',candidates=list(slot[2]))
            # The official decision may reject, start a scan, choose an instance or activate
            # its frontier follower. Only that last path re-enters the native explore slot.
            action=self._choose_high_level_target(observation,'world_state_updated')
            if action is not None:return action
        return super()._explore_follow(observation)
