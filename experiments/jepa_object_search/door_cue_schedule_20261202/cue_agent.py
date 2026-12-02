"""Opt-in scheduling of raw white-door cues, before the existing SAM/JEPA path."""
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'door_mask_candidates_20261202'))
from candidate_agent import MaskCandidateAgent
from persistent_agent import category, overlap, usable_box
from door_agent import read_source


def thumbnail(rgb):
    return cv2.resize(np.asarray(rgb)[..., :3], (32, 32), interpolation=cv2.INTER_AREA).astype(np.int16)


def same_source(a, b):
    if overlap(a['box'], b['box']) < .70:
        return False
    if a['frame_id'] == b['frame_id']:
        return True
    left, right = a.get('view'), b.get('view')
    if left is None or right is None or np.abs(left-right).mean() > 3:
        return False
    x,y,u,v = np.clip(np.rint(np.asarray(b['box'])*32/518).astype(int), 0, 32)
    return u>x and v>y and np.abs((left-right)[y:v,x:u]).mean() <= 3


class CueScheduleAgent(MaskCandidateAgent):
    def _review_init(self):
        super()._review_init()
        self._init_cue_schedule()

    def _init_cue_schedule(self):
        self._cue_queue = {}
        self._cue_locks = []
        self._cue_last_view = None
        self._cue_sample_step = -100
        self._cue_flush_step = -100

    def _remember_unregistered(self, obs):
        if category(obs.goal_text) != 'door' or not re.search(r'\bwhite\b', obs.goal_text, re.I):
            return super()._remember_unregistered(obs)
        info = self._last_feed_info or {}
        fid = info.get('frame_id')
        if fid is None or not info.get('is_keyframe') or fid == self._rv_last_raw_frame:
            return
        step = int(obs.step_count)
        view = thumbnail(obs.rgb)
        change = None if self._cue_last_view is None else float(np.abs(view-self._cue_last_view).mean())
        if step < 16 or step % 6 == 0:
            reason = 'periodic'
        elif change is None:
            reason = 'first_view'
        elif obs.previous_action in (2, 3, 4, 5) and change >= 6:
            reason = 'changed_heading'
        elif step-self._cue_sample_step >= 2 and change >= 16:
            reason = 'changed_scene'
        else:
            return
        self._cue_last_view, self._cue_sample_step = view, step
        self._rv_last_raw_frame = fid
        self._door_event(obs, 'cue_detector_sample', source_step=step, frame=int(fid), trigger=reason)
        image = cv2.resize(np.asarray(obs.rgb)[...,:3], (518,518), interpolation=cv2.INTER_AREA)
        try:
            boxes = self._control_vision._boxes(image, 'door')
        except (OSError, RuntimeError, TimeoutError, EOFError, ValueError, cv2.error) as exc:
            self._rv_log(obs,None,'unregistered_detector_unavailable',reason=type(exc).__name__)
            return
        self._rv_current = (step,'door',image,boxes)
        for rank,(box,confidence) in enumerate(sorted(boxes,key=lambda x:-x[1])[:2]):
            if confidence < .52 or not usable_box(SimpleNamespace(frame_id=fid,bbox=box)):
                continue
            raw = dict(frame_id=int(fid), step=step, box=tuple(float(v) for v in box),
                       confidence=round(float(confidence),4))
            # The upper model continues to receive its original, bounded raw-cue summary.
            self._rv_raw[fid,rank] = raw
            if len(self._rv_raw)>8:
                del self._rv_raw[next(iter(self._rv_raw))]
            self._rv_log(obs,None,'unregistered_visual_cue',confidence=raw['confidence'])
            lead = dict(raw, view=view, offered=0, last_offer=-1)
            key = (int(fid),raw['box'])
            duplicates = [k for k,v in self._cue_queue.items() if same_source(v,lead)]
            if duplicates:
                old = self._cue_queue[duplicates[0]]
                if old['confidence'] >= lead['confidence']:
                    continue
                # Preserve the waiting history when a clearer equivalent source replaces it.
                lead['offered'],lead['last_offer'] = old['offered'],old['last_offer']
                del self._cue_queue[duplicates[0]]
            self._cue_queue[key] = lead
            self._door_event(obs,'cue_queued',source_step=step,frame=int(fid),region=list(raw['box']),
                             confidence=raw['confidence'])

    def _store_cooldown(self, obs, source, rows):
        step = int(obs.step_count)
        source_view = thumbnail(source.rgb) if getattr(source,'rgb',None) is not None else None
        store = self.instance_store
        for row in rows:
            native = row['native']
            oid = getattr(store,'_candidate_to_observation',{}).get(native.get('candidate_id'))
            iid = getattr(store,'_observation_to_instance',{}).get(oid)
            self._cue_locks.append(dict(frame_id=int(source.frame),box=tuple(native['bbox']),view=source_view,
                                        iid=iid,until=step+25))
        self._door_event(obs,'cue_local_cooldown',source_step=source.step,regions=len(rows),until=step+25)

    def _handoff(self,obs,source,rows):
        self._door = None
        registered = self._stage_matched_doors(obs,source,rows)
        store = self.instance_store
        linked = []
        for row in rows:
            oid = store._candidate_to_observation.get(row['native']['candidate_id'])
            iid = store._observation_to_instance.get(oid)
            if iid is not None and store.get(iid) is not None:
                linked.append(row)
        if linked:
            self._store_cooldown(obs,source,linked)
        if registered:
            return self._choose_high_level_target(obs,'world_state_updated')
        return None

    def _locked_source(self,lead):
        store = self.instance_store
        for lock in self._cue_locks:
            if same_source(lock,lead):
                return True
            if lock['iid'] is None:
                continue
            node = store.get(lock['iid'])
            for oid in getattr(node,'observation_ids',()):
                record = store.observations.get(oid)
                if (record is not None and record.frame_id==lead['frame_id'] and usable_box(record)
                        and overlap(record.bbox,lead['box'])>=.70):
                    return True
        return False

    def _pick_source_ready(self,lead):
        current,_ = self._frame_ids_from_feed()
        return self._frame_registration_ready(lead['frame_id'],current)

    def _try_begin(self,obs):
        step = int(obs.step_count)
        if self._door is not None or step < self._door_cooldown:
            return
        self._cue_locks = [r for r in self._cue_locks if step < r['until']]
        eligible = []
        waiting = False
        for key,lead in list(self._cue_queue.items()):
            if self._locked_source(lead):
                del self._cue_queue[key]
                self._door_event(obs,'cue_known_source_skipped',source_step=lead['step'])
                continue
            if not self._pick_source_ready(lead):
                waiting = True
                continue
            if lead['last_offer']!=step:
                if lead['offered'] >= 12:
                    del self._cue_queue[key]
                    self._door_event(obs,'cue_expired_after_eligible_slots',source_step=lead['step'])
                    continue
                lead['offered']+=1
                lead['last_offer']=step
            eligible.append((key,lead))
        if waiting and step-self._cue_flush_step>=3:
            self.client.flush_map()
            self._cue_flush_step=step
        if not eligible:
            return
        key,lead = max(eligible,key=lambda pair:(pair[1]['offered'],pair[1]['confidence'],pair[1]['step']))
        self._door_event(obs,'cue_review_started',source_step=lead['step'],frame=lead['frame_id'],
                         region=list(lead['box']),age=step-lead['step'])
        selected = self._select_frame(obs,lead['frame_id'],lead['step'],lead['box'])
        if selected is None:
            if read_source(self.client,lead['frame_id']) is None:
                lead['offered'] = max(0,lead['offered']-1)
                self._door_event(obs,'cue_source_rgb_pending',source_step=lead['step'])
                return
            del self._cue_queue[key]
            self._door_event(obs,'cue_no_selected_region',source_step=lead['step'])
            return
        del self._cue_queue[key]
        self._door_attempted.add(lead['frame_id'])
        self._door = SimpleNamespace(first=selected,start=step,last_call=step,attempts=1,plan=None,old=None,
                                     pose=None,seen=set(),memory={},distinct_pair_seen=False)
