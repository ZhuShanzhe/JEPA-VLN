"""Make reobservation conditional on reachability and same-instance visibility."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

VOXEL_M = .12
REVIEW_LIMIT = 5
LOOK_LIMIT = 4
EXCLUSION_REASONS = {'wrong_category', 'wrong_attribute', 'clear_nonobject'}


def review_outcome(answer, valid_masks):
    """Classify the existing exact-frame Sol response for motion control only."""
    if not isinstance(answer, dict) or not isinstance(answer.get('relook_assessment'), dict):
        return 'insufficient', None
    assessment = answer['relook_assessment']
    mask = assessment.get('mask_id')
    if type(mask) is not int or mask not in valid_masks or assessment.get('same_reference') is not True:
        return 'insufficient', None
    evidence = assessment.get('evidence')
    if assessment.get('clear_physical_evidence') is not True or not isinstance(evidence,str) or not evidence.strip():
        return 'insufficient', mask
    reason = assessment.get('reason_code')
    if assessment.get('verdict') == 'excluded' and isinstance(reason,str) and reason in EXCLUSION_REASONS:
        return 'excluded', mask
    if assessment.get('verdict') == 'evidence_ready' and mask == answer.get('source_match_mask_id'):
        return 'evidence_ready', mask
    return 'insufficient', mask


def framing_score(box):
    clipped = np.clip(np.asarray(box,dtype=float),0,1)
    size = np.maximum(0,clipped[2:]-clipped[:2])
    center = (clipped[:2]+clipped[2:])*.5
    margin = min(*clipped[:2],*(1-clipped[2:]))
    return float(np.sqrt(size.prod())*(1-np.max(np.abs(center-.5)))*(.5+.5*np.clip(margin/.05,0,1)))


def predicted_improvement(score, baseline):
    return score >= baseline + max(.008,.18*baseline)


@dataclass
class SightVolume:
    occupied: set

    @classmethod
    def from_snapshot(cls, frames, alignment, scale, target):
        anchor = np.asarray(target) * scale
        cells = set()
        recent = sorted(frames, key=lambda frame: int(frame['frame_id']))[-48:]
        for frame in recent:
            points = np.asarray(frame['points']).reshape(-1, 3)
            points = points[np.isfinite(points).all(axis=1)] @ alignment.T * scale
            near = np.max(np.abs(points - anchor), axis=1) <= 5.
            cells.update(map(tuple, np.unique(np.floor(points[near] / VOXEL_M).astype(int), axis=0)))
        return cls(cells)

    def blocked(self, camera, anchor):
        start, end = np.asarray(camera), np.asarray(anchor)
        delta = end - start
        length = np.linalg.norm(delta)
        if length < .48:
            return False
        # The endpoints may contain the camera's near clutter and the target surface.
        samples = np.arange(.19, length - .25, VOXEL_M / 2)
        cells = np.unique(np.floor((start + samples[:, None] * delta / length) / VOXEL_M).astype(int), axis=0)
        hits = {tuple(voxel) for voxel in cells if tuple(voxel) in self.occupied}
        offsets = tuple(np.eye(3, dtype=int))
        return any(tuple(np.asarray(cell) + offset) in hits for cell in hits for offset in offsets)


def target_patch(original, mask, xy):
    """Use pixels centered in the selected segment, with local context for matching."""
    bgr = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape[:2] != mask.shape or not np.any(mask):
        return None
    height, width = mask.shape
    x, y = np.asarray(xy) * np.array([width, height]) / 1000
    ys, xs = np.nonzero(mask)
    index = np.argmin((xs - x) ** 2 + (ys - y) ** 2)
    radius = int(np.clip(np.sqrt(len(xs)) * .45, 12, 26))
    x, y = int(xs[index]), int(ys[index])
    left, right = max(0, x - radius), min(width, x + radius + 1)
    top, bottom = max(0, y - radius), min(height, y + radius + 1)
    return cv2.cvtColor(bgr[top:bottom, left:right], cv2.COLOR_BGR2GRAY)


def track_patch(patch, live):
    """Conservative image continuity cue. It never grants a registration or report."""
    if patch is None or min(patch.shape) < 10 or float(patch.std()) < 7.:
        return None
    image = cv2.cvtColor(live, cv2.COLOR_RGB2GRAY)
    results = []
    for scale in (.8, 1., 1.25):
        template = cv2.resize(patch, None, fx=scale, fy=scale)
        height, width = template.shape
        scores = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        _, best, _, (x, y) = cv2.minMaxLoc(scores)
        scores[max(0, y-height):y+height+1, max(0, x-width):x+width+1] = -1
        _, other, _, _ = cv2.minMaxLoc(scores)
        results.append((best, best - other, (x + width / 2, y + height / 2)))
    best, margin, (x, y) = max(results)
    if best < .84 or margin < .055:
        return None
    return x / image.shape[1], y / image.shape[0], best


def next_camera_action(pitch, desired_pitch, yaw_error, tried):
    """Search at the current position, preferring a view toward the observed cue."""
    if desired_pitch - pitch > 16 and pitch < 74 and 4 not in tried:
        return 4
    if pitch - desired_pitch > 16 and pitch > -74 and 5 not in tried:
        return 5
    turn = 2 if yaw_error > 0 else 3
    if abs(yaw_error) > math.radians(18) and turn not in tried:
        return turn
    return next((action for action in (4, 5, turn, 5-turn) if action not in tried
                 and not (action == 4 and pitch >= 74) and not (action == 5 and pitch <= -74)), None)


class SightlineRelook:
    def _review_budget(self, job):
        owner = self._proposal_queue
        if getattr(self,'_sightline_budget_owner',None) is not owner:
            self._sightline_budget_owner = owner
            self._sightline_budgets = {}
        key = job.get('sightline_key',(job['frame'],job.get('mask_id',job.get('cid'))))
        job['sightline_key'] = key
        return self._sightline_budgets.setdefault(key,dict(reviewed=set(),closed=False))

    def _make_fresh_candidate(self, obs, lease):
        fresh, action, depth = super()._make_fresh_candidate(obs,lease)
        if fresh is not None:
            self._review_budget(lease['original'])
            fresh['sightline_key'] = lease['original']['sightline_key']
        return fresh, action, depth

    def _available_review_sources(self, obs):
        return [job for job in super()._available_review_sources(obs) if not self._review_budget(job)['closed']]

    def _chat(self, obs, job, kind, prompt, images):
        retained = job.get('retained_pre_turn')
        if kind!='native_cue_select' or not retained:
            return super()._chat(obs,job,kind,prompt,images)
        prompt += (
            '\nIndependently assess the earlier referenced object for reobservation. Include '
            '"relook_assessment":{"verdict":"evidence_ready|insufficient|excluded",'
            '"mask_id":number or null,"same_reference":boolean,"clear_physical_evidence":boolean,'
            '"reason_code":"wrong_category|wrong_attribute|clear_nonobject|insufficient|physical_part",'
            '"evidence":"brief visible physical evidence"}. Evidence_ready requires a visible diagnostic '
            'physical part of the same candidate, not a resemblance or a nearby same-category object. '
            'Use excluded only if that same earlier reference is clearly visible now and a diagnostic feature '
            'clearly rules it out. A different visible object, an ambiguous reflection, glare, low detail, '
            'an obscured or tiny candidate, and an offscreen reference are insufficient and never exclusions. '
            'Name a current numbered SAM mask only when it corresponds to the earlier reference. '
            'This field controls reobservation only; keep the original selection and acceptance rules.'
        )
        out = super()._chat(obs,job,kind,prompt,images)
        if isinstance(out,dict) and isinstance(out.get('relook_assessment'),dict):
            meta,_ = self.client.som_segment(job['fid'])
            if meta.get('frame_id')==job['fid']:
                masks = {m['mask_id']:m for m in meta.get('masks',[])}
                decision, mask = review_outcome(out,masks)
                retained['motion_review'] = decision,mask
                observed = masks.get(mask)
                if observed is not None:
                    retained['observed_framing'] = framing_score(np.asarray(observed['bbox'])/1000)
                if decision=='excluded' and isinstance(out.get('selected'),list):
                    out['selected'] = [entry for entry in out['selected']
                                       if not isinstance(entry,dict) or entry.get('mask_id')!=mask]
                    if retained.get('source_match')==mask:
                        retained.pop('source_match')
                    if out.get('source_match_mask_id')==mask:
                        out['source_match_mask_id'] = None
        return out

    def _note(self, obs, event, job, **details):
        if event=='early_appearance_review' and job.get('retained_pre_turn'):
            job.setdefault('sightline_appearance',{})[details['mask_id']] = details.get('verdict')
        return super()._note(obs,event,job,**details)

    def _retain_is_open(self, job):
        # Unselected cues use the snapshot planner. Other retained jobs keep their native route.
        return not job.get('unselected') and super()._retain_is_open(job)

    def _same_snapshot_plan(self, obs, job, snapshot):
        if self._review_budget(job)['closed']:
            return 'sightline_candidate_closed'
        self._sight_snapshot = snapshot[0]
        try:
            reason = super()._same_snapshot_plan(obs, job, snapshot)
        finally:
            self._sight_snapshot = None
        if reason is None and 'sight_goal_xy' in job:
            job['visibility_enforced'] = True
        return reason

    def _relook_options(self, geom, scale, distinct_view):
        if not geom['relook_job'].get('unselected') or not getattr(self, '_sight_snapshot', None):
            return None
        origin = self.align_R @ geom['camera'][:3, 3]
        target = self.align_R @ geom['point']
        relative = target[:2] - origin[:2]
        norm = np.linalg.norm(relative)
        if norm < .10 / scale:
            return None
        facing = relative / norm
        side = np.array([-facing[1], facing[0]])
        current = np.array([self.follower.x, self.follower.y])
        offsets = [(current-origin[:2])*scale]
        offsets += [distance*facing + lateral*side
                    for distance in (-.60, -.30, 0., .35, .75, 1.20, 1.7, 2.25, 2.7)
                    for lateral in (0., -.35, .35, -.65, .65)]
        volume = SightVolume.from_snapshot(self._sight_snapshot, self.align_R, scale, target)
        return offsets, volume, current

    def _allow_relook_position(self, geom, point, origin, scale, options):
        if options is None:
            return True
        job = geom['relook_job']
        if any(np.linalg.norm((point - prior) * scale) < .33 for prior in job.get('failed_sight_positions', [])):
            return False
        _, volume, _ = options
        target = self.align_R @ geom['point']
        return not volume.blocked(np.r_[point, origin[2]]*scale, target*scale)

    def _choose_relook_position(self, geom, valid, options, scale):
        if options is None:
            return max(valid, key=lambda row:row['score']+.16*min(row['view_offset'],2.)-.027*row['meters'], default=None)
        current = options[2]
        job = geom['relook_job']
        baseline = max(framing_score(geom['box']),job.get('sight_observed_framing',0.))
        valid = [row for row in valid if predicted_improvement(row['score'],baseline)]
        # Do not reward larger displacements at the expense of a well framed target.
        best = max(valid, key=lambda row:row['score']-.10*row['meters']-.045*np.linalg.norm((row['xy']-current)*scale),default=None)
        if best is not None:
            job['sight_goal_xy'] = np.asarray(best['xy'])
            job['sight_anchor'] = self.align_R @ geom['point']
        return best

    def _sightline_action(self, obs, job, proposed, arrived):
        if not job.get('visibility_enforced'):
            return None
        budget = self._review_budget(job)
        if budget['closed'] or len(budget['reviewed'])>=REVIEW_LIMIT:
            return self._finish_sightline(obs,job,False,'sightline_review_budget_exhausted')
        step = int(obs.step_count)
        current = self._remember_route_image(obs, job)
        if 'sight_patch' not in job:
            job['sight_patch'] = target_patch(job['orig'], job['mask'], job['xy'])
        tracked = track_patch(job['sight_patch'], current['live'])
        pitch = self._early_mount_pitch + 30*(self.calibrator.actions.count(4)-self.calibrator.actions.count(5))
        camera_xy = np.array([self.follower.x, self.follower.y])
        bearing = np.asarray(job['sight_anchor'])[:2] - camera_xy
        yaw_error = math.remainder(math.atan2(bearing[1], bearing[0])-self.follower.yaw, math.tau)
        scan = job.setdefault('sight_scan', [])
        prior_attempt = job.get('last_sight_review_step', -100)
        if tracked is not None and not arrived and not scan:
            return None
        if proposed in (1,2,3) or arrived or scan:
            if step != prior_attempt and (tracked is not None or scan or arrived):
                # Submit an actual, pose-bound RGB for the unchanged same-instance review.
                # Review at most once per two actions unless this is the first arrival.
                if step-prior_attempt >= 2 or arrived and not job.get('arrival_sight_reviewed'):
                    job['last_sight_review_step'] = step
                    job['arrival_sight_reviewed'] = bool(arrived)
                    fid = self._tool_capture_frame().get('frame_id')
                    if type(fid) is int:
                        current['ids'] = (fid,*current['ids'])
                    row = self._attach_exact_route_frame(current,{job['frame']})
                    if row is not None and row['digest'] not in budget['reviewed']:
                        result = self._review_sightline_view(obs,job,row,budget)
                        if result is not None:
                            return result
                        retained = self._cue_frames.get(row['fid'],{}).get('retained_pre_turn',{})
                        if retained.get('observed_framing',0.)>0:
                            return self._replan_sightline(obs,job,camera_xy)
            # A fresh model-ranked alternative may take one step to test its view.
            # Further translation is gated again by real image continuity.
            if proposed in (2,3) and job.get('sight_probe_move') and not scan:
                return None
            if proposed == 1 and not arrived and (tracked is not None or job.pop('sight_probe_move',False)):
                scan.clear()
                return None
            if not scan:
                # Original cue position says which way to look, before assuming the map aim is right.
                source_y = float(job['xy'][1]) / 1000
                local_pitch = max(job['tilt'],pitch+30) if source_y < .26 else min(job['tilt'],pitch-30) if source_y > .74 else job['tilt']
                job['sight_scan_pitch'] = float(np.clip(local_pitch,-75,75))
            look = next_camera_action(pitch,job['sight_scan_pitch'],yaw_error,scan) if len(scan)<LOOK_LIMIT else None
            if look is not None:
                scan.append(look)
                self._retained_offered=(step,job['cid'],look)
                self._route_log(obs,'sightline_search_action',source_frame=job['frame'],action=look,pitch=pitch,
                                arrived=bool(arrived),tracking=tracked is not None)
                return look,False,False
            return self._replan_sightline(obs,job,camera_xy)
        return None

    def _review_sightline_view(self, obs, job, row, budget):
        budget['reviewed'].add(row['digest'])
        handed_off = self._handoff_retained_frame(obs,job,row)
        reviewed = self._cue_frames.get(row['fid'],{})
        details = reviewed.get('retained_pre_turn',{})
        decision, mask = details.get('motion_review',('insufficient',None))
        if decision=='evidence_ready' and reviewed.get('sightline_appearance',{}).get(mask) in ('REJECT','UNCERTAIN'):
            decision = 'insufficient'
        job['sight_observed_framing'] = max(job.get('sight_observed_framing',0.),details.get('observed_framing',0.))
        self._route_log(obs,'sightline_review_decision',source_frame=job['frame'],frame=row['fid'],
                        decision=decision,mask_id=mask,attempt=len(budget['reviewed']),native_handoff=handed_off)
        if decision=='excluded':
            return self._finish_sightline(obs,job,False,'source_candidate_explicitly_excluded')
        if handed_off and decision=='evidence_ready':
            return self._finish_sightline(obs,job,True,'diagnostic_same_instance_frame_sent_for_native_review')
        if len(budget['reviewed'])>=REVIEW_LIMIT:
            return self._finish_sightline(obs,job,False,'sightline_review_budget_exhausted')
        return None

    def _finish_sightline(self, obs, job, ready, reason):
        self._review_budget(job)['closed'] = True
        return self._resume_after_snapshot(obs,job,ready,reason)

    def _replan_sightline(self, obs, job, current_xy):
        tried = job.get('sight_replans',0)
        if tried >= REVIEW_LIMIT-1:
            return self._finish_sightline(obs,job,False,'no_more_improving_observation_positions')
        job['failed_sight_positions'] = [*job.get('failed_sight_positions',[]),current_xy.copy(),job['sight_goal_xy'].copy()]
        job.update(sight_replans=tried+1,sight_scan=[],sight_probe_move=True,arrival_sight_reviewed=False)
        snapshot = self._read_relook_snapshot()
        reason = self._same_snapshot_plan(obs,job,snapshot) if snapshot is not None else 'no_consistent_map'
        self._route_log(obs,'sightline_replan',source_frame=job['frame'],attempt=tried+1,reason=reason)
        if reason is not None:
            return self._finish_sightline(obs,job,False,reason)
        action, arrived = self.follower.next_action()
        gated = self._sightline_action(obs,job,action,arrived)
        if gated is not None:
            return gated
        if action not in (1,2,3,4,5):
            return self._resume_after_snapshot(obs,job,False,'no_followable_sightline_action')
        self._retained_offered=(int(obs.step_count),job['cid'],int(action))
        return int(action),False,False


def install_sightline_relook(agent):
    agent.__class__=type('SightlineRelookAgent',(SightlineRelook,type(agent)),{})
