"""Opt-in three-tier identity decisions using the existing navigation and report gates."""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'door_spatial_jepa_20261202'))
from spatial_agent import SpatialDoorAgent, branch, _revision
from door_perception import measure
from reuse_matcher import nominate
from confirmation import Review, Thresholds, MAX_TRACK_GAP_M, MIN_YAW_RAD, MIN_MOVE_M


def independent(pose,previous,scale):
    angle=abs(math.remainder(pose[2]-previous[2],2*math.pi))
    move=math.dist(pose[:2],previous[:2])*scale
    return angle>=MIN_YAW_RAD or move>=MIN_MOVE_M


def operating_thresholds():
    return Thresholds(**json.loads((HERE/'operating_thresholds.json').read_text()))


class TieredDoorAgent(SpatialDoorAgent):
    allow_legacy_fallback=False
    track_gap_m=MAX_TRACK_GAP_M

    def _review_init(self):
        super()._review_init()
        self._tiers=operating_thresholds()
        self._trial=None
        self._proposals=None
        self._probe=False
        self._discarded=set()

    def _resolve_spatial(self,obs,old,old_rows,previous_pose,source,new_rows,pose,scale,outputs,identity_only):
        ids=[r['native']['candidate_id'] for r in old_rows]
        scores=np.asarray([outputs[i]['scores'] for i in ids])
        gaps=np.asarray([[np.linalg.norm(a['point']-b['point'])*scale for b in new_rows] for a in old_rows])
        matches=[]
        minimum=0. if self._probe else self._tiers.low
        # The native mutual-best margin applies before any review vote can be recorded.
        for i,values in enumerate(scores):
            j=nominate(values,minimum)
            if (j is None or nominate(scores[:,j],minimum)!=i or
                    gaps[i,j]>self.max_map_disagreement_m):
                continue
            score=float(values[j])
            if self._probe:
                trial=self._trial
                if (old.frame!=trial.references[0][0].frame or not self._matches_seed(new_rows[j],scale)):
                    continue
                decision,value=trial.review.observe(score)
                trial.outcome=decision
                self._door_event(obs,'door_confidence_review_vote',score=round(score,4),decision=decision,
                                 aggregate=None if value is None else round(value,4),views=trial.review.attempts)
                if decision=='confirmed':
                    matches.append((i,j,score,float(gaps[i,j])))
                break
            ref=(old,old_rows[i],previous_pose)
            current=(source,new_rows[j],pose)
            colors={ref[1]['white'],current[1]['white']}
            mode=self._tiers.band(score)
            if mode=='high':
                if identity_only or ('yes' in colors and 'no' not in colors):
                    matches.append((i,j,score,float(gaps[i,j])))
            elif (self._proposals is not None and 'yes' in colors and 'no' not in colors
                  and ref[1]['native']['candidate_id'] not in self._discarded):
                self._proposals.append((score,ref,current))
        if not self._probe:
            self._door_event(obs,'door_confidence_scores',scores=np.round(scores,4).tolist(),
                             low=self._tiers.low,high=self._tiers.high,nominated=len(matches))
        return matches if identity_only else [(j,s,g) for _,j,s,g in matches]

    def _matches_seed(self,row,scale):
        # Re-resolve the seed after map updates, before associating a different crop.
        revision=_revision(self.client)
        seed=self._trial.references[-1][1]
        evidence,_=measure(self.client,[seed],scale)
        return bool(evidence and revision==_revision(self.client) and
                    np.linalg.norm(evidence[0]['point']-row['point'])*scale<=self.track_gap_m)

    def _collect(self,call):
        self._proposals=[]
        try:
            return call(),self._proposals
        finally:
            self._proposals=None

    def _offer(self,obs,group,proposals):
        if not proposals or group is None or self._trial is not None:
            return
        existing=self._pending_door_color
        if existing is not None and len(existing.references)>1:
            return
        score,first,seed=max(proposals,key=lambda item:item[0])
        step=int(obs.step_count)
        trial=SimpleNamespace(references=(first,seed),start=step,group=group,checked=set(),
                              poses=[first[2],seed[2]],last_check=-1,scans=0,outcome=None,
                              review=Review(self._tiers,score))
        self._trial=self._pending_door_color=trial
        group.plan=None
        self._door_event(obs,'door_confidence_review_armed',score=round(score,4),budget=self._tiers.max_reviews)

    def _match_remembered_white(self,obs,group,source,rows,pose,scale):
        inherited=super()._match_remembered_white
        if self._trial is not None:
            return []
        matches,proposals=self._collect(lambda:inherited(obs,group,source,rows,pose,scale))
        if not matches:
            self._offer(obs,group,proposals)
        return matches

    def _review_frame(self,obs,packet,snapshot,rgb,references):
        inherited=super()._review_frame
        if self._probe:
            return inherited(obs,packet,snapshot,rgb,references)
        result,proposals=self._collect(lambda:inherited(obs,packet,snapshot,rgb,references))
        if result is None and self._pending_door_color is not None:
            self._offer(obs,self._pending_door_color.group,proposals)
        return result

    def _finish_tier(self,obs,reason):
        trial=self._trial
        self._door_event(obs,'door_confidence_review_done',reason=reason,views=trial.review.attempts)
        self._discarded.add(trial.references[0][1]['native']['candidate_id'])
        self._trial=self._pending_door_color=None
        trial.group.plan=None

    def _clear_review(self):
        self._trial=None
        return super()._clear_review()

    def _advance(self,obs):
        trial=self._trial
        if trial is None:
            return super()._advance(obs)
        step=int(obs.step_count)
        if (step-trial.start>5*self._tiers.max_reviews or step-trial.group.start>26 or
                step>=int(obs.max_steps)-1):
            self._finish_tier(obs,'action_budget')
            return None
        current=self._fresh_view(obs)
        if current is None:
            if trial.scans<2 and not self._last_motion_failed:
                trial.scans+=1
                return 3 if obs.previous_action==2 else 2
            return None
        packet,snapshot,rgb=current
        trial.scans=0
        pose=packet['map_pose']
        frame=packet['frame_id']
        if (step>trial.start and step>trial.last_check and frame not in trial.checked and
                all(independent(pose,p,packet['scale']) for p in trial.poses)):
            trial.checked.add(frame)
            trial.poses.append(pose)
            trial.last_check=step
            attempts=trial.review.attempts
            self._probe=True
            try:
                # Only the frozen original identity casts a vote for this physical view.
                result=self._review_frame(obs,packet,snapshot,rgb,trial.references[:1])
            finally:
                self._probe=False
            if trial.review.attempts==attempts:
                trial.outcome,_=trial.review.observe(None)
            if trial.outcome=='confirmed':
                self._finish_tier(obs,'identity_confirmed')
                if result is not None and result[3]=='yes':
                    source,row,pose,_=result
                    self._jepa_pose[source.frame]=pose
                    return self._handoff(obs,source,[dict(row,white='yes')])
                if result is not None and result[3]=='uncertain':
                    source,row,pose,_=result
                    self._pending_door_color=SimpleNamespace(
                        references=(trial.references[0],(source,row,pose)),start=step,
                        group=trial.group,checked=set(),last_check=-1,scans=0)
                return None
            if trial.outcome=='exhausted':
                self._finish_tier(obs,'review_limit')
                return None
        return self._next_view(obs,trial.group,packet,None,[],packet['camera_height'])


if __name__=='__main__':
    ordinal,arm,output=sys.argv[1:]
    assert int(ordinal)==32 and arm=='confidence_tiers'
    branch.PANEL[32]=11,28,'white_door_confidence_tiers'
    branch.PersistentRevisitAgent=TieredDoorAgent
    branch.run(32,'new',Path(output))
