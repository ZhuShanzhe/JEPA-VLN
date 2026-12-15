"""Optional local exploration proposal and prefix execution, independent of native reporting."""
import math
import numpy as np
from routes import choices


def candidate_mask(features,admitted,options,allow_preview_turn):
    if not allow_preview_turn:
        return admitted
    turning=np.array([plan[0] in (2,3) for _,plan in options])
    return admitted | (turning & (features[:,9]==0))


def _select(ranker,image_vector,cells,remaining,allow_preview_turn):
    from inputs import proposal_inputs
    current,features,admitted=proposal_inputs(image_vector,cells)
    options=choices()
    mask=candidate_mask(features,admitted,options,allow_preview_turn)
    ids=np.flatnonzero(mask & np.array([len(plan)<=remaining for _,plan in options]))
    if not len(ids):
        return None
    scores=np.asarray(ranker.score(current,features[ids],mode="explore"))
    if scores.shape!=ids.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid route scores")
    return options[ids[int(np.argmax(scores))]]


def choose(ranker,image_vector,cells,remaining):
    return _select(ranker,image_vector,cells,remaining,False)


def request_prefix(ranker,image_vector,cells,remaining):
    """An unobserved first segment permits a preview turn, never an unchecked translation."""
    selected=_select(ranker,image_vector,cells,remaining,True)
    if selected is None:
        return None
    family,plan=selected
    return family,DetourPrefix(plan,remaining)


class DetourPrefix:
    """One caller-owned route. Controls consume no steps until the native loop actually acts."""
    def __init__(self,plan,remaining):
        if not plan or len(plan)>remaining or any(a not in (1,2,3) for a in plan):
            raise ValueError("Unsupported route or insufficient remaining budget")
        self.plan=tuple(plan)
        self.index=0
        self.pending=None
        self.reason=None

    def next_action(self,step,remaining,pose,clearance,epoch):
        if self.reason or remaining<=0 or self.index==len(self.plan):return None
        if self.pending:
            if step==self.pending[0]:
                return self.pending[1]
            self.reason="missing_action_feedback"
            return None
        action=self.plan[self.index]
        if epoch is None or pose is None or not np.isfinite(pose).all():
            self.reason="replan_without_registered_pose";return None
        if action==1 and clearance.sweep(*pose)["state"]!="clear":
            self.reason="replan_without_clear_prefix";return None
        self.pending=(step,action,tuple(pose),epoch)
        return action

    def acknowledge(self,step,executed,pose,epoch,bumped=False):
        if self.pending is None:return False
        old_step,a,old_pose,old_epoch=self.pending
        self.pending=None
        if (step!=old_step+1 or executed!=a or pose is None or not np.isfinite(pose).all()
                or epoch!=old_epoch or bumped):
            self.reason="replan_after_feedback";return False
        x,z,h=old_pose
        if a==1:x-=.25*math.sin(h);z+=.25*math.cos(h)
        else:h+=(1 if a==2 else -1)*math.pi/6
        if math.dist((x,z),pose[:2])>.10 or abs(math.remainder(h-pose[2],math.tau))>math.radians(12):
            self.reason="replan_after_pose_deviation";return False
        self.index+=1
        return True
