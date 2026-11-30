"""Exercise pending, unavailable, re-entry and late corroboration through native report/scan handlers."""
import json
import tempfile
from types import SimpleNamespace

import numpy as np
from check_native import ADAPTED,HERE,PANEL,host,read,restore
from claim_visual import VisualClaimVerifier


class ControlledEvidence(VisualClaimVerifier):
    def __init__(self):
        super().__init__()
        self.previous_lengths=[]

    def detect(self,rgb,label):
        tag=int(rgb[0,0,0])
        boxes={1:[40,35,60,65],2:[69,35,89,65]}
        return [dict(bbox=boxes[tag],score=.9)] if tag in boxes else []

    def assess(self,agent,obs,node,*,pending=False,yaw_deg=0.,previous=(),hfov=90):
        self.previous_lengths.append(len(previous))
        return self.assess_rgb("clock",obs.rgb,triggered=True,pending=pending,
                               yaw_deg=yaw_deg,previous=previous,hfov=hfov)


def attempt(agent,obs,claim,step,previous,tag,first=False):
    obs.step_count=step;obs.previous_action=previous
    obs.rgb=None if tag is None else np.full((100,100,3),tag,dtype=np.uint8)
    agent._last_observation=obs;agent._last_frontier_step=step
    agent._review_feedback(obs)
    if first:
        decision=SimpleNamespace(action="REPORT_FOUND",target_id=claim["instance_id"])
        return agent._execute_decider_result(obs,decision,"arrival")
    return agent._handle_scan(obs)


def main():
    eid,=[r["episode_id"] for r in read(PANEL)["rows"] if r["ordinal"]==1]
    receipt=ADAPTED/(eid+".json")
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        visual=ControlledEvidence()
        a,p,ep=host(receipt,temp,visual)
        c=ep["paper"]["agent_trace"]["final_memory"]["report_claims"][0]
        t=c["step"]; obs=restore(a,p,ep,c,1)
        a._verification_view_action=lambda o,n:3 if o.step_count==t+2 else 2
        actions=[]
        for i,tag in enumerate((1,None,0,2)):
            actions.append(attempt(a,obs,c,t+i,actions[-1] if actions else 1,tag,i==0))
            if i<3:assert a._reported_count==0 and a._rr_pending[c["instance_id"]]["visual_pending"]
        assert actions==[2,2,3,6] and a._reported_count==1 and not a._rr_pending
        assert len(a.instance_store.report_claims)==1
        visual=ControlledEvidence();a,p,ep=host(receipt,temp,visual);obs=restore(a,p,ep,c,1)
        a._verification_view_action=lambda o,n:1 if o.step_count==t else 2
        move1=attempt(a,obs,c,t,1,1,True)
        move2=attempt(a,obs,c,t+1,move1,2)
        assert move1==1 and move2==2 and visual.previous_lengths==[0,0] and a._reported_count==0
        visual=ControlledEvidence();a,p,ep=host(receipt,temp,visual);obs=restore(a,p,ep,c,1)
        for i in range(7):attempt(a,obs,c,t+i,2 if i else 1,0,i==0)
        s=a._rr_pending[c["instance_id"]]
        assert s["actions"]==6 and a._rr_active is None
        node=a.instance_store.get(c["instance_id"])
        record=a.instance_store.observations[node.observation_ids[0]]
        record.bbox=[100,100,160,160]
        attempt(a,obs,c,t+7,1,0,True)
        assert s["actions"]==6 and a._rr_active is None and a._reported_count==0
    result=dict(controlled_detector_release_actions=actions,emitted_official_claims=1,
                unavailable_kept_pending=True,translation_discarded_previous_bearing=True,
                changed_box_same_keyframe_did_not_reopen=True,paid_calls=0)
    (HERE/"pending_contract.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":main()
