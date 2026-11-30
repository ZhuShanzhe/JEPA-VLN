"""Execute the archived plan using the production RGB fallback, withholding all subsequent map poses."""
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

os.environ["RESUME_TEST_ADAPTER"]="most_resume_align_20261130"
from replay_physics import HERE,ROOT,Mirror,delta_yaw,digest
sys.path.insert(0,str(ROOT/"most_resume_align_20261130"))
import align_agent as resume_agent


class LoggedCommit:
    def __init__(self,start,case,actions=(2,2,2,2)):
        self.start=start
        self.case=case
        self.actions=tuple(actions)
        self.calls=0

    def infer(self,packet,meta):
        assert self.calls==0 and self.start==meta["step"] and meta["resume_actions"] is None
        self.calls+=1
        return dict(reason="scored_waypoint",action=self.actions[0],remaining_actions=list(self.actions[1:]),
                    scored=True,candidates=self.case["candidates"],family="pure_turn",goal_map=[0.,0.,math.radians(120)],
                    deadline=self.start+22)


def fixture(obs,mirror,start):
    agent=object.__new__(resume_agent.AlignedRevisitAgent)
    agent._live_key=(obs.episode_id,1)
    agent._live_generation=1
    agent._live_epoch=0
    agent._live_issued_step=None
    agent._live_anchored=True
    agent._init_resume()
    agent._live_log=HERE/"private_control.jsonl"
    agent._last_motion_failed=False
    agent._adjust_pitch_steps=0
    agent._instance_distance_m=lambda unused:None
    agent._live_channel=LoggedCommit(start,mirror.selected[start])
    agent.client=SimpleNamespace(get_state=lambda:{"num_loop_closures":0})
    events=[]
    agent._note_live=lambda obs,stage,**v:events.append(dict(step=obs.step_count,stage=stage,**v))
    return agent,SimpleNamespace(iid=1,reported=False),events


def run_one(mirror,start):
    obs=mirror.start(start)
    heading=obs.compass
    position=np.asarray(obs.gps)
    agent,node,events=fixture(obs,mirror,start)
    counts={"map_checks":0,"capture_checks":0,"returned_poses_after_selection":0}

    def initial_packet(agent,obs,node):
        counts["map_checks"]+=1
        if obs.step_count==start:
            return dict(map_pose=[0.,0.,0.],box=[0,0,1,1],scale=1.,map_revision={"num_loop_closures":0}),"seed"
        return None,"current_frame_not_mapped_or_localized"
    def unavailable(*args):
        counts["capture_checks"]+=1
        return None,"current_frame_not_mapped_or_localized"

    moves=[]
    max_displacement=0.
    snapshot=None
    with patch.object(resume_agent.sensor_bridge,"project_native",side_effect=initial_packet),patch.object(
         resume_agent.sensor_bridge,"project_current_after_capture",side_effect=unavailable),patch.object(
         resume_agent,"camera_patch",return_value=np.ones((1,1),np.uint8)):
        for offset in range(6):
            # Clear simulator-only origin/heading and depth from the policy-facing object;
            # retain RGB, actual previous action and step. These withheld channels are scored separately.
            policy_obs=SimpleNamespace(episode_id=obs.episode_id,step_count=obs.step_count,
                                       previous_action=obs.previous_action,rgb=obs.rgb)
            native=1 if offset==0 else 3
            result=agent._local_choice(policy_obs,node,(native,False,False))
            if offset>0 and agent._lease is None:break
            chosen=int(result[0])
            assert chosen in (1,2,3)
            moves.append(chosen)
            obs=mirror.move(chosen,start+len(moves))
            max_displacement=max(max_displacement,float(np.linalg.norm(np.asarray(obs.gps)-position)))
            if len(moves)==4:
                # Read the offline scoring stream only after the four controls have executed.
                mask=np.asarray(mirror.images["semantic"]).squeeze()
                assert mask.shape==(320,320)
                targets=set(map(int,mirror.item.target_object_ids))
                snapshot=dict(credited_pixels=sorted((int(np.sum(mask==o)) for o in mirror.credited),reverse=True),
                              missed_pixels=sorted((int(np.sum(mask==o)) for o in targets-mirror.credited),reverse=True),
                              turn_deg=round(math.degrees(delta_yaw(obs.compass,heading)),3))
    assert moves==[2]*4 and snapshot is not None
    assert abs(snapshot["turn_deg"]-120)<.001 and max_displacement<.001
    assert snapshot["credited_pixels"][0]==939 and not any(snapshot["missed_pixels"])
    assert agent._live_channel.calls==1 and agent._lease is None
    return dict(start=start,actions=moves,max_displacement_m=max_displacement,final=snapshot,
                callback_counts=counts,events=events,
                any_report_action=any(a==6 for a in moves),any_translation=any(a==1 for a in moves))


def main():
    os.umask(0o077)
    mirror=Mirror(score_view=True)
    try:rows=[run_one(mirror,s) for s in sorted(mirror.selected)]
    finally:mirror.env.close()
    out=dict(original_result_sha256=mirror.result_hash,original_max_prefix_error_m=mirror.max_error,
             starts=len(rows),independent_camera_poses=len({r["rgb_sha256"] for r in mirror.starts.values()}),
             host_sha256=digest(Path(resume_agent.__file__)),
             rows=rows)
    (HERE/"mirror_rgb.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(rows[0],flush=True)


if __name__=="__main__":main()
