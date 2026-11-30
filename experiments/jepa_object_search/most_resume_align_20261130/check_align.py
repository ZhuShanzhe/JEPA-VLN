"""No API or simulator labels. Exercise the production nav entry with measured fixtures."""
from contextlib import contextmanager,ExitStack
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest.mock import patch

import numpy as np

import align_agent as bridge
from agents.nav_agent import NavAgent
from align_agent import AlignedRevisitAgent as ResumeRevisitAgent, ResumeChannel, HERE
from resume_plan import TURN


class ScriptedWorker:
    def __init__(self,plan=(2,2,2,2)):
        self.plan=list(plan)
        self.calls=[]
    def infer(self,p,meta):
        self.calls.append(dict(meta))
        fresh=meta["resume_actions"] is None
        actions=self.plan if fresh else meta["resume_actions"]
        if not actions:return {"reason":"completed_waypoint_return_native"}
        return dict(reason="scored_waypoint" if fresh else "continuing_waypoint",
                    action=actions[0],remaining_actions=actions[1:],family="pure_turn",
                    goal_map=[0,0,4*TURN],deadline=22)


class Fixture:
    def __init__(self,worker):
        self.obs=SimpleNamespace(step_count=0,episode_id="offline",previous_action=1)
        self.node=SimpleNamespace(iid=1,reported=False)
        self.agent=object.__new__(ResumeRevisitAgent)
        a=self.agent
        a._init_resume()
        a._live_channel=worker
        a._live_generation=0
        a._live_key=None
        a._live_epoch=None
        a._live_anchored=False
        a._live_issued_step=None
        a._last_motion_failed=False
        a._instance_distance_m=lambda n:1.
        a.report_near_dist_m=.5
        self.events=[]
        a._note_live=lambda o,stage,**s:self.events.append(dict(step=o.step_count,stage=stage,**s))
        self.pose=(0.,0.,0.)
        self.epoch=1
        self.reg=True
        self.captured=False
        self.capture_calls=0
        self.cells=np.ones((65,65),np.uint8)
    def packet(self):
        rgb=np.zeros((192,192,3),np.uint8)
        rgb[75:110,80:115]=[85,95,225]
        return dict(rgb=rgb,depth=np.full((192,192),2.2,np.float32),scale=1.,box=[80,75,115,110],
                    map_pose=self.pose,map_revision={"num_loop_closures":self.epoch},frame_id=self.obs.step_count)
    def capture(self,*args):
        self.capture_calls+=1
        return (self.packet(),"ok") if self.captured else (None,"captured_current_frame_not_mapped")
    def run(self,n,previous,native=3):
        self.obs.step_count=n
        self.obs.previous_action=previous
        return self.agent._local_choice(self.obs,self.node,(native,False,False))[0]


@contextmanager
def fixture(worker):
    f=Fixture(worker)
    with ExitStack() as stack:
        stack.enter_context(patch.object(bridge.sensor_bridge,"project_native",side_effect=lambda *args:
                            (f.packet(),"ok") if f.reg else (None,"current_frame_not_mapped_or_localized")))
        stack.enter_context(patch.object(bridge.sensor_bridge,"project_current_after_capture",side_effect=f.capture))
        stack.enter_context(patch.object(bridge,"camera_patch",side_effect=lambda *args:f.cells))
        yield f


def main():
    results={}
    with fixture(ScriptedWorker()) as f:
        assert f.run(0,1)==2
        f.reg=False
        assert f.run(1,2)==2 and f.agent._lease.index==0
        assert f.run(1,2)==2 and f.capture_calls==1
        f.reg=True
        f.pose=(0,0,2*TURN)
        assert f.run(2,2)==2 and f.agent._lease.index==2
        f.pose=(0,0,3*TURN)
        assert f.run(3,2)==2
        f.pose=(0,0,4*TURN)
        assert f.run(4,2)==3 and f.agent._lease is None
        results["miss_then_return"]=dict(actions=[2]*4,rank_calls=sum(m["resume_actions"] is None for m in
                                        f.agent._live_channel.calls),capture_attempts=f.capture_calls,
                                        verified_prefixes=[v["confirmed"] for v in f.events if v["stage"]=="waypoint_verified"])
    with fixture(ScriptedWorker()) as f:
        assert f.run(0,1)==2
        f.reg=False
        f.captured=True
        f.pose=(0,0,TURN)
        assert f.run(1,2)==2 and f.agent._lease.index==1 and f.capture_calls==1
        assert not any(v["stage"]=="recovery_scan" for v in f.events)
        results["same_step_capture_resumes"]=True
    with fixture(ScriptedWorker()) as f:
        assert f.run(0,1)==2
        f.reg=False
        assert f.run(1,2)==2 and f.run(2,2)==2
        f.run(3,2)
        assert f.agent._lease is None and any(v.get("reason")=="recovery_limit" for v in f.events)
        results["bounded_reacquisition_releases"]=True
    with fixture(ScriptedWorker((2,1,1))) as f:
        assert f.run(0,1)==2
        f.reg=False
        assert f.run(1,2)==2 and f.agent._lease.index==0
        f.reg=True
        f.pose=(0,0,2*TURN)
        assert f.run(2,2)==3 and f.agent._lease.index==1
        f.pose=(0,0,TURN)
        assert f.run(3,3)==1 and f.agent._lease.index==1
        assert f.agent._live_channel.calls[-1]["resume_actions"]==[1,1]
        assert not any(v["stage"]=="discard_waypoint" for v in f.events)
        results["unlocalized_scan_realign_keeps_forward"]=True
    for name,observed,pose in (("wrong_actual",3,(0,0,-TURN)),("pose_disagrees",2,(.32,0,TURN)),
                               ("yaw_disagrees",2,(0,0,0))):
        with fixture(ScriptedWorker()) as f:
            f.run(0,1)
            f.pose=pose
            f.run(1,observed)
            assert f.agent._live_channel.calls[-1]["discard_waypoint"]
            assert any(v["stage"]=="discard_waypoint" for v in f.events)
            results[name]=next(v["reason"] for v in f.events if v["stage"]=="discard_waypoint")
    with fixture(ScriptedWorker((1,1))) as f:
        assert f.run(0,1)==1
        f.agent._last_motion_failed=True
        f.run(1,1)
        assert f.agent._live_channel.calls[-1]["discard_waypoint"]
        results["physical_collision_discards"]=True
    with fixture(ScriptedWorker()) as f:
        f.run(0,1)
        f.epoch+=1
        assert f.run(1,2)==3 and f.agent._lease is None
        results["loop_closure_releases"]=True
    with fixture(ScriptedWorker()) as f:
        f.node.point=[0.,0.,1.]
        f.run(0,1)
        f.node.point=[0.,0.,1.5]
        assert f.run(1,2)==3 and f.agent._lease is None
        results["relocated_instance_releases"]=True
    with tempfile.TemporaryDirectory() as tmp,fixture(ScriptedWorker()) as f:
        f.node.point=[0.,0.,1.]
        f.agent._adjust_pitch_steps=0
        f.agent.client=SimpleNamespace(get_state=lambda:{"num_loop_closures":f.epoch})
        f.agent._live_log=Path(tmp)/"trace.jsonl"
        f.obs.rgb=np.zeros((1280,1280,3),np.uint8)
        f.run(0,1)
        assert f.agent._prior_turn_view is not None
        f.node.point=[0.,0.,1.4]
        f.reg=False
        assert f.run(1,2)==3 and f.agent._lease is None and f.capture_calls==0
        assert not any(v["stage"]=="visual_yaw" for v in f.events)
        results["relocation_checked_before_rgb_fast_path"]=True
    with fixture(ScriptedWorker()) as f:
        f.run(0,1)
        assert f.run(3,2)==3 and f.agent._lease is None
        assert len(f.agent._live_channel.calls)==1
        results["unobserved_actions_not_fabricated"]=True
    with fixture(ScriptedWorker()) as f:
        f.run(0,1)
        f.agent._lease.deadline=1
        assert f.run(1,2)==3 and f.agent._lease is None
        results["deadline_releases"]=True
    with fixture(ScriptedWorker()) as f:
        f.run(0,1)
        for args in ((None,True,False),(6,False,False)):
            assert f.agent._local_choice(f.obs,f.node,args)==args and f.agent._lease is None
        results["native_arrival_and_report_priority"]=True
    assert ResumeRevisitAgent._report_found is NavAgent._report_found
    assert ResumeRevisitAgent.act is NavAgent.act
    assert ResumeRevisitAgent._handle_arrival_transition is NavAgent._handle_arrival_transition
    results["native_task_agent_unchanged"]=True
    channel=ResumeChannel()
    try:
        with fixture(channel) as f:
            from layout_memory import DX
            f.cells=np.ones(DX.shape,np.uint8)
            f.agent._last_motion_failed=True
            act=f.run(0,1)
            assert act in (1,2,3) and f.agent._lease is not None
            f.agent._last_motion_failed=False
            f.reg=False
            f.captured=True
            f.pose=f.agent._lease.poses[1]
            f.run(1,act)
            ranked=[r for r in f.events if r["stage"]=="worker"]
            assert ranked[0]["reason"]=="scored_waypoint" and f.capture_calls==1
            assert ranked[-1]["reason"] in ("continuing_waypoint","completed_waypoint_return_native")
            results["actual_frozen_weights"]=dict(first_action=act,initial_candidates=ranked[0]["candidates"],
                second=ranked[-1]["reason"],source="deterministic_observation_fixture",confirmed=1)
        for blocked in (False,True):
            with fixture(channel) as f:
                from layout_memory import DX
                f.cells=np.ones(DX.shape,np.uint8)
                f.obs.episode_id="blocked" if blocked else "clear"
                f.agent._last_motion_failed=True
                assert f.run(0,1)==1
                original=f.agent._lease
                assert original.actions[:2]==(1,1)
                f.agent._last_motion_failed=False
                f.reg=False
                scan=f.run(1,1)
                assert scan in (2,3) and original.index==0
                f.reg=True
                x,y,h=original.poses[1]
                f.pose=(x,y,h+(TURN if scan==2 else -TURN))
                align=f.run(2,scan)
                assert (scan,align) in ((2,3),(3,2)) and original.index==1
                f.pose=(x,y,h)
                if blocked:f.cells[:]=2
                issued=f.run(3,align,native=1)
                assert original.index==1
                if blocked:
                    assert issued!=1 and f.agent._lease is not original
                else:assert issued==1 and f.agent._lease is original
                results["worker_blocks_after_alignment" if blocked else "worker_continues_after_alignment"]=dict(
                    issued_actions=[1,scan,align,issued],confirmed_original_primitives=original.index,
                    handover=f.events[-1]["reason"])
    finally:channel.close()
    (HERE/"offline_contract.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results))


if __name__=="__main__":
    main()
