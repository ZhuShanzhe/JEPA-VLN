"""Check action contracts through the original path follower and native high-level dispatch."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from camera_coverage import CoverageMemory,TURN,bin_id
from explore_camera_agent import CameraCoverageAgent,AlignedRevisitAgent
from agents.navigator import PathFollower

HERE=Path(__file__).resolve().parent


class Grid:
    def __init__(self,one_sided):
        self.res=.10
        self.origin=np.array([-12.,-12.])
        self.unit_per_m=1.
        self.floor_z=0.
        self.geometry_observed=np.ones((250,250),bool)
        self.obstacle=np.zeros_like(self.geometry_observed)
        self.semantic_coverage_enabled=False
        if one_sided:self.obstacle[:118,:]=True
    def world_to_cell(self,p):
        return tuple(np.floor((np.asarray(p)-self.origin)/self.res).astype(int))


def image():
    return np.random.default_rng(321).integers(15,240,(320,320,3),np.uint8)


class Mapper:
    def __init__(self):
        self.epoch=0
    def get_state(self):return dict(num_loop_closures=self.epoch)
    def get_all_poses(self):return None,None


def host(directory,grid=None,target=(4.,0.)):
    agent=object.__new__(CameraCoverageAgent)
    agent._init_camera()
    agent.mode="explore";agent.target_instance_id=None;agent.target_candidate_id=None;agent._lease=None
    agent._scanning=False;agent._adjusting=False;agent._last_motion_failed=False
    agent._adjust_pitch_steps=0;agent._explore_recovery_queue=[];agent._explore_recovery_stage=0
    agent._frontier_grid=grid or Grid(True);agent._frontier_server_revision={"num_loop_closures":0}
    agent.client=Mapper();agent.output_dir=directory;agent._last_feed_info={"frame_id":42}
    agent._metric_snapshot={"scale":1.};agent.decision_loop=None
    fl=PathFollower(1.)
    fl.anchor_frame=42
    fl.set_path([target]);agent._explore_follower=fl
    return agent,fl


def observation(step=40,remaining=160):
    return SimpleNamespace(episode_id="record",step_count=step,max_steps=step+remaining,rgb=image())


def run():
    result={}
    with TemporaryDirectory() as folder:
        agent,fl=host(folder);obs=observation()
        action=agent._explore_follow(obs)
        assert action==2 and np.allclose([fl.x,fl.y,fl.yaw],[0,0,TURN])
        assert agent._explore_follow(obs)==2 and fl.yaw==TURN
        obs.step_count+=1
        assert agent._explore_follow(obs)==3 and np.allclose([fl.x,fl.y,fl.yaw],[0,0,0])
        obs.step_count+=1
        assert agent._explore_follow(obs)==1 and np.allclose([fl.x,fl.y,fl.yaw],[.25,0,0])
        result["side_capture_and_native_resume"]=[2,3,1]

        for flag,value in (("mode","nav"),("target_instance_id",1),("target_candidate_id","c3"),
                           ("_lease",object()),("_scanning",True),("_adjusting",True),
                           ("_adjust_pitch_steps",1),("_last_motion_failed",True),
                           ("_explore_recovery_queue",[2]),("_explore_recovery_stage",1)):
            agent,fl=host(folder);setattr(agent,flag,value)
            assert agent._explore_follow(observation())==1 and fl.x==.25
        result["native_owner_cases"]=10
        agent,fl=host(folder)
        assert agent._execute_decider_result(obs,SimpleNamespace(action="FINISH"),"audit")==0
        assert agent._execute_decider_result(obs,SimpleNamespace(action="SCAN"),"audit")==2 and agent._scanning
        agent._report_found=lambda iid:6
        assert agent._execute_decider_result(obs,SimpleNamespace(action="REPORT_FOUND",target_id="x"),"audit")==6
        assert CameraCoverageAgent._local_choice is AlignedRevisitAgent._local_choice
        result["native_finish_scan_report"]=[0,2,6]
        for situation in ("epoch","stale","missing_camera","no_budget","no_map","scale"):
            agent,fl=host(folder);obs=observation()
            if situation=="epoch":agent.client.epoch=1
            if situation=="stale":agent._last_feed_info["frame_id"]=53
            if situation=="missing_camera":obs.rgb=np.zeros((64,64,3),np.uint8)
            if situation=="no_budget":obs.max_steps=obs.step_count+2
            if situation=="no_map":agent._frontier_grid=None
            if situation=="scale":agent._metric_snapshot["scale"]=0.4
            assert agent._explore_follow(obs)==1
        result["input_or_budget_gates"]=6
        agent,fl=host(folder);obs=observation()
        fl.set_path([(.55,0),(.55,1.5)])
        assert agent._explore_follow(obs)==1
        assert agent._camera.counts["covered_by_upcoming_path"]==1
        result["upcoming_turn_requires_no_extra_action"]=True
        agent,fl=host(folder,target=(-4.,0.));obs=observation()
        commands=[]
        for _ in range(7):
            commands.append(agent._explore_follow(obs));obs.step_count+=1
        assert commands==[2]*6+[1] and math.isclose(fl.x,-.25)
        result["same_length_u_turn"]=commands

        agent,fl=host(folder);obs=observation()
        agent._camera.bind(obs.episode_id,0,1.,0.,39)
        agent._camera.observe(39,(.1,0.,2*TURN),obs.rgb,agent._frontier_grid,1.)
        assert agent._explore_follow(obs)==1 and agent._camera.total_peeks==0
        result["nearby_registered_view_reused"]=True
        mem=CoverageMemory();grid=Grid(True)
        for n in range(6):
            step=10+n*12;p=(n*1.65,0.,0.)
            mem.bind("budget",n,1.,0.,step)
            mem.observe(step,p,image(),grid,1.)
            a,_=mem.choose(step,p,1,250,[(p[0]+2,0)],grid,1.)
            assert a==(2 if n<4 else 1)
        assert mem.total_peeks==4
        mem.bind("next",0,1.,0.,0)
        assert mem.total_peeks==0 and not mem.samples
        result["episode_peek_cap_with_map_resets"]=4
        # An intervening wall prevents two close cells on different sides from sharing evidence.
        grid=Grid(False);mem=CoverageMemory()
        mem.bind("wall",0,1.,0.,0);mem.observe(0,(0.,0.,0.),image(),grid,1.)
        grid.obstacle[121,:]=True
        assert bin_id(0) not in mem._seen((0.,.30),grid,1.)
        result["occluding_wall_blocks_local_reuse"]=True
    return result


if __name__=="__main__":
    result=run()
    (HERE/"contract.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
