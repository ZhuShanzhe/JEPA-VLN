"""Two real, reachable HM3D edges with a controlled registration outage before forward motion."""
import json
import math
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from mirror_rgb import fixture,resume_agent as aligned
from replay_physics import HERE,Mirror,SuffixServer,delta_yaw,resume_agent as original
from layout_memory import DX,DZ


class SavedPlan:
    """The candidate is fixed before the trial. Stop evaluating it if the planner discards it."""
    def __init__(self,turn,goal,worker):
        self.turn=turn
        self.goal=goal
        self.worker=worker

    def infer(self,packet,meta):
        if meta["discard_waypoint"]:
            return dict(reason="trial_ends_after_discard")
        if meta["resume_actions"] is None:
            return dict(reason="scored_waypoint",scored=True,action=self.turn,remaining_actions=[1],
                        goal_map=self.goal,family="lateral",deadline=meta["step"]+22)
        return self.worker.infer(packet,meta)


def run_case(mirror,worker,start,version):
    bridge=aligned if version=="v2" else original
    cls=aligned.AlignedRevisitAgent if version=="v2" else original.ResumeRevisitAgent
    obs=mirror.start(start)
    home=np.asarray(obs.gps)
    yaw=obs.compass
    left=np.array([-math.cos(yaw),0.,math.sin(yaw)])
    forward=np.array([-math.sin(yaw),0.,-math.cos(yaw)])
    turn=mirror.steps[start]["action"]
    dh=math.radians(30 if turn==2 else -30)
    goal=[.25*math.cos(dh),.25*math.sin(dh),dh]
    expected=np.asarray(mirror.steps[start+2]["position_before"])
    agent=object.__new__(cls)
    agent._live_key=(obs.episode_id,1)
    agent._live_generation=1
    agent._live_epoch=0
    agent._live_issued_step=None
    agent._live_anchored=True
    agent._init_resume()
    agent._instance_distance_m=lambda unused:None
    agent._last_motion_failed=False
    agent._adjust_pitch_steps=0
    worker.start=start
    worker.pool=1
    worker.actions=[turn,1]
    worker.goal=goal
    worker.family="lateral"
    worker.calls=0
    agent._live_channel=SavedPlan(turn,goal,worker)
    node=SimpleNamespace(iid=1,reported=False,point=None)
    logs=[]
    agent._note_live=lambda obs,stage,**kw:logs.append(dict(stage=stage,**kw))
    movements=[]
    def project(_,current,node):
        if current.step_count==start+1:return None,"current_frame_not_mapped_or_localized"
        delta=np.asarray(current.gps)-home
        rgb=np.asarray(Image.fromarray(current.rgb[...,:3]).resize((192,192)))
        return dict(map_pose=[float(delta@forward),float(delta@left),delta_yaw(current.compass,yaw)],scale=1.,
                    map_revision={"num_loop_closures":0},rgb=rgb,depth=np.zeros((192,192),np.float32),box=None),"metric_pose_control"
    # Future movement has a known, narrow corridor (oriented in the current body frame).
    # Only the straight footprint (+ margins for grid quantization) receives free evidence.
    cells=((np.abs(DX)<=.30)&(DZ>=-.20)&(DZ<=.55)).astype(np.uint8)
    try:
        with patch.object(bridge.sensor_bridge,"project_native",side_effect=project),patch.object(
             bridge.sensor_bridge,"project_current_after_capture",side_effect=project),patch.object(
             bridge,"camera_patch",return_value=cells):
            for i in range(6):
                out=agent._local_choice(obs,node,(turn,False,False))
                if i and agent._lease is None:break
                a=int(out[0]); movements.append(a)
                obs=mirror.move(a,start+len(movements))
    finally:
        if agent._live_channel is not None:agent._live_channel=None
    disp=float(np.linalg.norm(np.asarray(obs.gps)-home))
    error=float(np.linalg.norm(np.asarray(obs.gps)-expected))
    if version=="v1":
        assert any(l.get("reason")=="scan_left_planned_prefix" for l in logs)
        assert error>.23 and not movements.count(1)
    else:
        assert movements==[turn,turn,5-turn,1] and error<.002
        assert any(l["stage"]=="align_after_scan" for l in logs)
        assert any(l["stage"]=="waypoint_verified" and l["confirmed"]==2 for l in logs)
    return dict(actions=movements,goal_position_error_m=round(error,6),actual_translation_m=round(disp,6),
                real_worker_suffix_calls=worker.calls,discarded=any(l["stage"]=="discard_waypoint" for l in logs),
                alignment_turns=sum(l["stage"]=="align_after_scan" for l in logs))


def main():
    os.umask(0o077)
    mirror=Mirror();worker=SuffixServer()
    def earliest(turn):
        return next(i for i,s in enumerate(mirror.steps[:-2]) if s["action"]==turn and
                    mirror.steps[i+1]["action"]==1 and
                    math.dist(mirror.steps[i+1]["position_before"],mirror.steps[i+2]["position_before"])>.23)
    starts=[earliest(3),earliest(2)]
    assert starts==[14,18]
    try:
        out=[dict(step=s,v1=run_case(mirror,worker,s,"v1"),v2=run_case(mirror,worker,s,"v2")) for s in starts]
    finally:
        worker.close();mirror.env.close()
    (HERE/"translation.json").write_text(json.dumps(dict(rows=out,scope="Two historical native turns and physically passable forward edges used as post-selection control candidates. The gap, recovered metric pose, and footprint evidence are controlled."),indent=2)+"\n")
    print(out,flush=True)


if __name__=="__main__":main()
