"""Independently verify white-door framing, retreat distance, and report credit."""
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/d) for d in ("door_second_view_20261202","door_positive_report_20261202","door_jepa_closed_loop_20261202")]
from replay_positive import replay, case, evidence, environment, _env_action, _reset_environment
from replay_second_view import review_visibility
from audit_score_pairs import audit
from summary_closed import run_data


def score(arm):
    trial=HERE/"trials"/arm
    data,logs=run_data(trial)
    result=replay(data,verify_scoring=True)
    views=review_visibility(data,logs)
    result["after_seed_frames_with_target"]=sum(r["target_screen_fraction"]>0 for r in views[1:])
    result["after_seed_frames_with_target_in_candidate"]=sum(max(r["candidate_target_fractions"],default=0.)>.5 for r in views[1:])
    result["identity_audit"]=audit(trial,include_credit_history=True)["pairs"]
    seed=next((r for r in logs if r["event"]=="door_second_view_seed"),None)
    end=next((r for r in logs if r["event"]=="door_retreat_arrived"),None)
    if seed:
        boxes=next(r["regions"] for r in logs if r["event"]=="door_mask_depth"
                   and r["source_step"]==seed["source_action"]-1)
        largest=max(boxes,key=lambda b:(b[2]-b[0])*(b[3]-b[1]))
        result["retreat_motion"]=measure_motion(data,seed,end,largest)
        if views:
            keep={views[0]["action_number"]}
            if end:
                keep.add(end["step"]+1)
            keep.update(r["step"]+1 for r in logs if r["event"]=="door_full_outline_gate" and r["admitted"])
            keep.update(r["step"]+1 for r in logs if r["event"]=="door_positive_report_emitted")
            result["view_milestones"]=[r for r in views if r["action_number"] in keep]
    return result


def measure_motion(data,seed,end,seed_box):
    from habitat.sims.habitat_simulator.actions import HabitatSimActions
    from habitat_sim.utils.common import quat_rotate_vector
    _, path, episode=evidence("fixed_jepa",case(32))
    env,ds,item=environment(path,episode)
    left=seed["step"]
    right=end["step"] if end else data["cut"]+len(data["events"])-1
    try:
        _reset_environment(env,item,ds)
        agent=env.sim.get_agent(0)
        start=forward=target=None
        peak=0.
        for step,row in enumerate((episode["paper"]["steps"][:data["cut"]]+data["events"])[:right+1]):
            p=agent.get_state()
            if step==left:
                start=np.asarray(p.position).copy()
                forward=quat_rotate_vector(p.rotation,np.array([0.,0.,-1.]))
                sem=np.squeeze(env.sim.get_sensor_observations()["semantic"])
                h,w=sem.shape
                l,t,r,b=seed_box
                mask=sem[round(t*h/518):round(b*h/518),round(l*w/518):round(r*w/518)]
                target=max(item.target_object_ids,key=lambda oid:np.count_nonzero(mask==oid))
            if start is not None:
                backward=float(-(np.asarray(p.position)-start)@forward)
                peak=max(peak,backward)
            if step==right:
                out=dict(peak_backward_m=round(peak,3),last_backward_m=round(backward,3),
                         reached_planned_observation=bool(end))
                if end:
                    sem=np.squeeze(env.sim.get_sensor_observations()["semantic"])
                    y,x=np.nonzero(sem==target)
                    margin=min(x.min(),y.min(),sem.shape[1]-1-x.max(),sem.shape[0]-1-y.max()) if len(x) else 0
                    out["arrival_target_fraction"]=round(len(x)/sem.size,4)
                    out["arrival_door_clear_of_image_edges"]=bool(len(x) and margin>=4)
                return out
            action=row["action"]
            if action in (1,2,3):
                agent.act(getattr(HabitatSimActions,_env_action(action)))
            elif action in (4,5):
                env.task.actions[_env_action(action)].step(task=env.task)
    finally:
        env.close()


if __name__=="__main__":
    print(json.dumps({arm:score(arm) for arm in sys.argv[1:]},indent=2))
