"""Privileged geometry-only branch. Ground truth supplies a destination, never an online candidate."""
import math
import numpy as np
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
from habitat_sim.utils.common import quat_from_angle_axis
from evaluation.main.evaluator import _env_action
from geometry import HERE, ROOT, load, read, save


def ground_region(sim, regions):
    agent=sim.get_agent(0)
    original=agent.get_state()
    state=agent.get_state()
    sensor=state.sensor_states["semantic"]
    sensor.position=state.position+np.array([0.,.5,0.])
    sensor.rotation=quat_from_angle_axis(-math.pi/2,np.array([1.,0.,0.]))
    state.sensor_states["semantic"]=sensor
    try:
        agent.set_state(state,reset_sensors=False,infer_sensor_states=False)
        window=sim.get_sensor_observations()["semantic"].squeeze()[150:170,150:170]
        ids,counts=np.unique(window,return_counts=True)
        i=np.argmax(counts)
        label,region=regions.get(int(ids[i]),("?",None))
        return region if counts[i]>=.85*window.size and label in ("floor","carpet","rug") else None
    finally:
        agent.set_state(original,reset_sensors=False,infer_sensor_states=False)


def run():
    env,item,ep,meta,regions,_=load()
    try:
        sim=env.sim
        log=read(ROOT/"most_remaining_20261130/private/21/details.json")["frames"]
        obs=sim.get_sensor_observations()
        for frame in log[:148]:
            if 1<=frame["a"]<=5:
                obs=env.step(_env_action(frame["a"]))
        start=sim.get_agent_state().position.copy()
        assert np.linalg.norm(start-log[148]["p"])<.002
        missing=sorted(set(item.target_object_ids)-set(ep["reached_targets"]))
        region=regions[missing[0]][1]
        assert len({regions[i][1] for i in missing})==1
        views=[np.asarray(v,dtype=np.float32) for i in missing for v in item.view_points[i]]
        def distance(p,q):
            return float(sim.geodesic_distance(p,q))
        goal=min(views,key=lambda v:distance(start,v))
        follower=ShortestPathFollower(sim,.18,return_one_hot=False)
        follower.stop_on_error=False
        actions=[]
        log_state=[]
        geo0=distance(start,goal)
        def measure():
            counts={i:np.count_nonzero(obs["semantic"].squeeze()==i) for i in missing}
            pos=sim.get_agent_state().position.copy()
            distances={i:min(distance(pos,v) for v in item.view_points[i]) for i in missing}
            nearest=min(distances.values())
            in_room=ground_region(sim,regions)==region
            return dict(step=len(actions),pixels=int(max(counts.values())),distance=round(nearest,3),
                        jointly=any(counts[i]>=103 and distances[i]<=.25 for i in missing),inside=bool(in_room))
        log_state.append(measure())
        while len(actions)<130:
            a=follower.get_next_action(goal)
            if a is None or int(a)==0:
                break
            actions.append(int(a))
            obs=env.step(_env_action(int(a)))
            log_state.append(measure())
        travel=len(actions)
        for _ in range(12):
            actions.append(2)
            obs=env.step(_env_action(2))
            log_state.append(measure())
        def first(condition):
            return next((r["step"] for r in log_state if condition(r)),None)
        out=dict(start=148,source="official missed-target viewpoints; offline geometry diagnostic",
                 remaining_actions_at_start=152,starting_geodesic=round(geo0,3),
                 follower_actions=travel,panorama_check_extra_turns=12,
                 first_inside_target_room=first(lambda r:r["inside"]),
                 first_visible=first(lambda r:r["pixels"]>0),
                 first_103px=first(lambda r:r["pixels"]>=103),
                 first_at_official_viewpoint_tolerance=first(lambda r:r["distance"]<=.25),
                 first_103px_and_within_same_instance_tolerance=first(lambda r:r["jointly"]),
                 nearest_distance=min(r["distance"] for r in log_state),peak_unreported_mirror_pixels=max(r["pixels"] for r in log_state),
                 fwd=actions[:travel].count(1),left=actions[:travel].count(2),right=actions[:travel].count(3),
                 report_sent=False)
        out["matched_elapsed_actions"]=[
            dict(elapsed=t, reference_distance=log_state[t]["distance"],
                 historical_distance=round(min(distance(log[148+t]["p"],v) for v in views),3))
            for t in (0,8,16,24) if t<=travel]
        save(HERE/"physical_reference.json",out)
        print(out)
    finally:
        env.close()


if __name__=="__main__":
    run()
