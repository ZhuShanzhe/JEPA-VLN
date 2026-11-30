"""Execute the extension from three actual Habitat states; no policy or semantic API calls."""
import json,os,sys,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/"private_sources/MOST-Nav"),str(ROOT/"private_sources/MOST-Nav/agents"),str(ROOT/"most_live_behavior")]
from agents.nav_agent import NavAgent
from agents import skeleton as skel
from navigator import OccupancyGrid
from continue_agent import ContinueSearchMixin
from audit import PANEL,CAMPAIGN,read,lines
from evaluation.main import run_eval
from evaluation.main.evaluator import _reset_environment,_env_action
from habitat.config import read_write
from habitat.config.default_structured_configs import HabitatSimSemanticSensorConfig
from omegaconf import OmegaConf


class CheckAgent(ContinueSearchMixin,NavAgent):
    def continuation_quota(self,obs):return self.injected_ledger


def host(t,snapshot,record,restrict):
    data=np.load(snapshot)
    scale=float(data["scale"])
    g=OccupancyGrid(float(data["res"]),data["origin"],data["free"],data["obstacle"],observed=data["geometry"],
                    traversed=data["traversed"],raw_obstacle=data["raw_obstacle"],
                    semantic_inspected=data["inspected"],semantic_coverage_enabled=True)
    g.floor_z=float(data["floor"]);g.unit_per_m=1/scale
    p=data["pose"]
    a=object.__new__(CheckAgent)
    a._target_mode="many";a._target_count=3;a._reported_count=3
    a.mode="reported";a._finish_check_action=None;a._frontier_grid=g
    a._frontier_server_revision={"num_loop_closures":0}
    a._last_frontier_step=t;a._last_frontier_clusters=[];a._frontier_pose=p
    # Fresh, real pose is captured above in the reconstructed map. No true simulator pose sent to policy.
    a._estimated_current_pose=lambda:p;a._metric_scale_value=lambda:scale
    a.client=SimpleNamespace(get_state=lambda:{"num_loop_closures":0},get_all_poses=lambda:(None,None))
    a.output_dir=str(HERE/"private")
    a._recent_frontiers=[];a._frontier_failures={};a._branch_outcomes={};a._explore_follower=None
    a.frontier_cooldown_steps=100;a.frontier_cooldown_m=1.0;a.reach_m=.8;a._last_motion_failed=False
    a._log_event=lambda s:None;a.decision_loop=None
    a._scanning=a._adjusting=False;a._explore_recovery_queue=[];a._explore_recovery_stage=0
    raw,layer=skel.frontier_clusters(g,min_size=5,return_layers=True)
    merged=skel.merge_same_spot(raw,scale,radius_m=1.5)
    for c in merged:
        goal=np.asarray(c["world"][:2])
        path=g.astar(p[:2],goal)
        if np.linalg.norm(goal-p[:2])*scale<1 or not path or len(path)<2:continue
        cost=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()*scale)
        a._last_frontier_clusters.append(dict(c,path_cost_m=cost,scale=scale,path=g.shortcut(path),
                                              utility=(float(c.get("geometry_gain",0))+float(c.get("semantic_gain",0)))/(1+cost)))
    a._last_frontier_clusters.sort(key=lambda c:-c["utility"])
    count=len(a._last_frontier_clusters)
    if restrict:
        # Replay the constrained-supply fallback without claiming to recover the discarded real map's XY.
        # Ban every eligible reconstructed frontier's destination, not only the unknown original cooled set.
        a._recent_frontiers.extend((np.asarray(c["world"][:2]),t) for c in a._last_frontier_clusters)
        a._last_frontier_clusters=[dict(a._last_frontier_clusters[0],recently_attempted=True,novelty="revisited")] if t==150 and a._last_frontier_clusters else []
    return a,count,scale


def main():
    row=next(r for r in read(PANEL)["rows"] if r["ordinal"]==21)
    result=Path(read(CAMPAIGN/"accepted/second"/(row["episode_id"]+".json"))["result"])
    doc=read(result); ep=doc["episodes"][0];args=doc["manifest"]["arguments"]
    dsets=Path(args["dataset_dir"])/row["scene"]
    data=run_eval.load_custom_dataset(*(str(dsets/(s+".json")) for s in ("episodes","queries","goals")),goal_type=args["goal_type"])
    item,=[i for i in data if i.episode_id==row["episode_id"]];data.episodes=[item]
    cfg=run_eval.load_habitat_config(args["config"]);sr=Path(args["scene_root"])
    run_eval.configure_hm3d_scene_root(cfg,sr);run_eval.attach_resolved_scene_paths(data,sr)
    sim=cfg.habitat.simulator;rgb=sim.agents.main_agent.sim_sensors.rgb
    sm=OmegaConf.structured(HabitatSimSemanticSensorConfig)
    for f in ("hfov","position","orientation"):sm[f]=rgb[f]
    sm.height=sm.width=320
    with read_write(sim):
        sim.agents.main_agent.sim_sensors["semantic"]=sm;sim.scene=item.scene_id;sim.habitat_sim_v0.gpu_device_id=-1
    env=run_eval.Env(cfg);steps=ep["paper"]["steps"]
    dec=lines(result.parent/"agent/decision_trace.jsonl")
    missing=set(item.target_object_ids)-set(ep["reached_targets"])
    output={}; private={}
    try:
        for t in (125,150,262):
            st=min(t,261);r=next(x for x in dec if x["step"]==st)
            obs=_reset_environment(env,item,data)
            for s in steps[:t]:
                assert np.linalg.norm(env.sim.get_agent_state().position-s["position_before"])<.002
                if 1<=s["action"]<=5:obs=env.step(_env_action(s["action"]))
            start=env.sim.get_agent_state().position.copy()
            assert np.linalg.norm(start-steps[t]["position_before"])<.002
            inp=SimpleNamespace(episode_id="mirror_offline",step_count=t,max_steps=300)
            a,num,scale=host(t,HERE/"private"/f"snapshot_{st}.npz",r,t!=262)
            a.injected_ledger={"confirmed":3,"pending":0}
            assert a._should_finish(inp) and a._explore_follower is None
            a.injected_ledger={"confirmed":2,"pending":1}
            if t==262:
                assert not a._should_finish(inp) or a._finish_check_action is None
                act=a._finish_check_action
            else:
                a._reported_count=1;a.mode="explore";a.injected_ledger={"confirmed":1,"pending":0}
                if t==125:act=a._explore_action(inp)
                else:act=a._execute_decider_result(inp,SimpleNamespace(action="GOTO_FRONTIER",target_id="f0"),"world_state_updated")
            pose0=a._frontier_pose
            rows=[]; cells0={tuple(np.floor(np.array(s["position_before"])[[0,2]]/.5).astype(int)) for s in steps[:t+1]}
            cells=set();length=0.;reason="no_admissible_route";pix=0
            while act is not None and len(rows)<min(48,299-t):
                assert act in (1,2,3)
                before=env.sim.get_agent_state().position.copy()
                obs=env.step(_env_action(act))
                after=env.sim.get_agent_state().position.copy()
                dist=float(np.linalg.norm(after-before));length+=dist
                cells.add(tuple(np.floor(after[[0,2]]/.5).astype(int)))
                pix=max(pix,max(int(np.count_nonzero(obs["semantic"]==o)) for o in missing))
                rows.append(dict(act=int(act),p=after.tolist(),motion_m=dist))
                # Evaluation watchdog stops the rollout at contact. No simulator truth or future
                # goal is used for a subsequent action. This is a fixed-map local motion test.
                if act==1 and dist<.10:
                    reason="physical_motion_stalled";break
                inp.step_count+=1
                act=a._explore_follow(inp)
                reason="follower_finished" if act is None else "local_window"
            origin=np.asarray([s["position_before"] for s in steps[:t+1]])
            p_end=env.sim.get_agent_state().position
            output[t]=dict(archived_selectable=len(r["world_state"]["frontiers"]),rebuilt_reachable_frontiers=num,
                all_rebuilt_frontier_endpoints_on_cooldown=t!=262,definite_suspect_ledger_injected=t==262,
                true_quota_control_finishes=True,actual_actions=len(rows),forward=sum(z["act"]==1 for z in rows),
                path_length_m=round(length,3),displacement_m=round(float(np.linalg.norm(p_end-start)),3),
                new_half_metre_base_cells=len(cells-cells0),max_distance_to_previous_track_m=round(max((float(np.min(np.linalg.norm(origin-np.array(z["p"]),axis=1))) for z in rows),default=0),3),
                max_missed_target_pixels=pix,stop=reason)
            private[t]=rows
            print(t,output[t],flush=True)
        (HERE/"private/physical_rows.json").write_text(json.dumps(private))
        (HERE/"physical_contract.json").write_text(json.dumps(output,indent=2)+"\n")
    finally:env.close()
if __name__=="__main__":main()
