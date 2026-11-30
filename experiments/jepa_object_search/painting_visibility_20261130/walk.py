"""Privileged posthoc physical sightline witnesses; outcomes are not policy scores."""
from sweep import *
import quaternion


def run():
    mode=sys.argv[1] if len(sys.argv)>1 else "budget"
    assert mode in ("budget","early","extended")
    old=read(HERE/"private/views.json")
    case,=[c for c in read(PANEL)["rows"] if c["ordinal"]==14]
    ac=read(LIVE_ACCEPTED/(case["episode_id"]+".json"));d=read(Path(ac["result"]));opts=d["manifest"]["arguments"]
    ep,=d["episodes"];group=Path(opts["dataset_dir"])/case["scene"]
    goals=read(group/"goals.json")["goals"]
    data=run_eval.load_custom_dataset(*(str(group/(name+".json")) for name in ("episodes","queries","goals")),goal_type="description")
    item,=[r for r in data if r.episode_id==case["episode_id"]];data.episodes=[item]
    src=Path(opts["scene_root"]);cfg=run_eval.load_habitat_config(opts["config"])
    run_eval.configure_hm3d_scene_root(cfg,src);run_eval.attach_resolved_scene_paths(data,src)
    sensors=cfg.habitat.simulator.agents.main_agent.sim_sensors
    sem=OmegaConf.structured(HabitatSimSemanticSensorConfig)
    for k in ("hfov","position","orientation"):sem[k]=sensors.rgb[k]
    sem.width=sem.height=320
    with read_write(cfg.habitat.simulator):
        sensors["semantic"]=sem;cfg.habitat.simulator.scene=item.scene_id
        cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=-1
    env=run_eval.Env(cfg);sim=env.sim;pf=sim.pathfinder
    def sem_image():
        s=sim._sensors["semantic"];s.draw_observation()
        return np.asarray(s.get_observation()).squeeze()
    def geodesic(p1,p2):
        q=hs.ShortestPath();q.requested_start=pf.snap_point(np.asarray(p1,np.float32));q.requested_end=pf.snap_point(np.asarray(p2,np.float32))
        return float(q.geodesic_distance) if pf.find_path(q) else None
    def load_state(i):
        r=old["actual"][i];sim.set_agent_state(np.asarray(r["p"],np.float32),np.quaternion(*r["q"]),reset_sensors=True)
        assert np.linalg.norm(sim.get_agent_state().position-ep["paper"]["steps"][i]["position_before"])<.002
    def report_gate(oid):
        return oid in _near_target_ids(sim.get_agent_state().position,item.target_object_ids,item.target_positions,.25,pf,item.view_points)
    all_results={};private={}
    try:
        _reset_environment(env,item,data); rows=ep["paper"]["steps"]
        for oid_s,label in old["ids"].items():
            if mode!="budget" and label!="nearer":continue
            oid=int(oid_s);sel=[r for r in old["control"] if r["for"]==label]
            goal,=[g for g in goals.values() if int(g["object_id"])==oid]
            authv=item.view_points[oid]
            assert len(sel)==len(goal["view_points"])
            # Habitat may snap a raw annotation to a different floor. Measure this explicitly.
            xyz={tuple(r["p"]) for r in sel}
            full_v={tuple(map(float,p)) for p in authv}
            max_raw_offset=max(np.linalg.norm(np.asarray(p)-pf.snap_point(np.array(p,np.float32))) for p in xyz)
            raw_farthest=min(np.linalg.norm(np.array(a)-np.array(b)) for a in xyz for b in full_v)
            _,first=next((i,r) for i,r in enumerate(sel) if r["objects"][label]["px"]>0)
            snap_positive=[];snap_pos={}
            for r in sel:
                key=tuple(r["p"]);snap=pf.snap_point(np.array(key,np.float32));snap_pos[key]=snap
                sim.set_agent_state(snap,np.quaternion(*r["q"]),reset_sensors=True)
                m=statistics(sem_image(),oid)
                if m["px"]>=103:snap_positive.append((r,snap,m))
            dhead=dict(raw_controls=len(sel),unique_annotated_xyz=len(xyz),unique_official_gate_xyz=len(full_v),
               exact_rounded_xyz_shared=len({tuple(np.round(p,4)) for p in xyz}&{tuple(np.round(p,4)) for p in full_v}),
               min_xyz_matching_gap_m=round(float(raw_farthest),4),max_navmesh_snap_shift_m=round(float(max_raw_offset),4),
               raw_areas_max=max(r["objects"][label]["px"] for r in sel),snapped_103px_poses=len(snap_positive),
               snapped_103px_positions=len({tuple(s) for _,s,m in snap_positive}),
               blocked_by_whole_scene_split=False)
            dhead.pop("blocked_by_whole_scene_split")
            all_results[label]=dict(control=dhead,witnesses=[])
            if label=="credited":continue
            t0=274 if label=="nearer" and mode!="early" else 0
            budget=(300-t0) if mode!="extended" else 90
            candidate_points={}
            for r,p,m in snap_positive:
                tup=tuple(p)
                if tup not in candidate_points:candidate_points[tup]=geodesic(old["actual"][t0]["p"],p)
            cand=sorted((v,p) for p,v in candidate_points.items() if v is not None)
            dhead["closest_positive_sample_geodesic_from_selected_step_m"]=round(cand[0][0],3) if cand else None
            if not cand:continue
            # Try the closest distinct snapped annotation points, in a score-independent order.
            # Use point oracle only in this diagnostic. Charge feasible turns needed to see a target.
            follower=ShortestPathFollower(sim,goal_radius=.16,return_one_hot=False,stop_on_error=True)
            seen=[];best=None
            for geo,point in cand[:12]:
                load_state(t0);moves=[];best_this=None
                for _ in range(min(budget,160)):
                    state=sim.get_agent_state();agent=sim.get_agent(0)
                    observations=[]
                    for j in range(12):
                        m=statistics(sem_image(),oid)
                        calc_turn=[2]*j if j<=6 else [3]*(12-j)
                        if m["px"]>=103 and m["center_px"]>=103:
                            observations.append((len(calc_turn),-m["center_px"],calc_turn,m))
                        agent.act(2)
                    agent.set_state(state,reset_sensors=True,infer_sensor_states=False)
                    if observations:
                        _,_,rotate,m=min(observations)
                        if len(moves)+len(rotate)+1<=budget:
                            best_this=(moves+rotate,report_gate(oid),m);break
                    a=follower.get_next_action(np.array(point,np.float32))
                    if a not in (1,2,3):break
                    moves.append(int(a));agent.act(int(a))
                seen.append(dict(geodesic_m=round(geo,3),candidate_steps=len(moves),clear=bool(best_this)))
                if best_this and (best is None or len(best_this[0])<len(best[0])):best=best_this
                if best and len(best[0])<=8:break
            if best is None:
                all_results[label]["witnesses"].append(dict(prefix_step=t0,remaining=300-t0,searched_points=len(seen),
                   verified=False));private[label]=dict(candidates=seen);continue
            moves,at_gate,m=best
            # Execute the exact historical prefix physically, then execute candidate actions natively.
            _reset_environment(env,item,data)
            for r in rows[:t0]:
                if 1<=r["action"]<=5:env.step(_env_action(r["action"]))
            assert np.linalg.norm(sim.get_agent_state().position-old["actual"][t0]["p"])<.002
            frames=[]
            for j in range(len(moves)+1):
                st=sim.get_agent_state();met=statistics(sem_image(),oid);good=report_gate(oid)
                frames.append(dict(j=j,p=st.position.tolist(),q=st.rotation.components.tolist(),mask=met,reportable=good))
                if j<len(moves):env.step(_env_action(moves[j]))
            end=frames[-1]
            assert end["mask"]["center_px"]>=103 and at_gate==end["reportable"]
            pos=sim.get_agent_state().position.copy()
            # Positive both sight and report at end? If not, do not silently claim such a joint witness.
            w=dict(prefix_step=t0,remaining=300-t0,searched_points=len(seen),verified=True,
                actions_to_centered_view=len(moves),first_any=next(f["j"] for f in frames if f["mask"]["px"]>0),
                first_centered103=next(f["j"] for f in frames if f["mask"]["center_px"]>=103),
                final_area_px=end["mask"]["px"],final_center_px=end["mask"]["center_px"],
                official_reportable_at_sight=at_gate,net_m=round(float(np.linalg.norm(pos-old["actual"][t0]["p"])),3))
            all_results[label]["witnesses"].append(w);private[label]=dict(candidates=seen,frames=frames,actions=moves)
            rgb=sim._sensors["rgb"];rgb.draw_observation()
            Image.fromarray(np.asarray(rgb.get_observation())[:,:,:3]).save(HERE/"private"/(label+"_physical_"+mode+".jpg"),quality=94)
            print(label,w,flush=True)
        suffix="" if mode=="budget" else "_"+mode
        save(HERE/"private"/("walks"+suffix+".json"),private);save(HERE/("physical"+suffix+".json"),all_results)
    finally:env.close()

if __name__=="__main__":
    from evaluation.main.evaluator import _env_action, _near_target_ids, _reset_environment
    os.umask(0o077)
    run()
