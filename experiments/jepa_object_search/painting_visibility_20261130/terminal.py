"""Account for the final delivered pose separately from the 300 actionable observations."""
from sweep import *
from evaluation.main.evaluator import _reset_environment,_env_action

def run():
    d=read(HERE/"private/views.json");case,=[c for c in read(PANEL)["rows"] if c["ordinal"]==14]
    accept=read(LIVE_ACCEPTED/(case["episode_id"]+".json"));doc=read(Path(accept["result"]))
    ep,=doc["episodes"];opts=doc["manifest"]["arguments"];group=Path(opts["dataset_dir"])/case["scene"]
    data=run_eval.load_custom_dataset(*(str(group/(n+".json")) for n in ("episodes","queries","goals")),goal_type="description")
    item,=[r for r in data if r.episode_id==case["episode_id"]];data.episodes=[item]
    root=Path(opts["scene_root"]);cfg=run_eval.load_habitat_config(opts["config"])
    run_eval.configure_hm3d_scene_root(cfg,root);run_eval.attach_resolved_scene_paths(data,root)
    sensors=cfg.habitat.simulator.agents.main_agent.sim_sensors;sem=OmegaConf.structured(HabitatSimSemanticSensorConfig)
    for k in ("hfov","orientation","position","height","width"):sem[k]=sensors.rgb[k]
    with read_write(cfg.habitat.simulator):
        sensors["semantic"]=sem;cfg.habitat.simulator.scene=item.scene_id;cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=-1
    env=run_eval.Env(cfg);sim=env.sim;oids={k:int(o) for o,k in d["ids"].items()}
    try:
        _reset_environment(env,item,data)
        r=ep["paper"]["steps"][-1];p=d["actual"][-1];sim.set_agent_state(np.array(p["p"],np.float32),np.quaternion(*p["q"]),reset_sensors=True)
        if 1<=r["action"]<=5:env.step(_env_action(r["action"]))
        st=sim.get_agent_state();target=ep["trajectory_positions"][-1]["position"]
        assert np.linalg.norm(st.position-target)<.002
        previous=[r["step"] for r in d["actual"] if np.all(np.round(np.asarray(r["p"]),5)==np.round(st.position.astype(float),5))]
        agent=sim.get_agent(0);sensor=sim._sensors["semantic"];peaks={k:0 for k in oids}
        for _ in range(12):
            sensor.draw_observation();im=np.asarray(sensor.get_observation())
            for label,o in oids.items():peaks[label]=max(peaks[label],int((im==o).sum()))
            agent.act(2)
        answer=dict(last_action=int(r["action"]),position_already_in_history=bool(previous),first_same_actionable_step=previous[0] if previous else None,
                full_trajectory_unique_positions=147+int(not bool(previous)),extra_action_budget=0,resolution=[1280,1280],terminal_native_yaws=12,peak_pixels=peaks)
        save(HERE/"terminal.json",answer);print(answer)
    finally:env.close()

if __name__=="__main__":
    os.umask(0o077)
    run()
