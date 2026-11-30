"""Test the camera-only alternative on the remaining clock and mirror instances."""
from pathlib import Path
import argparse
import json
import math
import sys

import numpy as np
import quaternion

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"most_remaining_20261130"))
from geometry import PANEL, read, run_eval, read_write, OmegaConf, _reset_environment, HabitatSimSemanticSensorConfig


def replay(ordinal):
    case,=[r for r in read(PANEL)["rows"] if r["ordinal"]==ordinal]
    args=read(Path(read(Path(case["ref"]))["result"]))["manifest"]["arguments"]
    group=Path(args["dataset_dir"])/case["scene"]
    data=run_eval.load_custom_dataset(*(str(group/(k+".json")) for k in ("episodes","queries","goals")),
                                      goal_type=args["goal_type"])
    item,=[v for v in data if v.episode_id==case["episode_id"]]
    data.episodes=[item]
    scene=Path(args["scene_root"])
    cfg=run_eval.load_habitat_config(args["config"])
    run_eval.configure_hm3d_scene_root(cfg,scene)
    run_eval.attach_resolved_scene_paths(data,scene)
    sim_cfg=cfg.habitat.simulator
    sensors=sim_cfg.agents.main_agent.sim_sensors
    with read_write(sim_cfg):
        sem=OmegaConf.structured(HabitatSimSemanticSensorConfig)
        for field in ("position","hfov","orientation"):
            sem[field]=sensors.rgb[field]
        sem.width=sem.height=320
        sensors["semantic"]=sem
        for name in ("rgb","depth"):
            sensors[name].width=sensors[name].height=320
        sim_cfg.scene=item.scene_id
        sim_cfg.habitat_sim_v0.gpu_device_id=-1
    records=read(HERE.parent/("most_remaining_20261130/private/%s/details.json"%ordinal))
    lost=sorted((k for k,v in records["objects"].items() if not v["credit"]),key=lambda k:records["objects"][k]["closest"])
    grid={}
    for f in records["frames"]:
        pos=tuple(np.round(f["p"],5))
        grid.setdefault(pos,[]).append(f)
    env=run_eval.Env(cfg)
    result=[dict(actual_peak=records["objects"][k]["max_pixels"],any_locations=0,
                 at_least_103_locations=0,peak_pixels=0,peak_first_visit_step=None) for k in lost]
    try:
        _reset_environment(env,item,data)
        agent=env.sim.get_agent(0)
        rot_step=quaternion.from_rotation_vector(np.array([0,math.pi/6,0]))
        offset=np.asarray(sensors.rgb.position)
        for history in grid.values():
            base=history[0]
            p=base["p"]
            rot=np.quaternion(*base["rot"])
            counts=[[] for k in lost]
            for j in range(12):
                st=agent.get_state();st.position=np.array(p)
                for sensor in st.sensor_states.values():
                    sensor.position=np.array(p)+offset
                    sensor.rotation=rot
                agent.set_state(st,reset_sensors=False,infer_sensor_states=False)
                mask=np.asarray(env.sim.get_sensor_observations()["semantic"]).squeeze()
                for i,k in enumerate(lost):
                    count=int((mask==int(k)).sum())
                    if j==0 and abs(count-base["pixels"][k])>2:
                        raise ValueError("Historical reference view diverged")
                    counts[i].append(count)
                rot=rot_step*rot
            for i,measure in enumerate(counts):
                r=result[i]
                peak=max(measure)
                r["any_locations"]+=int(peak>0)
                r["at_least_103_locations"]+=int(peak>=103)
                if peak>r["peak_pixels"]:
                    r.update(peak_pixels=peak,peak_first_visit_step=base["t"])
        out=dict(ordinal=ordinal,positions=len(grid),yaws_per_position=12,unreported_in_order_of_nearest_viewpoint=result)
        (HERE/("yaw_%s.json"%ordinal)).write_text(json.dumps(out,indent=2)+"\n")
        print(out)
    finally:env.close()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("ordinal",type=int,choices=(1,21))
    replay(cli.parse_args().ordinal)
