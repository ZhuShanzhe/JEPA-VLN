"""Replay accepted white-door actions and export a private matching panel without API calls."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import quaternion
from habitat.config import read_write
from habitat.config.default_structured_configs import HabitatSimDepthSensorConfig,HabitatSimSemanticSensorConfig
from habitat.sims.habitat_simulator.actions import HabitatSimActions
from omegaconf import OmegaConf

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/n) for n in ("door_disambiguation_20261202","registered_instance_audit_20261201")]
from summary_door import run_data
from sources import case,evidence,read,run_eval,_env_action,_reset_environment

SIZE=518
ARMS=("paired","map_recheck","remembered_views")


def setup(path,episode):
    args=read(path)["manifest"]["arguments"]
    folder=Path(args["dataset_dir"])/episode["episode_id"].split("_ep")[0]
    ds=run_eval.load_custom_dataset(*(str(folder/(k+".json")) for k in ("episodes","queries","goals")),goal_type=args["goal_type"])
    item,=[x for x in ds if x.episode_id==episode["episode_id"]]
    ds.episodes=[item]
    cfg=run_eval.load_habitat_config(args["config"])
    run_eval.configure_hm3d_scene_root(cfg,Path(args["scene_root"]))
    run_eval.attach_resolved_scene_paths(ds,Path(args["scene_root"]))
    cfg_sim=cfg.habitat.simulator
    with read_write(cfg_sim):
        cfg_sim.scene=item.scene_id
        cfg_sim.habitat_sim_v0.gpu_device_id=-1
        cameras=cfg_sim.agents.main_agent.sim_sensors
        rgb=cameras.rgb
        sem=OmegaConf.structured(HabitatSimSemanticSensorConfig)
        depth=OmegaConf.structured(HabitatSimDepthSensorConfig)
        for sensor in (sem,depth):
            for key in ("position","orientation","hfov"):
                sensor[key]=rgb[key]
            sensor.width=SIZE
            sensor.height=SIZE
        depth.normalize_depth=False
        depth.max_depth=12.0
        cameras["semantic"]=sem
        cameras["depth"]=depth
    return run_eval.Env(cfg),ds,item,float(rgb.hfov)


def observe(env,fov,doors,regions):
    sensors=env.sim.get_sensor_observations()
    rgb=cv2.resize(sensors["rgb"][...,:3],(SIZE,SIZE),interpolation=cv2.INTER_AREA)
    sem=np.squeeze(sensors["semantic"])
    depth=np.squeeze(sensors["depth"])
    assert sem.shape==depth.shape==(SIZE,SIZE)
    camera=env.sim.get_agent(0).get_state().sensor_states["rgb"]
    pose=np.eye(4)
    pose[:3,:3]=quaternion.as_rotation_matrix(camera.rotation)@np.diag([1.,-1.,-1.])
    pose[:3,3]=camera.position
    focal=SIZE/2/np.tan(np.deg2rad(fov)/2)
    items=[]
    ys,xs=np.nonzero(np.isin(sem,list(doors)))
    for oid in np.unique(sem[ys,xs]):
        yy,xx=np.nonzero(sem==oid)
        if len(xx)<200 or min(np.ptp(xx),np.ptp(yy))<12:
            continue
        items.append((int(oid),(xx.min(),yy.min(),xx.max()+1,yy.max()+1),"oracle_box"))
    for box in regions:
        l,t,r,b=np.clip(np.round(box),0,SIZE).astype(int)
        if min(r-l,b-t)<10:
            continue
        ids,counts=np.unique(sem[t:b,l:r],return_counts=True)
        pool=sorted(((int(n),int(i)) for i,n in zip(ids,counts) if i in doors),reverse=True)
        if pool and pool[0][0]>=(r-l)*(b-t)*.28 and pool[0][0]>=.85*sum(n for n,_ in pool):
            items.append((pool[0][1],(l,t,r,b),"logged_mask_box"))
    for oid,box,mode in items:
        l,t,r,b=map(int,box)
        # The point sampler only sees observed depth and the supplied rectangle.
        f=max(1,(r-l)//5);g=max(1,(b-t)//5)
        patch=depth[t+g:b-g,l+f:r-f]
        valid=np.isfinite(patch)&(patch>.08)&(patch<11.9)
        if valid.sum()<20:
            continue
        med=np.median(patch[valid])
        best=np.unravel_index(np.argmin(np.where(valid,np.abs(patch-med),np.inf)),patch.shape)
        y,x=t+g+best[0],l+f+best[1]
        p=pose[:3,:3]@np.array([(x+.5-SIZE/2)*med/focal,(y+.5-SIZE/2)*med/focal,med])+pose[:3,3]
        yield rgb,pose,p,oid,list(map(int,box)),mode


def collect(out):
    out.mkdir(parents=True,exist_ok=False)
    _,path,episode=evidence("fixed_jepa",case(32))
    common=episode["paper"]["steps"]
    manifest=[]
    for arm in ARMS:
        record,rows=run_data(ROOT/"door_disambiguation_20261202"/"trials"/arm)
        boxes={r["source_step"]:r["regions"] for r in rows if r["event"]=="door_mask_depth"}
        env,ds,item,fov=setup(path,episode)
        try:
            _reset_environment(env,item,ds)
            agent=env.sim.get_agent(0)
            objects=env.sim.semantic_annotations().objects
            categories={objects[int(i)].category.name().casefold() for i in item.target_object_ids}
            doors={i for i,o in enumerate(objects) if o and o.category and o.category.name().casefold() in categories}
            cut=record["cut"]
            for step,row in enumerate(common[:cut]+record["events"]):
                if step<cut:
                    assert np.linalg.norm(agent.get_state().position-row["position_before"])<.002
                elif step in boxes or (step-cut)%3==0:
                    found=list(observe(env,fov,doors,boxes.get(step,[])))
                    if found:
                        name=f"view_{len(manifest):04d}.jpg"
                        assert cv2.imwrite(str(out/name),cv2.cvtColor(found[0][0],cv2.COLOR_RGB2BGR))
                        for _,pose,p,oid,box,mode in found:
                            manifest.append(dict(image=name,box=box,physical_id=oid,arm=arm,step=step,
                                                 source=mode,c2w=pose.tolist(),point=p.tolist()))
                action=row["action"]
                if action in (1,2,3):agent.act(getattr(HabitatSimActions,_env_action(action)))
                elif action in (4,5):env.task.actions[_env_action(action)].step(task=env.task)
                else:assert action in (0,6)
        finally:
            env.close()
    (out/"panel.json").write_text(json.dumps(manifest))
    print("recorded",len(manifest),"door observations")


if __name__=="__main__":
    collect(Path(sys.argv[1]))
