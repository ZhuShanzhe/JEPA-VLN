"""Posthoc same-floor room membership and taxicab-free distance to sampled visible mirror poses."""
import csv,json,os,sys,math
from pathlib import Path
from functools import lru_cache
import numpy as np
from omegaconf import OmegaConf
from habitat.config import read_write
from habitat.config.default_structured_configs import HabitatSimSemanticSensorConfig
import habitat_sim
from habitat_sim.utils.common import quat_from_angle_axis
from evaluation.main import run_eval
from evaluation.main.evaluator import _reset_environment,_snap_position,_geodesic_distance_to_any
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;RT=ROOT/"mapping_runtime"
def read(p):return json.loads(Path(p).read_bytes())
def save(p,obj):p.write_text(json.dumps(obj,indent=2)+"\n")

def load():
    row=next(r for r in read(RT/"pilots/jepa_round1_five_20261120/panel.json")["rows"] if r["ordinal"]==21)
    path=Path(read(RT/"pilots/most_live_revisit_20261129/comparison/accepted/second"/(row["episode_id"]+".json"))["result"])
    doc=read(path);ep=doc["episodes"][0];args=doc["manifest"]["arguments"]
    ddir=Path(args["dataset_dir"])/row["scene"];meta=read(ddir/"goals.json")["goals"]
    data=run_eval.load_custom_dataset(*(str(ddir/(s+".json")) for s in ("episodes","queries","goals")),goal_type=args["goal_type"])
    item,=[i for i in data if i.episode_id==row["episode_id"]];data.episodes=[item]
    cfg=run_eval.load_habitat_config(args["config"]);sr=Path(args["scene_root"])
    run_eval.configure_hm3d_scene_root(cfg,sr);run_eval.attach_resolved_scene_paths(data,sr)
    sim=cfg.habitat.simulator; rgb=sim.agents.main_agent.sim_sensors.rgb
    layers=sim.agents.main_agent.sim_sensors
    sm=OmegaConf.structured(HabitatSimSemanticSensorConfig)
    for key in ("hfov","position","orientation"):sm[key]=rgb[key]
    sm.width=sm.height=320
    with read_write(sim):
        for key in list(layers.keys()):
            if key!="rgb":del layers[key]
        layers.rgb.width=layers.rgb.height=32
        layers["semantic"]=sm;sim.scene=item.scene_id;sim.habitat_sim_v0.gpu_device_id=-1
    region={}
    for s in csv.reader(next(sr.glob("*"+row["scene"]+"*/*.semantic.txt")).open()):
        if len(s)==4 and s[0].isdigit():region[int(s[0])]=(s[2],int(s[3]))
    env=run_eval.Env(cfg)
    _reset_environment(env,item,data)
    return env,item,ep,meta,region,path

def main():
    os.umask(0o077);(HERE/"private").mkdir(exist_ok=True)
    env,item,ep,meta,region,result=load()
    try:
        sim=env.sim;agent=sim.get_agent(0);pf=sim.pathfinder
        snapshot=agent.get_state()
        sensor=snapshot.sensor_states["semantic"]
        camera_offset=sensor.position-snapshot.position
        relative=snapshot.rotation.inverse()*sensor.rotation
        base=snapshot.rotation
        missed=sorted(set(item.target_object_ids)-set(ep["reached_targets"]))
        target_region={region[i][1] for i in missed}
        assert len(missed)==2 and len(target_region)==1 and target_region.isdisjoint({region[i][1] for i in ep["reached_targets"]})
        rid=next(iter(target_region));floor_y=float(snapshot.position[1])
        down=quat_from_angle_axis(-math.pi/2,np.array([1.,0,0]))
        def view(pos,rot,offset):
            # This is a posthoc diagnostic camera; no observation goes to the policy.
            st=agent.get_state();st.position=np.asarray(pos);st.rotation=base
            v=st.sensor_states["semantic"];v.position=st.position+offset;v.rotation=rot
            st.sensor_states["semantic"]=v
            agent.set_state(st,reset_sensors=False,infer_sensor_states=False)
            return np.asarray(sim.get_sensor_observations()["semantic"]).squeeze()
        def sweep(p,angles):
            best=[0 for _ in missed]
            for k in angles:
                h=base*quat_from_angle_axis(k*math.pi/6,np.array([0.,1.,0.]))*relative
                im=view(p,h,camera_offset)
                best=[max(b,int(np.count_nonzero(im==o))) for b,o in zip(best,missed)]
            return best
        @lru_cache(None)
        def ground(p):
            im=view(p,down,np.array([0,.5,0]))
            window=im[150:170,150:170]
            ids,cs=np.unique(window,return_counts=True)
            idx=int(np.argmax(cs));name,reg=region.get(int(ids[idx]),("unknown",None))
            ground.counts[(int(ids[idx]),name,reg)]=ground.counts.get((int(ids[idx]),name,reg),0)+1
            return reg if cs[idx]/window.size>=.85 and name in ("floor","carpet","rug") else None
        ground.counts={}
        def tup(p):return tuple(map(float,p))
        logs=read(ROOT/"most_remaining_20261130/private/21/details.json")["frames"]
        assert all(f["pixels"][str(o)]==0 for f in logs for o in missed)
        segs=read(ROOT/"explore_continue_20261130/private/physical_rows.json")
        paths={"historical":[f["p"] for f in logs]}
        for a,seq in segs.items():paths[a]=[logs[int(a)]["p"]]+[s["p"] for s in seq]
        basic={}
        for k,path in paths.items():
            values=[ground(tup(p)) for p in path]
            best=[sweep(p,range(12)) for p in {tup(p) for p in path}]
            basic[k]=dict(poses=len(path),floor_identified=sum(v is not None for v in values),
                poses_in_missing_mirror_room=values.count(rid),distinct_floor_regions=len(set(values)-{None}),
                max_missing_mirror_pixels_over_12_yaws=np.max(best,axis=0).tolist())
        save(HERE/"room_check.json",basic);print("rooms",basic,"semantic floor modes",ground.counts,flush=True)
        # Visibility is not equivalent to a report viewpoint. Sample all navmesh points
        # in the bbox around the targets and the observed routes, including adjacent rooms.
        target_xyz=np.array([item.target_positions[o] for o in missed])
        pathpoints=np.array(sum(paths.values(),[]))
        low=np.minimum(pathpoints.min(axis=0),target_xyz.min(axis=0));high=np.maximum(pathpoints.max(axis=0),target_xyz.max(axis=0))
        island=pf.get_island(np.asarray(paths["historical"][0]))
        lo=np.floor((low[[0,2]]-2.0)/.3).astype(int);hi=np.ceil((high[[0,2]]+2.)/.3).astype(int)
        viewpoints={};samples=0
        # Capture four legal base headings spanning 360 degrees (120° horizontal HFOV).
        # Official source goal views are included as anchors even if between lattice sites.
        def push(x):
            nonlocal samples
            p=np.asarray(pf.snap_point(np.asarray(x,np.float32)))
            if not np.isfinite(p).all() or abs(float(p[1]-floor_y))>.45 or pf.get_island(p)!=island:return
            if np.linalg.norm(p[[0,2]]-np.asarray(x)[[0,2]])>.12:return
            key=tuple(np.round(p,3))
            if key in viewpoints:return
            counts=sweep(p,range(0,12,3))
            viewpoints[key]=counts;samples+=1
        for o in missed:
            for p in item.view_points[o]:push(p)
        for ix in range(lo[0],hi[0]+1):
            for iz in range(lo[1],hi[1]+1):push([ix*.3,floor_y,iz*.3])
        print("direct samples",samples,flush=True)
        def visible_ends(threshold):
            return [np.asarray(p,np.float32) for p,counts in viewpoints.items() if max(counts)>=threshold]
        # Refine at 0.15m within half a metre of the coarse visible boundary.
        points0=list(viewpoints)
        for p in [np.array(p) for p,c in viewpoints.items() if max(c)>0]:
            for dx in (-.15,0,.15):
                for dz in (-.15,0,.15):push(p+np.array([dx,0,dz]))
        for p in set(tup(p) for path in paths.values() for p in path):
            viewpoints[tuple(np.round(p,3))]=sweep(p,range(12))
        found={}
        for threshold in (1,103):
            ends=visible_ends(threshold);assert ends
            @lru_cache(None)
            def geo(p):
                return _geodesic_distance_to_any(pf,_snap_position(pf,p) or list(p),ends)
            found[threshold]={}
            for k,path in paths.items():
                ds=np.array([geo(tup(p)) for p in path])
                found[threshold][k]=dict(start=round(float(ds[0]),3),minimum=round(float(ds.min()),3),
                    first_min_index=int(ds.argmin()),end=round(float(ds[-1]),3))
                if k=="historical":save(HERE/"private"/f"history_d{threshold}.json",ds.tolist())
        np.savez_compressed(HERE/"private/viewpoints.npz",pos=np.array(list(viewpoints)),pixels=np.array(list(viewpoints.values())),targets=np.array(missed))
        save(HERE/"visibility_distance.json",dict(spacing_m=.3,local_spacing_m=.15,sampled_base_positions=len(viewpoints),
             coarse_base_positions=len(points0),positions_seeing_any=len(visible_ends(1)),positions_seeing_at_least_103=len(visible_ends(103)),nearest_sampled_visible_pose=found))
        print(found,flush=True)
    finally:env.close()
if __name__=="__main__": main()
