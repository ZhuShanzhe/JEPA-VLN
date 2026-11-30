"""Diagnostic on recorded ground positions only. All scans use the configured angle actions."""
import csv
import json
import os
from pathlib import Path
import sys
import numpy as np
import quaternion
import habitat_sim as hs
from PIL import Image
from habitat.config import read_write
from habitat.config.default_structured_configs import HabitatSimSemanticSensorConfig
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
from habitat.utils.geometry_utils import quaternion_from_coeff
from omegaconf import OmegaConf
from evaluation.main import run_eval
from evaluation.main.evaluator import _reset_environment, _env_action, _near_target_ids, _snap_position

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"most_live_comparison"))
from audit import PANEL, PANEL_HASH, RT, LIVE_ACCEPTED, read, digest, save


def statistics(mask, oid):
    yy,xx=np.nonzero(mask==oid)
    count=len(xx)
    box=[int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1] if count else None
    return dict(px=count,center_px=int(((xx>=80)&(xx<240)&(yy>=80)&(yy<240)).sum()),box=box)


def main():
    assert digest(PANEL)==PANEL_HASH and os.environ["LIBGL_ALWAYS_SOFTWARE"]=="1"
    case,=[x for x in read(PANEL)["rows"] if x["ordinal"]==14]
    eid=case["episode_id"]; accept=read(LIVE_ACCEPTED/(eid+".json"))
    path=Path(accept["result"]);assert digest(path)==accept["result_sha256"]
    doc=read(path); ep,=doc["episodes"]; opts=doc["manifest"]["arguments"]
    ds=Path(opts["dataset_dir"])/case["scene"]
    data=run_eval.load_custom_dataset(*(str(ds/(k+".json")) for k in ("episodes","queries","goals")),goal_type="description")
    item,=[r for r in data if r.episode_id==eid];data.episodes=[item]
    ids=sorted(map(int,item.target_object_ids))
    prev=read(ROOT/"most_remaining_20261130/private/14/details.json")
    label_by_id={o:"credited" if prev["objects"][str(o)]["credit"] else ("nearer" if prev["objects"][str(o)]["closest"]<1 else "farther") for o in ids}
    assert set(label_by_id.values())=={"credited","nearer","farther"}
    source=Path(opts["scene_root"]);cfg=run_eval.load_habitat_config(opts["config"])
    run_eval.configure_hm3d_scene_root(cfg,source);run_eval.attach_resolved_scene_paths(data,source)
    sensors=cfg.habitat.simulator.agents.main_agent.sim_sensors
    rgb=sensors.rgb; sem=OmegaConf.structured(HabitatSimSemanticSensorConfig)
    for k in ("hfov","position","orientation"):sem[k]=rgb[k]
    sem.width=sem.height=320
    with read_write(cfg.habitat.simulator):
        sensors["semantic"]=sem
        cfg.habitat.simulator.scene=item.scene_id
        cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=-1
    env=run_eval.Env(cfg)
    rows=ep["paper"]["steps"]
    assert len(rows)==len(prev["frames"])==300
    output=HERE/"private";output.mkdir(exist_ok=True)
    saved=[]
    def render_sensor(name):
        sensor=env.sim._sensors[name]
        sensor.draw_observation()
        return np.asarray(sensor.get_observation())
    def pose_record():
        st=env.sim.get_agent_state()
        cam=st.sensor_states["semantic"]
        return dict(p=st.position.tolist(),q=st.rotation.components.tolist(),camera_xyz=cam.position.tolist(),
                    camera_wxyz=cam.rotation.components.tolist())
    def get(name,seq,yaw=0,pitch=0):
        s=pose_record()
        mask=render_sensor("semantic").squeeze()
        assert mask.shape==(320,320)
        m={label_by_id[o]:statistics(mask,o) for o in ids}
        return dict(kind=name,step=int(seq),left=int(yaw),up=int(pitch),**s,objects=m)
    try:
        frame=_reset_environment(env,item,data)
        sim=env.sim; agent=sim.get_agent(0);pf=sim.pathfinder
        keys={s.name:k for k,s in agent.agent_config.action_space.items()}
        print("action_specs",[(str(k),s.name,getattr(s.actuation,"amount",None)) for k,s in agent.agent_config.action_space.items()],flush=True)
        assert "turn_left" in keys
        pitch_is_native=set(("look_up","look_down"))<=keys.keys()
        tilt=float(agent.agent_config.action_space[keys["look_up"]].actuation.amount) if pitch_is_native else 15.
        turn=float(agent.agent_config.action_space[keys["turn_left"]].actuation.amount)
        assert turn==30
        def sweep(st,kind,t):
            rows=[]
            for pitch in (0,1,-1,2,-2):
                sim.set_agent_state(st.position,st.rotation,reset_sensors=True)
                if pitch and pitch_is_native:
                    for _ in range(abs(pitch)):agent.act(keys["look_up" if pitch>0 else "look_down"])
                elif pitch:
                    augmented=agent.get_state()
                    for sensor in augmented.sensor_states.values():
                        sensor.rotation=sensor.rotation*quaternion.from_rotation_vector([np.deg2rad(tilt*pitch),0,0])
                    agent.set_state(augmented,reset_sensors=True,infer_sensor_states=False)
                for yaw in range(12):
                    r=get(kind,t,yaw,pitch)
                    assert np.linalg.norm(np.array(r["p"])-st.position)<1e-4
                    assert abs(r["camera_xyz"][1]-(rgb.position[1]+st.position[1]))<.001
                    rows.append(r)
                    agent.act(keys["turn_left"])
            agent.set_state(st,reset_sensors=True,infer_sensor_states=False)
            return rows
        positions={}; keys_by_t={}; actual=[]
        for i,(r,old) in enumerate(zip(rows,prev["frames"])):
            st=sim.get_agent_state()
            assert np.linalg.norm(st.position-r["position_before"])<.002
            sample=get("actual",i)
            for o in ids:
                assert sample["objects"][label_by_id[o]]["px"]==old["pixels"][str(o)]
                assert int(np.count_nonzero(np.asarray(frame["semantic"])==o))==old["pixels"][str(o)]
            actual.append(sample)
            key=tuple(np.round(st.position.astype(float),decimals=5))
            keys_by_t[i]=key
            positions.setdefault(key,[]).append(i)
            if len(positions[key])==1:saved.append((i,st))
            if 1<=r["action"]<=5:frame=env.step(_env_action(r["action"]))
        print("positions",len(saved),"actual",len(actual),flush=True)
        scans=[]; branch=[]; control=[]; threshold=.25
        for count,(i,st) in enumerate(saved):
            scans.extend(sweep(st,"history",i))
            if count%25==0:print("scanned",count+1,"of",len(saved),flush=True)
        # The first stored pose may have a different heading than step 274. Branch uses the exact original sequence.
        _reset_environment(env,item,data)
        for r in rows[:274]:
            if 1<=r["action"]<=5:env.step(_env_action(r["action"]))
        assert np.linalg.norm(sim.get_agent_state().position-rows[274]["position_before"])<.002
        credited=set(ep["reached_targets"]); assert len(credited)==1 and credited==set(prev["frames"][274]["before"])
        path_views=[(int(o),np.asarray(_snap_position(pf,v) or v,np.float32)) for o,vs in item.view_points.items() if int(o) not in credited for v in vs]
        pathfinder=hs.MultiGoalShortestPath()
        pathfinder.requested_start=pf.snap_point(sim.get_agent_state().position)
        pathfinder.requested_ends=[v for _,v in path_views];assert pf.find_path(pathfinder)
        next_id,dest=path_views[pathfinder.closest_end_point_index]
        follower=ShortestPathFollower(sim,goal_radius=.17,return_one_hot=False,stop_on_error=True)
        moves=[]
        def near():
            return set(map(int,_near_target_ids(sim.get_agent_state().position,ids,item.target_positions,threshold,pf,item.view_points)))
        for k in range(7):
            st=sim.get_agent_state()
            record=get("branch_actual",k)
            record["near_labels"]=sorted(label_by_id[o] for o in near())
            record["range_to_closest_official_view_m"]=float(np.linalg.norm(dest-pf.snap_point(st.position)))
            branch.append(record); branch.extend(sweep(st,"branch_scan",k))
            if near()-credited:
                assert k==6 and next_id in near()
                moves.append(6);break
            a=follower.get_next_action(dest)
            assert a in (1,2,3);moves.append(int(a));env.step(_env_action(a))
        assert len(moves)==7 and moves[-1]==6
        # All official annotated views (reachable from the episode's start); authored orientation at default sensor pitch.
        goals_doc=read(ds/"goals.json")["goals"]; source_position=pf.snap_point(np.array(rows[0]["position_before"],np.float32))
        for g in goals_doc.values():
            o=int(g["object_id"])
            if o not in ids:continue
            for j,vp in enumerate(g["view_points"]):
                a=vp["agent_state"];p=np.array(a["position"],np.float32)
                q=hs.ShortestPath();q.requested_start=source_position;q.requested_end=pf.snap_point(p)
                if not pf.find_path(q):continue
                assert sim.set_agent_state(p,quaternion_from_coeff(a["rotation"]),reset_sensors=True)
                rec=get("control",j);rec["for"]=label_by_id[o];control.append(rec)
        for label in label_by_id.values():
            assert max(r["objects"][label]["px"] for r in control if r["for"]==label)>10
        # Save nonpublic paired RGB and sensor pose for independent review of maximal samples.
        # These are excluded from the shareable summary.
        def picture(r,name):
            import quaternion
            state=agent.get_state()
            state.position=np.asarray(r["p"],np.float32);state.rotation=np.quaternion(*r["q"])
            for s in state.sensor_states.values():
                s.position=np.asarray(r["camera_xyz"],np.float32);s.rotation=np.quaternion(*r["camera_wxyz"])
            agent.set_state(state,reset_sensors=True,infer_sensor_states=False)
            m=render_sensor("semantic").squeeze()
            errors=[abs(statistics(m,o)["px"]-r["objects"][label_by_id[o]]["px"]) for o in ids]
            assert max(errors)<=3
            rgb_frame=render_sensor("rgb")
            Image.fromarray(rgb_frame[:,:,:3]).save(output/(name+".jpg"),quality=94)
        save(output/"views.json",dict(ids={str(o):k for o,k in label_by_id.items()},actual=actual,history=scans,control=control,branch=branch,
            historical_steps_by_anchor={str(v[0]):v for v in positions.values()},branch_actions=moves,
            tilt=tilt,turn=turn,pitch_is_native=pitch_is_native,action_names=sorted(keys),base_height_m=float(rgb.position[1]),configured_pitch_deg=float(np.degrees(float(rgb.orientation[0]))),
            input_sha256=digest(path),source_sha256=digest(Path(__file__))))
        for label in label_by_id.values():
            for tag,group in [("history",scans),("control",[r for r in control if r["for"]==label]),("branch",[r for r in branch if r["kind"]=="branch_scan"])]:
                r=max(group,key=lambda r:r["objects"][label]["center_px"])
                if r["objects"][label]["px"]:picture(r,label+"_"+tag+"_centered")
        print("finished",len(scans),len(control),len(branch),moves,flush=True)
    finally:env.close()


if __name__=="__main__":
    os.umask(0o077)
    main()
