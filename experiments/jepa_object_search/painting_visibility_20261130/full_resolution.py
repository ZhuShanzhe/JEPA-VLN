"""Re-render native camera poses at RGB resolution, with paired semantic/depth controls."""
from sweep import *
import quaternion
from evaluation.main.evaluator import _reset_environment

def run():
    old=read(HERE/"private/views.json")
    case,=[c for c in read(PANEL)["rows"] if c["ordinal"]==14]
    ac=read(LIVE_ACCEPTED/(case["episode_id"]+".json"));d=read(Path(ac["result"]));opts=d["manifest"]["arguments"]
    group=Path(opts["dataset_dir"])/case["scene"]
    data=run_eval.load_custom_dataset(*(str(group/(n+".json")) for n in ("episodes","queries","goals")),goal_type="description")
    item,=[r for r in data if r.episode_id==case["episode_id"]];data.episodes=[item]
    src=Path(opts["scene_root"]);cfg=run_eval.load_habitat_config(opts["config"])
    run_eval.configure_hm3d_scene_root(cfg,src);run_eval.attach_resolved_scene_paths(data,src)
    sensors=cfg.habitat.simulator.agents.main_agent.sim_sensors;sem=OmegaConf.structured(HabitatSimSemanticSensorConfig)
    for k in ("hfov","position","orientation","width","height"):sem[k]=sensors.rgb[k]
    assert sem.height==sem.width==1280 and sem.hfov==120
    with read_write(cfg.habitat.simulator):
        sensors["semantic"]=sem;cfg.habitat.simulator.scene=item.scene_id
        cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=-1
    env=run_eval.Env(cfg);sim=env.sim
    oids={k:int(o) for o,k in old["ids"].items()}
    f=640./np.tan(np.deg2rad(60.))
    def render(r,depth=False):
        sim.set_agent_state(np.array(r["p"],np.float32),np.quaternion(*r["q"]),reset_sensors=True)
        st=sim.get_agent_state().sensor_states["semantic"]
        assert abs(abs(np.dot(st.rotation.components,r["camera_wxyz"]))-1)<1e-5
        assert np.linalg.norm(st.position-r["camera_xyz"])<1e-4
        s=sim._sensors["semantic"];s.draw_observation();im=np.asarray(s.get_observation()).squeeze()
        if not depth:return im
        s=sim._sensors["depth"];s.draw_observation();z=np.asarray(s.get_observation()).squeeze()
        assert z.shape==im.shape==(1280,1280)
        return im,z
    def vec(q,v):
        return quaternion.rotate_vectors(np.quaternion(*q),v)
    try:
        _reset_environment(env,item,data)
        historical=[r for r in old["history"] if r["up"]==0]
        critical=next(int(k) for k,steps in old["historical_steps_by_anchor"].items() if 274 in steps)
        sets={"all_historical_native":historical,"branch_report_point":[r for r in old["branch"] if r["kind"]=="branch_scan" and r["step"]==6 and not r["up"]]}
        totals={};raw={}
        for label,poses in sets.items():
            peaks={k:0 for k in oids};first={k:None for k in oids};positive={k:0 for k in oids};criticalmax=peaks.copy()
            for i,r in enumerate(poses):
                im=render(r)
                for k,o in oids.items():
                    n=int((im==o).sum())
                    if n:
                        positive[k]+=1
                        if first[k] is None:first[k]=dict(step=r["step"],left=r["left"],px=n)
                    peaks[k]=max(peaks[k],n)
                    if r["step"]==critical:criticalmax[k]=max(criticalmax[k],n)
            totals[label]=dict(rendered=len(poses),peak_pixels=peaks,positive_frames=positive,first=first)
            if label=="all_historical_native":totals[label]["step274_peak"]=criticalmax
            print(label,totals[label],flush=True)
        # For each target, sample fragments of its actual semantic surface (from its best centered positive control).
        # Reproject the positive pixels through the other independently aligned views. Local depth is axial, in metres.
        occlusion={}
        for name in ("nearer","farther"):
            oid=oids[name];r=max((r for r in old["control"] if r["for"]==name),key=lambda r:r["objects"][name]["center_px"])
            mask,depth=render(r,True)
            ys,xs=np.nonzero((mask==oid)&np.isfinite(depth)&(depth>.01))
            positions=[]
            for a in (.2,.5,.8):
                for b in (.2,.5,.8):
                    u=float(np.quantile(xs,a));v=float(np.quantile(ys,b));i=np.argmin((xs-u)**2+(ys-v)**2)
                    x,y=int(xs[i]),int(ys[i]);z=float(depth[y,x])
                    local=np.array([(x+.5-640)/f*z,-(y+.5-640)/f*z,-z])
                    w=np.array(r["camera_xyz"])+vec(r["camera_wxyz"],local)
                    positions.append(w)
            assert len({tuple(np.round(v,4)) for v in positions})>=6
            # Validate against an independent annotated positive view for each patch. Only patches which land on
            # the target at near-identical measured depth (within 10 cm) will enter occlusion summaries.
            alternatives=sorted((s for s in old["control"] if s["for"]==name and
                .20<np.linalg.norm(np.array(s["p"])-r["p"])<3.),key=lambda s:-s["objects"][name]["center_px"])
            def project(v,w):
                X,Y,Z=quaternion.rotate_vectors(np.quaternion(*v["camera_wxyz"]).inverse(),w-v["camera_xyz"])
                if Z>=-.01:return None
                u=int(np.floor(640+f*X/(-Z)));v0=int(np.floor(640-f*Y/(-Z)))
                if 1<=u<1279 and 1<=v0<1279:return u,v0,float(-Z)
            ok=set()
            for s in alternatives[:16]:
                im,zmap=render(s,True)
                for i,w in enumerate(positions):
                    pix=project(s,w)
                    if not pix:continue
                    u,v,z=pix
                    if im[v,u]==oid and abs(z-float(zmap[v,u]))<.10:ok.add(i)
            evidence=[]
            rows=[s for s in historical if s["step"]==critical]
            for s in rows:
                im,zmap=render(s,True)
                for i in sorted(ok):
                    pix=project(s,positions[i])
                    if not pix:continue
                    u,v,z=pix
                    if not 200<=u<1080:continue
                    dz=float(zmap[v,u]);seg=int(im[v,u])
                    if not .01<dz<9.95:continue
                    evidence.append(dict(patch=i,column=u,row=v,predicted_z=z,observed_z=dz,gap=z-dz,semantic_id=seg,
                                         blocked=(z-dz>.15 and seg!=oid)))
            per={}
            for e in evidence:per.setdefault(e["patch"],[]).append(e)
            count=sum(all(e["blocked"] for e in es) for es in per.values())
            clean=[e for es in per.values() if all(e["blocked"] for e in es) for e in es]
            cats={}
            for e in clean:
                ind=e["semantic_id"];anns=sim.semantic_annotations().objects
                cat=anns[ind].category.name() if ind<len(anns) and anns[ind] is not None else "unlabeled"
                cats[cat]=cats.get(cat,0)+1
            occlusion[name]=dict(control_full_px=len(xs),validated_patches=len(ok),projectable_with_measured_depth=len(per),
                            consistently_in_front_count=count,min_depth_gap_m=round(min(e["gap"] for e in clean),3) if clean else None,
                            max_depth_gap_m=round(max(e["gap"] for e in clean),3) if clean else None,
                            foreground_classes_by_ray=cats)
            raw[name]=dict(points=[p.tolist() for p in positions],validated=sorted(ok),evidence=evidence)
        save(HERE/"private/center_rays.json",raw)
        totals["resolution"]=[1280,1280];totals["occlusion_at_step274"]=occlusion
        save(HERE/"full_resolution.json",totals)
        print(occlusion,flush=True)
    finally:env.close()

if __name__=="__main__":
    os.umask(0o077)
    run()
