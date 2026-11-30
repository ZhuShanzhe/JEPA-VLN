"""Check connected navmesh components only for missing geodesics in the stopped prefix."""
import os
from pathlib import Path
from geometry import HERE,PANEL,read,save,run_eval,read_write,_reset_environment,_snap_position


def main():
    assert os.environ["LIBGL_ALWAYS_SOFTWARE"]=="1"
    q,=[q for q in read(PANEL)["rows"] if q["ordinal"]==39]
    doc=read(Path(read(Path(q["ref"]))["result"]))
    ds=doc["manifest"]["arguments"]
    group=Path(ds["dataset_dir"])/q["scene"]
    data=run_eval.load_custom_dataset(*(str(group/(k+".json")) for k in ("episodes","queries","goals")),goal_type="description")
    item,=[x for x in data if x.episode_id==q["episode_id"]]
    data.episodes=[item]
    scene=Path(ds["scene_root"])
    cfg=run_eval.load_habitat_config(ds["config"])
    run_eval.configure_hm3d_scene_root(cfg,scene);run_eval.attach_resolved_scene_paths(data,scene)
    with read_write(cfg.habitat.simulator):
        cfg.habitat.simulator.scene=item.scene_id
        cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=-1
    env=run_eval.Env(cfg)
    inspected=[]
    try:
        _reset_environment(env,item,data)
        pf=env.sim.pathfinder
        pdata=read(HERE/"private/39/details.json")
        def island(v):
            snapped=_snap_position(pf,v)
            assert snapped is not None
            return pf.get_island(snapped)
        visited={island(r["p"]) for r in pdata["frames"]}
        assert len(visited)==1
        for oid,vs in item.view_points.items():
            info=pdata["objects"][str(oid)]
            labels={island(v) for v in vs}
            same=bool(visited&labels)
            assert same==(info["closest"] is not None)
            inspected.append(dict(viewpoints=len(vs),shares_island=same,
                                  num_viewpoint_islands=len(labels),trajectory_has_geodesic=info["closest"] is not None))
    finally:env.close()
    excluded=[r for r in inspected if not r["shares_island"]]
    out=dict(available_targets=len(inspected),required=q["quota"],trajectory_islands=len(visited),
             target_has_viewpoint_on_start_island=len(inspected)-len(excluded),
             targets_with_all_viewpoints_on_different_island=len(excluded),
             off_island_viewpoint_counts=[r["viewpoints"] for r in excluded])
    save(HERE/"lamp_islands.json",out)
    print(out)


if __name__=="__main__":main()
