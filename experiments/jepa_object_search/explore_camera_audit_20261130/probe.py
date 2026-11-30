"""Offline line-of-sight diagnosis using surface samples observed in a positive control."""
import csv
import json
import math
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import quaternion

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "most_remaining_20261130"))
from geometry import (PANEL, read, run_eval, read_write, OmegaConf, _reset_environment,
                      HabitatSimSemanticSensorConfig, _snap_position)

SIZE = 320


def aim(origin, target):
    forward = target - origin
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 1., 0.])
    right /= np.linalg.norm(right)
    return np.column_stack([right, np.cross(right, forward), -forward])


def main():
    row, = [r for r in read(PANEL)["rows"] if r["ordinal"] == 14]
    doc = read(Path(read(Path(row["ref"]))["result"]))
    args = doc["manifest"]["arguments"]
    group = Path(args["dataset_dir"]) / row["scene"]
    data = run_eval.load_custom_dataset(*(str(group / (k + ".json")) for k in ("episodes","queries","goals")),
                                        goal_type=args["goal_type"])
    item, = [x for x in data if x.episode_id == row["episode_id"]]
    data.episodes = [item]
    scene_root = Path(args["scene_root"])
    cfg = run_eval.load_habitat_config(args["config"])
    run_eval.configure_hm3d_scene_root(cfg, scene_root)
    run_eval.attach_resolved_scene_paths(data, scene_root)
    sim_cfg = cfg.habitat.simulator
    sensors = sim_cfg.agents.main_agent.sim_sensors
    with read_write(sim_cfg):
        sem = OmegaConf.structured(HabitatSimSemanticSensorConfig)
        for name in ("hfov", "position", "orientation"):
            sem[name] = sensors.rgb[name]
        sem.width = sem.height = SIZE
        sensors["semantic"] = sem
        for name in ("rgb", "depth"):
            sensors[name].width = sensors[name].height = SIZE
        sim_cfg.scene = item.scene_id
        sim_cfg.habitat_sim_v0.gpu_device_id = -1
    focal = .5 * SIZE / math.tan(math.radians(float(sensors.rgb.hfov)/2))
    trajectory = read(ROOT / "most_remaining_20261130/private/14/details.json")
    label_path, = scene_root.glob("*" + row["scene"] + "/*.semantic.txt")
    with label_path.open() as f:
        next(f)
        names = {int(k):name for k, _, name, *unused in csv.reader(f)}
    env = run_eval.Env(cfg)
    try:
        _reset_environment(env,item,data)
        sim = env.sim
        agent = sim.get_agent(0)
        offset = np.asarray(sensors.rgb.position)
        def render(ground, rot):
            state = agent.get_state()
            state.position = ground
            for sensor in state.sensor_states.values():
                sensor.position = np.array(ground) + offset
                sensor.rotation = quaternion.from_rotation_matrix(rot)
            agent.set_state(state, reset_sensors=False, infer_sensor_states=False)
            obs = sim.get_sensor_observations()
            return np.asarray(obs["semantic"]).squeeze(), np.asarray(obs["depth"]).squeeze()

        output = []
        for key, info in sorted(trajectory["objects"].items(),key=lambda it:it[1]["closest"]):
            if info["credit"]:
                continue
            oid = int(key)
            goal = read(group / "goals.json")["goals"][row["scene"] + "_" + key]
            target = np.array(goal["position"], dtype=float)
            vps = [np.array(_snap_position(sim.pathfinder, p) or p) for p in item.view_points[oid]]
            t = info["step_closest"]
            ground = np.asarray(trajectory["frames"][t]["p"])
            # Multiple probes initialize reconstruction of real pixels on the painting.
            # Choose only positive-control frames. All task labels stay on the diagnostic side.
            candidates = sorted(vps, key=lambda p: np.linalg.norm(p-ground))
            positive = None
            for p in candidates:
                rot = aim(p + offset, target)
                mask, depth = render(p, rot)
                pixels = np.argwhere((mask == oid) & (depth > 0) & np.isfinite(depth))
                if len(pixels) and (positive is None or len(pixels)>len(positive[0])):
                    positive = (pixels, depth.copy(), p, rot)
                if len(pixels)>=1000:
                    break
            if positive is None:
                output.append(dict(step=t,control_pixels=0,reason="no_positive_control"));continue
            pixels, depths, source, axes = positive
            # Spatially dispersed interior points reduce sensitivity to target boundaries.
            mask = np.zeros((SIZE,SIZE),bool);mask[tuple(pixels.T)] = True
            inner = mask.copy()
            for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)):
                inner &= np.roll(mask,(dr,dc),(0,1))
            interior = np.argwhere(inner)
            if len(interior)<12: interior = pixels
            selected = interior[np.linspace(0,len(interior)-1,min(64,len(interior)), dtype=int)]
            yy,xx = selected.T
            rays = np.column_stack([(xx+.5-SIZE/2)/focal, -(yy+.5-SIZE/2)/focal, -np.ones(len(xx))])
            pts = source + offset + (rays * depths[yy,xx,None]) @ axes.T
            center_error = np.linalg.norm(np.median(pts,axis=0) - target)
            def measure(pos, axes):
                seg, dep = render(pos, axes)
                plane = (pts-pos-offset) @ axes
                z = -plane[:,2]
                projected = np.divide(plane[:,:2], z[:,None],out=np.zeros((len(z),2)),where=z[:,None]!=0)
                uv = np.floor(SIZE/2+projected * [focal,-focal]).astype(int)
                inside = (z>0) & (uv>=0).all(axis=1) & (uv<SIZE).all(axis=1)
                u,v = uv[inside].T
                depths_actual=dep[v,u]
                front=(seg[v,u]!=oid) & (depths_actual>0) & (depths_actual < z[inside]-.12)
                known=Counter(names.get(int(x),"unlabeled") for x in seg[v,u][front])
                return dict(visible_target_pixels=int((seg==oid).sum()),inside=int(inside.sum()),
                            stopped_in_front=int(front.sum()),front_surfaces=dict(known),
                            median_depth_gap_m=round(float(np.median(z[inside][front]-depths_actual[front])),3) if front.any() else None)
            control=measure(source,axes)
            assert control["inside"]==len(pts) and control["stopped_in_front"]==0
            origin=ground+offset
            real_rot=quaternion.as_rotation_matrix(np.quaternion(*trajectory["frames"][t]["rot"]))
            actual=measure(ground,real_rot)
            assert actual["visible_target_pixels"]==trajectory["frames"][t]["pixels"][key]
            directed=measure(ground,aim(origin,np.median(pts,axis=0)))
            positions = {}
            for frame in trajectory["frames"]:
                key_pos = tuple(np.round(frame["p"], 5))
                positions.setdefault(key_pos, (frame["p"],frame["t"]))
            cover = Counter()
            surfaces = Counter()
            best_pixels = 0
            best_step = None
            for position, first_step in positions.values():
                p = np.asarray(position)
                facing = aim(p+offset, np.median(pts,axis=0))
                result = measure(p,facing)
                if result["visible_target_pixels"] > best_pixels:
                    best_pixels = result["visible_target_pixels"]
                    best_step = first_step
                if result["visible_target_pixels"]:
                    cover["any_target_pixels"] += 1
                elif result["inside"]==len(pts) and result["stopped_in_front"] == len(pts):
                    cover["all_sampled_rays_occluded"] += 1
                    surfaces.update(result["front_surfaces"])
                else:
                    cover["no_pixels_inconclusive_depth"] += 1
            output.append(dict(step=t,nearest_viewpoint_m=info["closest"],control_pixels=len(pixels),
                               surface_samples=len(pts),center_error_m=round(center_error,3),
                               original_heading=actual,aimed_at_surface=directed,
                               all_trajectory_positions=dict(count=len(positions),locations=dict(cover),
                                    max_target_pixels=best_pixels,first_step_of_best=best_step,
                                    pooled_occluding_rays=dict(surfaces))))
        (HERE/"line_of_sight.json").write_text(json.dumps(output,indent=2)+"\n")
        print(output,flush=True)
    finally:env.close()


if __name__=="__main__":
    main()
