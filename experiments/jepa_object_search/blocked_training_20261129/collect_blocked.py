"""Branch from a measured low obstacle or physical collision in train/calibration houses."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / p) for p in ("new_view_20261129", "low_memory_20261129",
                "layout_map_bridge_20261129", "layout_detour_20261129")]
from layout_paths import axes, path, turns
from layout_memory import LayoutMap, DX, DZ
from low_memory import LowMap
from sample_views import simulator, inventory, camera, ASSETS, SOURCE_H, ACTION


def proposals(anchor, rng):
    pool = []
    for heading in (-4, -3, -2, -1, 1, 2, 3, 4):
        for first in (1, 2, 3, 4):
            for bend, second in ((0, 0), (-2, 2), (2, 2), (-3, 3), (3, 3)):
                plan = turns(heading) + (1,)*first + turns(bend) + (1,)*second
                x, z = path(plan)[-1]
                facing = round(math.atan2(x-anchor[0], anchor[2]-z) / (math.pi/6))
                pool.append(plan+turns(facing-heading-bend))
    return [pool[i] for i in rng.choice(len(pool), 24, replace=False)]


def collect(split, house):
    source = ROOT/"new_view_20261129/private_render"/f"{split}_{house}"
    parents = json.loads((ROOT/"layout_detour_20261129/private_render"/f"{split}_{house}"/"labels.json").read_text())
    out = HERE/"private_branches"/f"{split}_{house}"
    out.mkdir(parents=True, exist_ok=True)
    if (out/"done.json").is_file():
        return
    sim = simulator(house)
    agent = sim.get_agent(0)
    rows = []
    try:
        inventory(sim, ASSETS)
        for i in range(12):
            originals = [r for r in parents if r["idx"]==i and not r["reached"]]
            if not originals:
                continue
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"blocked-v1/{house}/{i}".encode()).digest()[:4],"big"))
            route = originals[rng.integers(len(originals))]["plan"]
            with np.load(source/f"{i}_sensor.npz") as d:
                start, yaw, oid, box = d["position"], float(d["yaw"]), int(d["oid"]), d["box"]
                initial_depth, left_depth = d["depth"].squeeze(), d["left_depth"].squeeze()
            l,t,r,b = map(int, box)
            u,v = (l+r)/2,(t+b)/2
            patch = initial_depth[max(0,int(v)-2):int(v)+3,max(0,int(u)-2):int(u)+3]
            depth = float(np.median(patch[np.isfinite(patch)&(patch>.05)]))
            if not np.isfinite(depth):
                continue
            target = np.array([(u-96)*depth/96, (96-v)*depth/96, depth])
            boxinfo = np.array([u/192,v/192,(r-l)/192,(b-t)/192,min(depth,10)])
            obs = camera(sim,start,yaw,SOURCE_H,0)
            history = [dict(x=0,z=0,yaw=math.pi/6,depth=left_depth)]
            low = LowMap()

            def packet(obs):
                st = agent.get_state()
                delta = st.position-start
                h = 2*math.atan2(st.rotation.y,st.rotation.w)-yaw
                x,z = math.cos(yaw)*delta[0]-math.sin(yaw)*delta[2],-math.sin(yaw)*delta[0]-math.cos(yaw)*delta[2]
                return dict(x=x,z=z,yaw=math.atan2(math.sin(h),math.cos(h)),depth=obs["depth"].squeeze().copy())

            hit = False
            reason = None
            for a in route:
                f = packet(obs)
                history.append(f)
                xyz = (f["x"],f["z"],f["yaw"])
                low.observe(f["depth"], xyz)
                if a==1 and low.sweep(*xyz)["state"]=="blocked":
                    reason="low_obstacle"
                    break
                prev = agent.state.position.copy()
                bump = agent.act(ACTION[a])
                obs = sim.get_sensor_observations()
                if a==1 and (bump or np.linalg.norm((agent.state.position-prev)[[0,2]])<.23):
                    hit = True
                    reason="contact"
                    break
            if reason is None:
                continue
            current = packet(obs)
            current["bump"] = hit
            history.append(current)
            pos = np.array([current["x"],current["z"]])
            theta = current["yaw"]
            loc = (target[[0,2]]-pos)@axes(theta).T
            anchor = np.array([loc[0],target[1],loc[1]])
            layout = LayoutMap.from_depth_history(history,episode=house)
            low.observe(current["depth"],(*pos,theta))
            padded=np.pad(low.query(layout.cx+DX,layout.cz+DZ)==2,1)
            layout.cells[np.logical_or.reduce([padded[y:y+len(DX),x:x+len(DX)] for y in range(3) for x in range(3)])]=2
            np.savez_compressed(out/f"{i}_map.npz",xy=pos,yaw=theta,anchor=anchor,box=boxinfo,cells=layout.cells)
            Image.fromarray(obs["rgb"][...,:3]).save(out/f"{i}_current.jpg",quality=92)
            stopped = agent.get_state()
            for j, plan in enumerate(proposals(anchor, rng)):
                agent.set_state(stopped, reset_sensors=False, infer_sensor_states=False)
                reached=True
                for a in plan:
                    last=agent.state.position.copy()
                    bump=agent.act(ACTION[a])
                    if a==1 and (bump or np.linalg.norm((agent.state.position-last)[[0,2]])<.23):
                        reached=False
                        break
                px=0
                if reached:
                    obs=sim.get_sensor_observations()
                    px=int((obs["ids"]==oid).sum())
                    Image.fromarray(obs["rgb"][...,:3]).save(out/f"{i}_{j}.jpg",quality=92)
                rows.append(dict(group=i,route=j,trigger=reason,plan=plan,reached=reached,pixels=px))
        (out/"done.json").write_text(json.dumps(rows))
        print(split,house,len(rows),flush=True)
    finally:
        sim.close()


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument("index",type=int)
    parser.add_argument("workers",type=int)
    args=parser.parse_args()
    sets=json.loads((ROOT/"new_view_20261129/view_design.json").read_text())["cohorts"]
    jobs=[(s,h) for s in ("train","val") for h in sets[s]]
    for s,h in jobs[args.index::args.workers]:
        collect(s,h)
