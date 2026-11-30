"""Replay physical target-verification viewpoints. All target IDs stay on the teacher side."""
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / name) for name in ("new_view_20261129", "layout_detour_20261129", "layout_map_bridge_20261129")]
from sample_views import ACTION, ASSETS, SOURCE_H, camera, cue_inputs, inventory, simulator
from layout_memory import LayoutMap
from layout_paths import path, turns


def bank(anchor):
    plans = {}
    for offset in (-2, -1, 1, 2):
        plans[turns(offset)] = "turn"
    for heading in (0, -1, 1, -2, 2):
        for length in (3, 7, 11):
            for bend in ((0,) if length == 3 else (0, -2 if heading > 0 else 2)):
                m = length // 2
                stem = turns(heading) + (1,) * m + turns(bend) + (1,) * (length-m)
                x, z = path(stem)[-1]
                face = round(math.atan2(x-anchor[0], anchor[2]-z) / (math.pi/6))
                for offset in (-1, 0, 1):
                    p = stem + turns(face + offset - heading - bend)
                    if len(p) <= 24:
                        plans[p] = "bend" if bend else "straight"
    return plans


def render_teachers(obs, oid, related, prefix):
    rgb = obs["rgb"][..., :3]
    ids = obs["ids"]
    mask = ids == oid
    y, x = np.nonzero(mask)
    n = len(x)
    confusing = max((int(np.count_nonzero(ids == j)) for j in related if j != oid), default=0)
    depths = obs["depth"].squeeze()[mask]
    depths = depths[np.isfinite(depths) & (depths > .05)]
    distance = float(np.median(depths)) if len(depths) else None
    if n >= 10:
        x0, y0, x1, y1 = x.min(), y.min(), x.max()+1, y.max()+1
        # Local evidence uses the specified instance only. Even overlapping lookalikes are excluded.
        crop = rgb[y0:y1, x0:x1].copy()
        crop[~mask[y0:y1, x0:x1]] = 127
        Image.fromarray(crop).save(str(prefix)+"_target.jpg", quality=91)
        w, h = x1-x0, y1-y0
        sx, sy = max(12, w), max(12, h)
        xx, yy, xr, yb = max(0, x0-sx), max(0, y0-sy), min(ids.shape[1], x1+sx), min(ids.shape[0], y1+sy)
        ctx = rgb[yy:yb, xx:xr].copy()
        ctx[mask[yy:yb, xx:xr]] = 127
        Image.fromarray(ctx).save(str(prefix)+"_context.jpg", quality=91)
    return dict(pixels=n, other_pixels=confusing, depth=distance, teacher=prefix.name if n >= 10 else "")


def collect(split, house):
    source = ROOT/"new_view_20261129"/("private_render_blind60" if split == "blind" else "private_render")/(split+"_"+house)
    out = HERE/"private_data"/(split+"_"+house)
    out.mkdir(parents=True, exist_ok=True)
    if (out/"index.json").exists():
        return
    sim = simulator(house)
    groups = []
    try:
        inv = inventory(sim, ASSETS)
        related = {sid: [j[0] for j in objects] for objects in inv.values() for sid, _, _ in objects}
        ag = sim.get_agent(0)
        for f in sorted(source.glob("*_sensor.npz"), key=lambda a:int(a.name.split("_")[0])):
            i = int(f.name.split("_")[0])
            with np.load(f) as d:
                pos, yaw, oid, left, box = d["position"], float(d["yaw"]), int(d["oid"]), d["left_depth"], d["box"]
            obs = camera(sim, pos, yaw, SOURCE_H, 0.)
            identity = obs["ids"] == oid
            px = int(identity.sum())
            if not 38 <= px <= 368:  # preregistered initially unresolved source, future outcomes unused
                continue
            obs_depth = obs["depth"].squeeze()
            # Use stored rectangles only for inputs. Surprise changes in the seeding renderer abort.
            box_mask = np.zeros_like(identity)
            l,t,r,b = map(int, box)
            box_mask[t:b,l:r] = True
            bb, anchor, ibox = cue_inputs(box_mask, obs_depth)
            assert np.array_equal(bb, box)
            history = [dict(x=0., z=0., yaw=float(np.pi/6), depth=left), dict(x=0., z=0., yaw=0., depth=obs_depth)]
            patch = LayoutMap.from_depth_history(history, episode=house)
            np.savez_compressed(out/f"{i}_map.npz", cells=patch.cells, anchor=anchor, box=ibox)
            start = ag.get_state()
            cache = {(): (start, True, 0)}
            def walk(p):
                if p not in cache:
                    before, ok, cost = walk(p[:-1])
                    if ok:
                        ag.set_state(before, reset_sensors=False, infer_sensor_states=False)
                        prev = ag.state.position.copy()
                        contact = ag.act(ACTION[p[-1]])
                        ok = not (p[-1] == 1 and (contact or np.linalg.norm((ag.state.position-prev)[[0,2]]) < .23))
                        before, cost = ag.get_state(), cost+1
                    cache[p] = before, ok, cost
                return cache[p]
            view_cache, rows = {}, []
            for j, (plan, kind) in enumerate(bank(anchor).items()):
                st, reach, cost = walk(plan)
                result = dict(pixels=0, other_pixels=0, depth=None, teacher="")
                if reach:
                    key = (tuple(np.round(st.position, 4)), tuple(np.round(st.rotation.components, 4)))
                    if key not in view_cache:
                        ag.set_state(st, reset_sensors=False, infer_sensor_states=False)
                        view_cache[key] = render_teachers(sim.get_sensor_observations(), oid, related[oid], out/f"{i}_{j}")
                    result = view_cache[key]
                rows.append(dict(actions=plan, kind=kind, reach=reach, cost=cost, **result))
            groups.append(dict(i=i, start_pixels=px, oid=oid, rows=rows))
    finally:
        sim.close()
    tmp = out/"index.partial"
    tmp.write_text(json.dumps(groups))
    tmp.replace(out/"index.json")
    print(split, house, len(groups), sum(len(g["rows"]) for g in groups), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    d = json.loads((ROOT/"new_view_20261129/view_design.json").read_text())["cohorts"]
    assert set(d["train"]).isdisjoint(d["blind"])
    jobs=[(split,h) for split in ("train","blind") for h in d[split]]
    for job in jobs[int(sys.argv[1])::int(sys.argv[2])]:
        collect(*job)
