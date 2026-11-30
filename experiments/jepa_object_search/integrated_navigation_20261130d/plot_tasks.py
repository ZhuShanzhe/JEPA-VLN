"""Draw private paired trajectories on the HM3D navigation mesh after scoring."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PILOTS = ROOT / "mapping_runtime/pilots"
sys.path.insert(0, str(ROOT / "opening_memory_20261130c"))
from controls import scenario


def load_run(receipt):
    record = json.loads(receipt.read_bytes())
    data = Path(record["result"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == record["result_sha256"]
    doc = json.loads(data)
    ep, = doc["episodes"]
    assert ep["episode_id"] == record["episode_id"] and not ep["timed_out"]
    assert len(ep["paper"]["steps"]) == ep["steps_taken"]
    return doc


def make_map(row, suite, target):
    name = row["episode_id"] + ".json"
    sources = [Path(row["ref"]), PILOTS / "most_live_revisit_20261129/comparison/accepted/second" / name,
               suite / "comparison/accepted/second" / name]
    docs = [load_run(path) for path in sources]
    env, item, _, _ = scenario(row, docs[0])
    try:
        pos = env.sim.get_agent_state().position
        pathfinder = env.sim.pathfinder
        lower, _ = pathfinder.get_bounds()
        res = .05
        mesh = pathfinder.get_topdown_view(res, float(pos[1]))
    finally:
        env.close()
    floor_views = []
    for i in sorted(item.target_object_ids):
        views = np.array([v for v in item.view_points.get(i, []) if abs(v[1] - pos[1]) < .7])
        if len(views):
            floor_views.append((i, views[:, [0, 2]]))
    private = []
    for d in docs:
        ep = d["episodes"][0]
        steps = ep["paper"]["steps"]
        path = np.array([s["position_before"] for s in steps])
        assert np.linalg.norm(path[0]-pos) < .01
        on_slice = abs(path[:, 1]-pos[1]) <= .4
        gx = np.floor((path[:, 0] - lower[0]) / res).astype(int)
        gz = np.floor((path[:, 2] - lower[2]) / res).astype(int)
        assert np.mean(mesh[gz[on_slice], gx[on_slice]]) > .89, "Track does not align with navigation mesh"
        private.append((ep, path[:, [0, 2]], on_slice))
    extent = (lower[0], lower[0]+mesh.shape[1]*res, lower[2], lower[2]+mesh.shape[0]*res)
    points = np.concatenate([p for _,p,_ in private]+[v for _,v in floor_views])
    xmin,zmin = points.min(axis=0)-.9
    xmax,zmax = points.max(axis=0)+.9
    fig, axes = plt.subplots(1,3,figsize=(13.5,5.5))
    has_other_heights = any(not mask.all() for _,_,mask in private)
    for ax, (ep, path, on_slice), title in zip(axes,private,["Original MOST-Nav","Previous system","New system"]):
        ax.imshow(mesh,origin="lower",extent=extent,interpolation="nearest",cmap=ListedColormap(["#e1e3e6","white"]),vmin=0,vmax=1)
        for ident, views in floor_views:
            color="#068562" if ident in ep["reached_targets"] else "#ba4351"
            ax.scatter(*views.T,s=8,c=color,alpha=.66,lw=0,zorder=2)
        for i in range(1,len(path)):
            visible = on_slice[i-1] and on_slice[i]
            ax.plot(*path[i-1:i+1].T,c="#2d4b94" if visible else "#ad5c18",lw=1.5,zorder=3)
        ax.scatter(*path[0],s=55,c="#e5aa25",edgecolors="#493c27",marker="s",zorder=4)
        ax.scatter(*path[-1],s=50,c="#222222",marker="x",zorder=5)
        ax.set(xlim=(xmin,xmax),ylim=(zmin,zmax),aspect="equal",xlabel="x (m)")
        ax.set_title(f"{title}\n{len(ep['reached_targets'])}/{ep['required_target_count']} distinct targets, {len(path)} steps",fontsize=11)
    axes[0].set_ylabel("z (m)")
    legend=[Line2D([],[],marker=m,color=c,lw=w,label=l,linestyle="-" if w else "None") for m,c,w,l in
            [("s","#e5aa25",0,"Start"),("x","#222222",0,"End"),("","#2d4b94",1.5,"Executed trajectory"),
             ("o","#068562",0,"Viewpoints of credited instances"),("o","#ba4351",0,"Viewpoints of other eligible instances")]]
    if has_other_heights:
        legend.append(Line2D([],[],color="#ad5c18",label="Track at a different height"))
    fig.legend(handles=legend,loc="lower center",ncol=3,fontsize=9)
    fig.suptitle(f"{target} search | Initial floor map, same start and 300-step limit",fontsize=14)
    fig.tight_layout(rect=(0,.09,1,.95))
    fig.savefig(HERE / f"{target.lower()}_paired.png",dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("ordinal",type=int,choices=[1,21])
    args = parser.parse_args()
    cases = json.loads((PILOTS / "jepa_round1_five_20261120/panel.json").read_bytes())["rows"]
    case = next(r for r in cases if r["ordinal"] == args.ordinal)
    make_map(case,PILOTS / "opening_verify_first2_20261130c",{1:"Clock",21:"Mirror"}[args.ordinal])
