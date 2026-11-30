"""Collect private counterfactual obstacle-side walks. Inputs never include target IDs or rendered futures."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/n) for n in ("new_view_20261129","joint_pose_20261129","low_memory_20261129","layout_map_bridge_20261129","layout_detour_20261129")]
from sample_views import simulator,inventory,camera,ASSETS,SOURCE_H,ACTION
from sample_views import sources,write_rgb
from layout_memory import LayoutMap
from layout_paths import turns,axes

def bank():
    rows=[]
    def add(kind,seq):
        if seq and seq not in [p for _,p in rows]:rows.append((kind,seq))
    for h in (1,-1,3,-3,6):add("turn",turns(h))
    for h in (0,-1,1,-2,2,-3,3):
        for n in (3,7):
            add("straight",turns(h)+(1,)*n)
    for sign in (1,-1):
        for h,b in ((2,2),(3,3),(3,2),(1,2)):
            for n,m in ((3,3),(4,6),(7,5)):
                first=sign*h;bend=-sign*b
                p=turns(first)+(1,)*n+turns(bend)+(1,)*m
                add("bend",p);add("bend",p+turns(-sign*2))
        for n,m in ((3,3),(5,4)):
            add("two_bends",turns(sign*3)+(1,)*n+turns(-sign*3)+(1,)*m+turns(-sign*2)+(1,)*3)
    assert 45<len(rows)<80 and max(len(p) for _,p in rows)<=28
    return rows


def at(ag,origin,start_yaw):
    p=ag.state.position-origin
    theta=2*math.atan2(ag.state.rotation.y,ag.state.rotation.w)-start_yaw
    h=np.array([p[0],-p[2]])@axes(start_yaw).T
    return float(h[0]),float(h[1]),math.atan2(math.sin(theta),math.cos(theta))


def surface(depth,state):
    # World-fixed voxels at the height of furniture/walls; require multiple rays on a patch.
    x,z,yaw=state
    v,u=np.mgrid[8:184:5,8:184:5];dep=depth[v,u]
    elev=SOURCE_H+(95.5-v)*dep/96.
    keep=np.isfinite(dep)&(dep>.12)&(dep<4)&(elev>.25)&(elev<2.5)
    points=np.column_stack(((u[keep]-95.5)*dep[keep]/96.,dep[keep]))@axes(yaw)+[x,z]
    xyz=np.column_stack((points[:,0],elev[keep],points[:,1]))
    q=np.floor(xyz/.25).astype(np.int64)+1024
    key=q[:,0]*4194304+q[:,1]*2048+q[:,2]
    keys,counts=np.unique(key,return_counts=True)
    return set(keys[counts>=2].tolist())


def dilate(points):
    a=np.array(sorted(points),np.int64)
    return set((a[:,None]+np.array([dx*4194304+dy*2048+dz for dx in (-1,0,1) for dy in (-1,0,1) for dz in (-1,0,1)])).ravel().tolist())


def collect(split,house,limit):
    out=HERE/"private_data"/(split+"_"+house)
    out.mkdir(parents=True,exist_ok=True)
    if (out/"index.json").exists():return
    source_dir=("private_render_blind60" if split=="blind" else "private_render")
    folder=ROOT/"new_view_20261129"/source_dir/(split+"_"+house)
    sim=simulator(house);ag=sim.get_agent(0);plans=bank();results=[]
    try:
        items=inventory(sim,ASSETS)
        if split=="extra":
            folder=out/"sources";folder.mkdir(exist_ok=True)
            seed=int(hashlib.sha256(("extra_occlusion35:"+house).encode()).hexdigest()[:8],16)
            sim.seed(seed%2**31);sim.pathfinder.seed(seed%2**31)
            starts=sources(sim,items,np.random.default_rng(seed),limit)
            for n,(_,oid,pos,heading,cue) in enumerate(starts):
                ob=camera(sim,pos,heading,SOURCE_H,0);bb=cue[0];l,t,r,b=bb
                np.savez_compressed(folder/f"{n}_sensor.npz",position=pos,yaw=heading,oid=oid,box=bb,depth=ob["depth"].squeeze())
                write_rgb(ob["rgb"][t:b,l:r],folder/f"{n}_crop.jpg")
        def packet(origin,yaw,oid):
            obs=sim.get_sensor_observations()
            depth=obs["depth"].squeeze()
            x,z,h=at(ag,origin,yaw)
            return dict(depth=depth,x=x,z=z,yaw=h),int((obs["ids"]==oid).sum()),obs["rgb"][...,:3]
        def save_image(im,p):Image.fromarray(im).save(out/p,quality=91)
        for i in range(limit):
            f=folder/f"{i}_sensor.npz"
            if not f.exists():continue
            with np.load(f) as d:
                origin=d["position"];yaw=float(d["yaw"]);oid=int(d["oid"]);box=d["box"];source_depth=d["depth"].squeeze()
            l,t,r,b=map(int,box);u=(l+r)/2;v=(t+b)/2
            dp=source_depth[int(v)-2:int(v)+3,int(u)-2:int(u)+3]
            valid=dp[np.isfinite(dp)&(dp>.05)]
            if not len(valid):continue
            dz=float(np.median(valid))
            anchor0=np.array([(u-96)*dz/96,(96-v)*dz/96,dz])
            ibox=np.array([u/192,v/192,(r-l)/192,(b-t)/192,min(10.,dz)])
            initial=camera(sim,origin,yaw,SOURCE_H,0);start=ag.get_state()
            salt="extra" if split=="extra" else "v2"
            rng=np.random.default_rng(int(hashlib.sha256(f"occlusion/{salt}/{house}/{i}".encode()).hexdigest()[:8],16))
            options=[]
            for h in (-4,4,-3,3,-2,2,5,-5):
                for n in (4,7,11):
                    options.append(turns(h)+(1,)*n+turns(int(rng.choice((-2,2))))+(1,)*int(rng.choice((2,4))))
            choices=rng.permutation(len(options))
            fallback=None;selected=None
            for k in choices:
                ag.set_state(start,reset_sensors=False,infer_sensor_states=False)
                history=[dict(x=0.,z=0.,yaw=0.,depth=source_depth)]
                for act in options[k]:
                    last=ag.state.position.copy();bumped=ag.act(ACTION[act])
                    obs=sim.get_sensor_observations()
                    px,pz,th=at(ag,origin,yaw)
                    history.append(dict(x=px,z=pz,yaw=th,depth=obs["depth"].squeeze()))
                    if act==1 and (bumped or np.linalg.norm((ag.state.position-last)[[0,2]])<.23):break
                if np.hypot(px,pz)<.65:continue
                # Face the last measured anchor, using only previous rectangular crop depth and odometry.
                vec=anchor0[[0,2]]-[px,pz]
                aim=math.atan2(-vec[0],vec[1])
                for a in turns(round((aim-th)/(math.pi/6))):
                    ag.act(ACTION[a])
                    obs=sim.get_sensor_observations()
                    px,pz,th=at(ag,origin,yaw)
                    history.append(dict(x=px,z=pz,yaw=th,depth=obs["depth"].squeeze()))
                cur,initial_px,rgb=packet(origin,yaw,oid)
                if initial_px>=10:continue
                state=ag.get_state();pan=set();scan_max=0
                for _ in range(12):
                    obs=sim.get_sensor_observations();pan|=surface(obs["depth"].squeeze(),at(ag,origin,yaw))
                    scan_max=max(scan_max,int((obs["ids"]==oid).sum()))
                    ag.act(ACTION[2])
                ag.set_state(state,reset_sensors=False,infer_sensor_states=False)
                x=(state,history,initial_px,scan_max,pan,rgb.copy())
                if scan_max<10:selected=x;break
                if fallback is None:fallback=x
            if selected is None:selected=fallback
            if selected is None:continue
            state,history,initial_px,pan_max,pan,rgb=selected
            ag.set_state(state,reset_sensors=False,infer_sensor_states=False)
            px,pz,th=at(ag,origin,yaw);xy=np.array([px,pz]);vec=(anchor0[[0,2]]-xy)@axes(th).T
            anchor=np.array([vec[0],anchor0[1],vec[1]])
            layout=LayoutMap.from_depth_history(history,episode=house)
            np.savez_compressed(out/f"{i}_map.npz",cells=layout.cells,xy=xy,yaw=th,anchor=anchor,box=ibox)
            # Truth-only reward references all historically observed surfaces AND the 360° panorama.
            # The panorama is never sent to a model, used by the map, or used to generate candidates.
            for f0 in history:pan|=surface(f0["depth"],(f0["x"],f0["z"],f0["yaw"]))
            already=dilate(pan)
            save_image(rgb,f"{i}_current.jpg")
            samples=[];cache={(): (state,True,0,0,0,0,initial_px,None,0)}
            # Identical route prefixes get executed once; subsequent children restore the exact physical snapshot.
            def branch(actions):
                if actions in cache:return cache[actions]
                before,possible,t,first,clear,novel,maxpx,_,gain=branch(actions[:-1])
                if not possible:
                    cache[actions]=(before,False,t,first,clear,novel,maxpx,None,gain);return cache[actions]
                ag.set_state(before,reset_sensors=False,infer_sensor_states=False)
                old=ag.state.position.copy();a=actions[-1];bump=ag.act(ACTION[a])
                possible=not(a==1 and (bump or np.linalg.norm((ag.state.position-old)[[0,2]])<.23))
                obs=sim.get_sensor_observations();pix=int((obs["ids"]==oid).sum())
                x,z,h=at(ag,origin,yaw);t+=1
                fresh=len(surface(obs["depth"].squeeze(),(x,z,h))-already) if np.hypot(x-px,z-pz)>=.49 else 0
                cache[actions]=(ag.get_state(),possible,t,first or (t if pix>=10 else 0),
                    clear or (t if pix>=369 else 0),novel or (t if fresh>=12 else 0),max(maxpx,pix),None,max(fresh,gain))
                return cache[actions]
            snapshots={}
            for j,(kind,plan) in enumerate(plans):
                end,reached,cost,first,clear,novel,peak,_,gain=branch(plan)
                ag.set_state(end,reset_sensors=False,infer_sensor_states=False)
                key=(tuple(np.round(end.position,4)),tuple(np.round(end.rotation.components,4)))
                if key not in snapshots:
                    obs=sim.get_sensor_observations();fname=f"{i}_{j}.jpg";save_image(obs["rgb"][...,:3],fname);snapshots[key]=fname
                samples.append(dict(kind=kind,actions=plan,cost=cost,reached=reached,
                    first=first,clear=clear,novel=novel,peak_pixels=peak,surface_gain=gain,future=snapshots[key]))
            results.append(dict(group=i,initial_px=initial_px,pan_max=pan_max,anchor=anchor.tolist(),box=ibox.tolist(),rows=samples))
        tmp=out/"index.partial";tmp.write_text(json.dumps(results));tmp.replace(out/"index.json")
        print(split,house,len(results),sum(g["pan_max"]==0 for g in results),flush=True)
    finally:sim.close()


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser();p.add_argument("index",type=int);p.add_argument("workers",type=int);p.add_argument("--extra",action="store_true");a=p.parse_args()
    sets=json.loads((ROOT/"new_view_20261129/view_design.json").read_text())["cohorts"]
    jobs=([("extra",h) for h in sets["train"]] if a.extra else [(split,h) for split in ("train","blind") for h in sets[split]])
    for split,h in jobs[a.index::a.workers]:collect(split,h,{"train":24,"blind":36,"extra":40}[split])
