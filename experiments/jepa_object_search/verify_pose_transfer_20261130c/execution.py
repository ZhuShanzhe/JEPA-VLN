"""Apply the review-action cap and native-style close-ground checks while moving in Habitat."""
from collections import Counter
import json
import sys
from pathlib import Path
import numpy as np
import habitat_sim as hs
from habitat_sim.utils.common import quat_from_angle_axis
from collect import simulator, radius, HERE, ROOT
sys.path.insert(0,str(ROOT/"low_memory_20261129"))
from low_memory import LowMap,SWEEP
from layout_memory import LayoutMap
import os
import math


def prior_walk(sim,ag,start,h):
    """Store actual observations while approaching the frozen origin, when a clear approach exists."""
    for offset in (0,2,-2,3,-3,6):
        hd=h+offset*math.pi/6
        v=np.array([-math.sin(hd),0.,-math.cos(hd)])
        want=start-1.5*v
        point=np.asarray(sim.pathfinder.snap_point(want))
        if not np.isfinite(point).all() or np.linalg.norm((point-want)[[0,2]])>.008:continue
        st=hs.AgentState();st.position=point;st.rotation=quat_from_angle_axis(hd,np.array([0.,1.,0.]))
        ag.set_state(st);obs=sim.get_sensor_observations();past=[]
        for a in (1,)*6+((3,)*offset if offset>=0 else (2,)*(-offset)):
            prev=ag.get_state().position.copy()
            past.append((prev,hd,obs["depth"].copy()))
            obs=sim.step({1:"move_forward",2:"turn_left",3:"turn_right"}[a])
            nxt=ag.get_state().position
            if a==1 and np.linalg.norm((nxt-prev)[[0,2]])<.22:break
            hd+=math.pi/6*(int(a==2)-int(a==3))
        else:
            if np.linalg.norm(nxt-start)<.015:return past
    return None


def run(index,with_history=False):
    folder=HERE/"private"/str(index)
    starts=json.loads((folder/"starts.json").read_text())
    panel=json.loads((ROOT/"mapping_runtime/pilots/jepa_round1_five_20261120/panel.json").read_text())["rows"][index]
    scene,=Path(os.environ["SCENE_ROOT"]).glob("*"+panel["scene"]+"*/*.basis.glb")
    goals=json.loads((Path(os.environ["MOST_DATASET_DIR"])/panel["scene"]/"goals.json").read_text())["goals"]
    views={g["object_id"]:np.array([v["agent_state"]["position"] for v in g["view_points"]],np.float32) for g in goals.values()}
    sim=simulator(scene);ag=sim.get_agent(0)
    result={}
    try:
        for k,src in enumerate(starts):
            start=np.array(src["pos"])
            past=prior_walk(sim,ag,start,src["yaw"]) if with_history else []
            if past is None:continue
            for method in ("jepa","direct","shortest","old","foot_jepa","foot_direct","foot_shortest","foot_old"):
                stats=result.setdefault(method,Counter());stats["starts"]+=1
                file=folder/f"{k}.{method}.json"
                if not file.exists():stats["no_candidate"]+=1;continue
                data=json.loads(file.read_text());plan=data["actions"]
                assert len(plan)<=6
                start=np.array(src["pos"]);h=src["yaw"];oid=src["oid"]
                st=hs.AgentState();st.position=start;st.rotation=quat_from_angle_axis(h,np.array([0.,1.,0.]))
                ag.set_state(st);obs=sim.get_sensor_observations()
                if method=="jepa" and not with_history and index==0:
                    np.save(folder/f"depth_{k}.npy",obs["depth"])
                walked=0;history=past.copy();completed=True;hit=False;strict_hit=False
                # Build a camera-aligned observed map at each real step. This local test
                # has no pre-start mapping history; the native host may have more evidence.
                for i,a in enumerate(plan):
                    now=ag.get_state().position.copy()
                    history.append((now,h,obs["depth"].copy()))
                    frames=[]
                    for p,sh,depth in history:
                        dx,_,dz=p-now
                        frames.append(dict(x=math.cos(h)*dx-math.sin(h)*dz,z=-math.sin(h)*dx-math.cos(h)*dz,
                                           yaw=sh-h,depth=depth))
                    patch=LayoutMap.from_depth_history(frames,episode="real-prefix")
                    low=LowMap();low.observe(obs["depth"],(0.,0.,0.),step=i)
                    floor=patch.query(SWEEP[:,0],SWEEP[:,1])
                    if a==1 and (not np.all(floor==1) or low.sweep(0.,0.,0.)["state"]=="blocked"):
                        stats["withheld"]+=1;completed=False;break
                    obs=sim.step({1:"move_forward",2:"turn_left",3:"turn_right"}[a])
                    walked+=1
                    h+=math.pi/6*(int(a==2)-int(a==3))
                    p=ag.get_state().position
                    if a==1 and np.linalg.norm((p-now)[[0,2]])<.22:
                        stats["bumped"]+=1;completed=False;break
                    pixels=np.count_nonzero(obs["semantic"]==oid)
                    if pixels>=103 and radius(sim.pathfinder,p,views[oid])<=.25:
                        hit=True
                        strict_hit |= pixels>=369
                stats["completed"]+=int(completed);stats["actions"]+=walked
                stats["any_joint_observation"]+=int(hit)
                stats["any_joint_369"]+=int(strict_hit)
        (folder/("history.json" if with_history else "execution.json")).write_text(json.dumps(result))
    finally:sim.close()


if __name__=="__main__":
    if sys.argv[1]=="summary":
        file="history.json" if "--history" in sys.argv else "execution.json"
        total={}
        for i in range(5):
            for m,r in json.loads((HERE/"private"/str(i)/file).read_text()).items():
                total.setdefault(m,Counter()).update(r)
        (HERE/file).write_text(json.dumps(total,indent=2)+"\n")
        print(total)
    else:run(int(sys.argv[1]),"--history" in sys.argv)
