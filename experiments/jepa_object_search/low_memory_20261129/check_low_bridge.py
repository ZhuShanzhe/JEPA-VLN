"""Camera geometry and cross-request world registration checks using actual Habitat RGB-D captures."""
import json
import math
import os
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"new_view_20261129"))
from sample_views import simulator, camera, ACTION, SOURCE_H
from low_memory import LowMap
from most_low_memory import MostLowExplorer


def native_fixture(episode):
    # Synthetic native map metadata at nontrivial metric scale. No floor cells are labelled free.
    empty=np.zeros((3,3),bool)
    return NS(episode_id=episode,pose_free=True,
              _frontier_grid=NS(origin=(-1.,-1.),res=.10,free=empty.copy(),
                                obstacle=empty.copy(),geometry_observed=empty.copy(),unit_per_m=2.),
              _frontier_scale=.5, _frontier_revision=1, _last_frontier_step=0,
              _frontier_pose=(2.,-4.,0.),align_R=np.eye(3))


def measure(house,counts):
    sim=simulator(house)
    ag=sim.get_agent(0)
    try:
        for i in range(8):
            start=ROOT/"new_view_20261129/private_render_blind60"/("blind_"+house)/(str(i)+"_sensor.npz")
            with np.load(start) as inp:
                pos,yaw=inp["position"],float(inp["yaw"])
            low=camera(sim,pos,yaw,SOURCE_H,-65.)["depth"].copy().squeeze()
            agent=native_fixture(house)
            manager=MostLowExplorer()
            def packet(t,pose,depth,pitch):
                agent._frontier_revision=t+1
                agent._last_frontier_step=t
                return NS(episode_id=house,step_count=t),dict(x=pose[0],z=pose[1],yaw=pose[2],depth=depth,pitch_deg=pitch)
            lower=manager.bind_exploration(agent,lambda:packet(0,(0.,0.,0.),low,-65.))()[1]["low_map"]
            state=lower.sweep(0.,0.,0.)
            lower.mark_attempt(state["key"])
            # Execute primitive yaw and translation then return the sensor to level at the new pose.
            ag.act(ACTION[2]);ag.act(ACTION[1])
            delta=ag.state.position-pos
            bx=math.cos(yaw)*delta[0]-math.sin(yaw)*delta[2]
            bz=-math.sin(yaw)*delta[0]-math.cos(yaw)*delta[2]
            byaw=math.pi/6
            original_frame=camera(sim,ag.state.position,yaw+byaw,SOURCE_H,0.)["depth"].copy()
            agent._frontier_pose=(2.+bz/.5,-4.-bx/.5,byaw)
            observation,local=packet(3,(0.,0.,0.),None,0)
            # A second request has a new odometry origin. Before any new depth, the prior
            # portion of the world must already be represented, including any failed look.
            class Consumer:
                def run(self,src,box,steps,budget,move,directory):
                    view=src["low_map"]
                    xx,zz=np.meshgrid(np.arange(-5,6)*.10,np.arange(-2,13)*.10)
                    dx,dz=xx-bx,zz-bz
                    lx=math.cos(byaw)*dx+math.sin(byaw)*dz
                    lz=-math.sin(byaw)*dx+math.cos(byaw)*dz
                    prior=lower.query(xx,zz)
                    now=view.query(lx,lz)
                    assert np.array_equal(prior,now)
                    lx0,lz0=-bx*math.cos(byaw)-bz*math.sin(byaw),bx*math.sin(byaw)-bz*math.cos(byaw)
                    new_sweep=view.sweep(lx0,lz0,-byaw)
                    assert new_sweep["state"]==state["state"] and view.attempted(new_sweep["key"]),(state,new_sweep,view.world is lower.world)
                    assert np.count_nonzero(prior)>0
                    counts["reused_observed_cell_checks"]+=int(np.count_nonzero(prior))
                    counts["reused_clear_sweeps"]+=int(state["state"]=="clear")
                    counts["reused_blocked_sweeps"]+=int(state["state"]=="blocked")
                    counts["stable_attempt_keys"]+=1
                    return {}
            entry=manager.bind_inspection(Consumer())
            entry.run(agent,lambda:(observation,local),None,None,0,0,None)
            counts["translated_new_origins"]+=int(np.hypot(bx,bz)>.23)
            # Signal a new map frame, then deliberately omit measured depth.
            obs,frame=packet(4,(0.,0.,0.),None,0)
            cleared=manager.record_exploration(agent,obs,frame,epoch=1)["low_map"]
            assert not cleared.world.cells and not cleared.world.tries
            # Stale native snapshots cannot silently re-register new evidence.
            obs,frame=packet(5,(0.,0.,0.),original_frame,0)
            agent._frontier_revision=5
            frame["low_map"]=lower
            assert "low_map" not in manager.record_exploration(agent,obs,frame,epoch=1)
            # New floor erases previous map and failed-probe bookkeeping.
            obs,frame=packet(6,(0.,0.,0.),None,0)
            cleared=manager.record_exploration(agent,obs,frame,floor=1,epoch=1)["low_map"]
            assert not cleared.world.cells and not cleared.world.tries
            # New episode, identical camera and metric origin. An old map cannot leak.
            newid=house+"-next"
            agent.episode_id=newid
            agent._last_frontier_step=0
            agent._frontier_revision=1
            obs=NS(episode_id=newid,step_count=0)
            assert not manager.record_exploration(agent,obs,frame)["low_map"].world.cells
            counts["requests"]+=1
    finally:sim.close()


def conflict():
    # Controlled walls/floor check: clear a ground-level column, place a wall, then remove it.
    p=math.radians(-65)
    v,u=np.mgrid[:192,:192]
    c,s=math.cos(p),math.sin(p)
    cu=(96-v-.5)/96
    den=-cu*c-s
    floor=np.where(den>0,1.31/np.maximum(den,.01),10.)
    plane=.50/np.maximum(.01,c-cu*s)
    wall=np.minimum(floor,plane)
    m=LowMap()
    m.observe(floor,(0,0,0),pitch_deg=-65,step=0)
    assert m.query(0.,.5)==1
    m.observe(wall,(0,0,0),pitch_deg=-65,step=1)
    assert m.query(0.,.5)==2
    assert not m.observe(floor,(0,0,0),pitch_deg=-65,step=1)
    m.observe(floor,(0,0,0),pitch_deg=-65,step=2)
    assert m.query(0.,.5)==2
    m.observe(floor,(0,0,0),pitch_deg=-65,step=3)
    assert m.query(0.,.5)==1


if __name__=="__main__":
    os.umask(0o077)
    conflict()
    rows=Counter()
    houses=json.loads((ROOT/"new_view_20261129/view_design.json").read_text())["cohorts"]["blind"]
    for house in houses:measure(house,rows)
    assert rows["stable_attempt_keys"]==rows["requests"]==24
    result=dict(houses=3,**rows,
                coverage="First eight existing camera starts per house, real Habitat low-depth frames then change odometry origin; controlled native mapping metadata; no benchmark scoring or real robot. Test replay of stale native revision, floor/episode/epoch isolation, conflicts and duplicate frame IDs.")
    (HERE/"low_bridge_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
