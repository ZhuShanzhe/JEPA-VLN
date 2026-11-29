"""Render matched horizontal and tilted depth from actually visited positions for a memory audit."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FRESH = ROOT/"layout_audit_20261129"
sys.path.insert(0,str(ROOT/"new_view_20261129"))
from sample_views import ACTION, SOURCE_H, ASSETS, camera, inventory, simulator


def collect(house_index):
    house = json.loads((FRESH/"fresh_design.json").read_text())["houses"][house_index]
    out = HERE/"private_sensors"/house
    out.mkdir(parents=True,exist_ok=True)
    sim = simulator(house)
    tilted_sim = simulator(house)
    try:
        inventory(sim,ASSETS)
        inventory(tilted_sim,ASSETS)
        ag = sim.get_agent(0)
        for n in range(0,24,4):
            name=str(n)+".npz"
            with np.load(FRESH/"private_fresh/grid/sensors"/house/name) as old:
                actions,odom,bump,horizontal = [old[k] for k in ("action","odom","bump","depth")]
            with np.load(FRESH/"private_fresh/starts"/house/name) as origin:
                initial_yaw=float(origin["yaw"])
                start=origin["position"].copy()
                obs=camera(sim,start,initial_yaw,SOURCE_H,0.)
            down,sequences=[],[]
            for step,act in enumerate(actions):
                if step:
                    previous=ag.state.position.copy()
                    hit=ag.act(ACTION[int(act)])
                    assert bool(act==1 and (hit or np.linalg.norm((ag.state.position-previous)[[0,2]])<.23))==bump[step]
                    obs=sim.get_sensor_observations()
                # A few edge pixels can rasterize differently on another renderer. Verify
                # the physical pose plus agreement on at least 99.9% of metric depth pixels.
                delta=ag.state.position-start
                expected_local=(math.cos(initial_yaw)*delta[0]-math.sin(initial_yaw)*delta[2],
                                -math.sin(initial_yaw)*delta[0]-math.cos(initial_yaw)*delta[2])
                assert np.allclose(expected_local,odom[step,:2],atol=1.e-4)
                assert np.mean(np.isclose(obs["depth"].squeeze(),horizontal[step],atol=.002))>=.999
                if step+1>=len(actions) or actions[step+1]!=1:
                    continue
                state=ag.get_state()
                theta=2*math.atan2(state.rotation.y,state.rotation.w)
                down.append(camera(tilted_sim,state.position,theta,SOURCE_H,-65.)["depth"].squeeze().copy())
                restored=camera(tilted_sim,state.position,theta,SOURCE_H,0.)
                assert np.mean(np.isclose(restored["depth"],obs["depth"],atol=.002))>=.999
                sequences.append(step)
            np.savez_compressed(out/name,odom=odom,bump=bump,action=actions,depth=horizontal,step=sequences,tilted=down)
    finally:
        tilted_sim.close()
        sim.close()

if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("house",type=int,choices=(0,1,2))
    collect(p.parse_args().house)
