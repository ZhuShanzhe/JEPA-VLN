"""Post-run reachability checks from the first obstruction on nine prespecified regression cases."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "low_eval_20261129"), str(ROOT / "new_view_20261129"),
                str(ROOT / "low_memory_20261129")]
from low_panel import tasks
from sample_views import ACTION, ASSETS, SOURCE_H, camera, inventory, simulator
from view_geometry import turns
from low_memory import LowMap
from pose_data import qa


def read(path):
    return json.loads(path.read_text())


def try_routes(sim, trigger, target, center, allowance, prior, local_pose):
    """Only the offline auditor knows the target center. Only physically replayed successes count."""
    agent = sim.get_agent(0)
    origin = trigger.position.copy()
    yaw = 2 * math.atan2(trigger.rotation.y, trigger.rotation.w)

    def restore(state):
        agent.set_state(state, reset_sensors=False, infer_sensor_states=False)

    def act(action):
        before = agent.state.position.copy()
        collision = agent.act(ACTION[action])
        return action != 1 or (not collision and np.linalg.norm((agent.state.position-before)[[0, 2]]) >= .23)

    def clear():
        return np.count_nonzero(sim.get_sensor_observations()["ids"] == target) >= 369

    def inspect(path, heading):
        state = agent.get_state()
        if np.linalg.norm((state.position-origin)[[0, 2]]) < .35:
            return None
        delta = center-state.position
        face = round((math.atan2(-delta[0], -delta[2])-yaw)/(math.pi/6))
        for aim in (face, face-1, face+1):
            orient = tuple(turns(aim-heading))
            if len(path)+len(orient) > allowance:
                continue
            restore(state)
            for a in orient:
                act(a)
            if clear():
                candidate = path+orient
                restore(trigger)
                known = Counter()
                for a in candidate:
                    if a==1:
                        known[prior.sweep(*local_pose())["state"]]+=1
                    assert act(a)
                assert clear() and np.linalg.norm((agent.state.position-origin)[[0, 2]]) >= .35
                return len(candidate), dict(known)
        restore(state)
        return None

    later = []
    for heading in (1,-1,2,-2,3,-3,4,-4,5,-5,6):
        restore(trigger)
        path = tuple(turns(heading))
        if len(path)+2 > allowance:
            continue
        for a in path:
            act(a)
        for n in range(1, min(9, allowance-len(path))+1):
            if not act(1):
                break
            path += (1,)
            found = inspect(path, heading)
            if found is not None:
                return "side_view", *found
            if n in (1,2,4,6):
                later.append((agent.get_state(), path, heading))
    for state, first, heading in later:
        for offset in (1,-1,2,-2,3,-3,4,-4):
            restore(state)
            turn = tuple(turns(offset))
            path = first+turn
            if len(path)+1 > allowance:
                continue
            for a in turn:
                act(a)
            for _ in range(min(8, allowance-len(path))):
                if not act(1):
                    break
                path += (1,)
                found = inspect(path, heading+offset)
                if found is not None:
                    return "two_leg_view", *found
    return "unverified", None, {}


def check(suite, index, arm):
    house, starts = tasks(suite, index)
    old = ROOT / "low_eval_20261129/private_final" / suite
    sim = simulator(house)
    rows = []
    try:
        centers = {int(sid): center for items in inventory(sim, ASSETS).values()
                   for sid, _, center in items}
        ag = sim.get_agent(0)
        for name, source, budget in starts:
            score_path = Path(house)/name/"score.json"
            if (read(old/"grid"/score_path)["outcome"] != "correct" or
                    read(old/"cached_pitch"/score_path)["outcome"] == "correct"):
                continue
            folder = ROOT/"blocked_eval_20261129/private"/arm/suite/house/name
            trace, outcome = read(folder/"trace.json"), read(folder/"score.json")["outcome"]
            step = trace["low_counts"].get("first_recovery_step", -1)
            if step is None or step < 0:
                rows.append(dict(kind="no_trigger", outcome=outcome))
                continue
            acts, bumps = trace["actions"], trace["bumps"]
            assert acts[0] == 0 and 0 <= step < len(acts) <= budget+1
            with np.load(source) as s:
                target = int(s["oid"])
                origin, base_yaw = s["position"].copy(), float(s["yaw"])
                obs = camera(sim,origin,base_yaw,SOURCE_H,0.)

            def local_pose():
                st = ag.get_state()
                d = st.position-origin
                angle=2*math.atan2(st.rotation.y, st.rotation.w)-base_yaw
                c, sn = math.cos(base_yaw), math.sin(base_yaw)
                return c*d[0]-sn*d[2], -sn*d[0]-c*d[2], math.atan2(math.sin(angle),math.cos(angle))

            prior = LowMap()
            prior.observe(obs["depth"],local_pose(),step=0)
            assert trace["pitch_deg"][step] == 0
            for t,(a, bump) in enumerate(zip(acts[1:step+1], bumps[1:step+1]),1):
                if a in (4,5):
                    st=ag.get_state()
                    for sensor in st.sensor_states.values():
                        sensor.rotation=st.rotation*qa(math.radians(trace["pitch_deg"][t]),np.array([1.,0.,0.]))
                    ag.set_state(st,reset_sensors=False,infer_sensor_states=False)
                else:
                    before = ag.state.position.copy()
                    hit = ag.act(ACTION[a])
                    assert bool(a == 1 and (hit or np.linalg.norm((ag.state.position-before)[[0,2]]) < .23)) == bool(bump)
                prior.observe(sim.get_sensor_observations()["depth"],local_pose(),step=t,pitch_deg=trace["pitch_deg"][t])
            kind, steps, coverage = try_routes(sim,ag.get_state(),target,centers[target],
                                                budget-step,prior,local_pose)
            rows.append(dict(kind=kind,witness_steps=steps,remaining=budget-step,
                             prior_footprints=coverage,outcome=outcome))
    finally:
        sim.close()
    out = HERE/"private_witness"/arm/suite
    out.mkdir(exist_ok=True,parents=True)
    (out/f"{index}.json").write_text(json.dumps(rows))


def summarize(arm):
    results = {}
    for suite, need in (("72",3),("94",6)):
        rows = sum((read(HERE/"private_witness"/arm/suite/f"{i}.json") for i in range(3)), [])
        assert len(rows)==need
        results[suite] = dict(count=need, witness=Counter(r["kind"] for r in rows),
                              first_witness_fully_low_clear=sum(bool(r.get("prior_footprints")) and
                                   set(r["prior_footprints"])=={"clear"} for r in rows),
                              report_by_witness=Counter(r["kind"]+"/"+r["outcome"] for r in rows))
    out = dict(protocol="Cases prespecified as previous grid correct and previous cached_pitch unsuccessful. "
               "Reconstruct the first recovery pose by replaying the prefix; search physical lateral and two-leg "
               "trajectories, each forward must be collision-free and move at least 0.23m, end displacement >=0.35m, "
               "same instance visible with >=369 pixels in a horizontal frame. Remaining original budget. "
               "Post-hoc semantic masks only; absence of a witness is inconclusive. Visibility alone does not verify a report.",
               arm=arm, results=results)
    (HERE/("witness_"+arm+".json")).write_text(json.dumps(out,indent=2)+"\n")
    print(out)


if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser()
    cli.add_argument("arm")
    cli.add_argument("--suite",choices=("72","94"))
    cli.add_argument("--index",type=int,choices=(0,1,2))
    args=cli.parse_args()
    if args.suite: check(args.suite,args.index,args.arm)
    else: summarize(args.arm)
