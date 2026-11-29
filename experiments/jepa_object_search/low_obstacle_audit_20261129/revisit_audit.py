"""Causal low-camera acquisition on two passes through the same sampled real sensor streams."""
from collections import Counter
import json
import os
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"low_memory_20261129"))
from low_memory import LowMap


def pass_once(d, mem, tick, active):
    stats=Counter()
    packets=dict(zip(d["step"].tolist(),d["tilted"]))
    for i,(pos,depth) in enumerate(zip(d["odom"],d["depth"])):
        mem.observe(depth,pos,pitch_deg=0.,step=tick)
        tick+=1
        if i not in packets:
            continue
        stats["forward_queries"]+=1
        verdict=mem.sweep(*pos)
        state=verdict["state"]
        stats["initial_"+state]+=1
        if state=="unknown" and active:
            key=verdict["key"]
            if mem.attempted(key):
                stats["unresolved_attempt_already_made"]+=1
            else:
                mem.mark_attempt(key)
                mem.observe(packets[i],pos,pitch_deg=-65.,step=tick)
                tick+=1
                stats["extra_looks"]+=1
                before=mem.sweep(*pos)["state"]
                stats["after_look_"+before]+=1
                mem.observe(depth,pos,pitch_deg=0.,step=tick)
                tick+=1
        final=mem.sweep(*pos)["state"]
        outcome="stalled" if d["bump"][i+1] else "moved"
        stats[final+"_"+outcome]+=1
    return stats,tick


def main():
    before,again,cold,passive=Counter(),Counter(),Counter(),Counter()
    groups=0
    for f in sorted((HERE/"private_sensors").glob("*/*.npz")):
        with np.load(f) as z:
            d=dict(z)
        m=LowMap()
        a,tick=pass_once(d,m,0,True)
        b,_=pass_once(d,m,tick,True)
        c,_=pass_once(d,LowMap(),tick,True)
        baseline,_=pass_once(d,LowMap(),0,False)
        assert a==c and a["forward_queries"]==b["forward_queries"]
        before.update(a);again.update(b);cold.update(c);passive.update(baseline)
        groups+=1
    assert groups==18
    result=dict(groups=groups,first_pass=before,revisit_with_memory=again,revisit_after_reset=cold,
                level_only=passive,
                protocol="Six preselected frozen paths per house on three HSSD validation houses. Replay measured level depth and odometry in order. At each recorded forward decision, query the upcoming swept area and request a tilt only for unknown, previously unattempted areas. Each tilt is rendered at the original physical pose at -65 degrees, followed by restoring the recorded horizontal image. Carry memory into an identical return traversal or reset it for the paired control. Physics outcomes from the earlier grid policy are used only in the post-query audit. Actions do not respond to the audit, so saved looks are not a navigation score.")
    (HERE/"revisit_results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))

if __name__=="__main__":
    os.umask(0o077)
    main()
