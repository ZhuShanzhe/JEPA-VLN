"""Replay frozen camera actions and unchanged verifier, then score every opportunity offline."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/d) for d in ("blocked_eval_20261129","layout_audit_20261129",
                 "clarity_fix_20261129","refined_confirmation_20261129","reactive_view_20261129",
                 "new_view_20261129","low_route_v2_20261129")]
from evaluate import tasks, OLD, read
from strict_rescue import StrictRescueMemory
from score_paired import box_grade


def run(suite,index):
    house, cases=tasks(suite,index)
    dst=HERE/"private_frames"/suite/house
    dst.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
             HABITAT_SIM_LOG="quiet",MAGNUM_LOG="quiet")
    env.pop("LD_LIBRARY_PATH",None)
    env.pop("PYTHONPATH",None)
    with tempfile.TemporaryDirectory(dir=dst) as tmp:
        packet=Path(tmp)/"packet.npz"
        command=[str(ROOT/"simulation/habitat-env/bin/python"),"-u",str(OLD/"low_panel.py"),
                 "sim","--suite",suite,"--index",str(index),"--packet",str(packet)]
        proc=subprocess.Popen(command,env=env,text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        def send(msg,reply):
            proc.stdin.write(msg+"\n")
            proc.stdin.flush()
            for line in proc.stdout:
                if line.strip()==reply:
                    return
            raise RuntimeError("missing simulator response")

        try:
            for n,src,budget in cases:
                final=dst/(n+".json")
                if final.exists():
                    continue
                folder=ROOT/"blocked_eval_20261129/private/frozen"/suite/house/n
                score, trace = read(folder/"score.json"),read(folder/"trace.json")
                with np.load(src) as s:
                    box=s["box"].tolist()
                cutoff=score["low"].get("first_recovery_step",-1)
                frames=[]
                receipts=[]
                for t,a in enumerate(trace["actions"]):
                    send(f"act {a}" if t else f"source {n}","observation_ready")
                    with np.load(packet) as o:
                        assert int(o["pitch_deg"])==trace["pitch_deg"][t]
                        assert bool(o["bump"])==trace["bumps"][t]
                        if a in (4,5):
                            continue
                        pose=tuple(map(float,o["pose"]))
                        rgb,depth=o["rgb"],o["depth"]
                    if t==0:
                        verifier=StrictRescueMemory(rgb,depth,box)
                    decision=verifier.observe(rgb,depth,pose)
                    if decision["accept"]:
                        receipts.append(t)
                    frames.append((t,pose,decision["box"],decision.get("memory_state")))
                assert receipts==([score["actions"]] if score["status"]=="confirmed" else []),(suite,n,receipts,score["status"])
                send("score final","scoring_ready")
                with np.load(packet.with_suffix(".gt.npz")) as s:
                    masks=np.unpackbits(s["masks"],axis=1).reshape(-1,192,192)
                found=[]
                for t,pose,bb,state in frames:
                    pixels=int(masks[t].sum())
                    if pixels<369:
                        continue
                    valid=False
                    if bb is not None:
                        px,inside,iou=box_grade(masks[t],bb)
                        valid=2*inside>=px and iou>=.30
                    found.append(dict(t=t,xy=pose[:2],box=bb is not None,valid=bool(valid),state=state))
                verified=(any(r["valid"] and r["t"] in receipts for r in found))
                assert verified==(score["outcome"]=="correct")
                selection=[r for r in found if r["t"]>cutoff]
                c=Counter()
                for row in selection:
                    c["area_frames"]+=1
                    c["proposed_frames"]+=row["box"]
                    c["qualified_frames"]+=row["valid"]
                    if row["state"]=="pending":
                        c["untrusted_anchor_frames"]+=1
                c["two_displaced_qualified"]=False
                q=[row["xy"] for row in selection if row["valid"]]
                if len(q)>=2:
                    xy=np.array(q)
                    c["two_displaced_qualified"]=bool(np.max(np.linalg.norm(xy[:,None]-xy[None,:],axis=2))>=verifier.cfg["min_displacement"])
                c["posthoc_area"]=bool(score["clear_after_recovery"] if cutoff>=0 else score["ever_clear_level"])
                final.write_text(json.dumps(dict(c),indent=2))
        finally:
            proc.stdin.close()
            if proc.wait(timeout=60):
                raise RuntimeError("physics worker failed")


if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser()
    cli.add_argument("suite",choices=("72","94"))
    cli.add_argument("index",type=int)
    args=cli.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.suite,args.index)
