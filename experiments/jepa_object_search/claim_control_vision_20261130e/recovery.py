"""One visual challenge per frozen deferral. Source identity and thresholds stay fixed."""
import json
import os
import sys
from collections import Counter
from types import SimpleNamespace
import cv2
import numpy as np
from replay_visual import ROOT,HERE,RT,Frames,read,ClaimControlVision,cases
from claim_visual import goal_category


def read_rgb(path):
    image=cv2.imread(str(path))
    if image is None:raise ValueError("corrupt referenced RGB")
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB)


def run(group,policy):
    previous=read(HERE/("private_"+group+".json")); sources={read(p)["run_id"]:read(p) for p in cases(group)}
    outputs=[]
    for c in previous:
        needed=[r for r in c["rows"] if r["decision"]=="reobserve"]
        if not needed:continue
        run_id=c["run"];rec=sources[run_id]
        loc=ROOT/"mapping_runtime/runs"/run_id
        ep,=read(loc/"result.json")["episodes"];eid=ep["episode_id"];goal=ep["goal_text"]
        tr=ep["paper"]["agent_trace"]
        byid={o["observation_id"]:SimpleNamespace(**o) for o in tr["observations"]}
        claims={r["step"]:r for r in tr["final_memory"]["report_claims"]}
        steps=ep["paper"]["steps"]
        agent=SimpleNamespace(instance_store=SimpleNamespace(observations=byid),client=Frames(
                RT/"runs"/rec["evidence"]["server_run"]/"mapping/diagnostics"/(eid+"_frames")))
        archived={}
        for f in sorted((loc/"agent/vlm_inputs").glob("*current_observation.jpg")):
            _,sep,tail=f.name.partition("_step-")
            if sep:archived.setdefault(int(tail.split("_")[0]),f)
        policy.episode=object()
        for event in needed:
            t=event["step"];cl=claims[t]
            assert steps[t]["step"]==t and steps[t]["action"]==6
            base=np.array(steps[t]["position_before"])
            node=SimpleNamespace(iid=cl["instance_id"],observation_ids=cl["observation_ids"])
            origin=SimpleNamespace(episode_id=eid,goal_text=goal,rgb=read_rgb(archived[t]))
            initial=policy.evaluate(agent,origin,node)
            assert initial["decision"]=="reobserve"
            row=dict(run=run_id,step=t,originally_correct=bool(event["new"]),originally_fp=bool(event["fp"]))
            options={}
            for u in range(t+1,min(t+7,len(steps))):
                prefix=steps[t:u]
                if np.max([np.linalg.norm(np.asarray(q["position_before"])-base) for q in steps[t:u+1]])>.002:break
                if u not in archived:continue
                yaw=sum((1 if q["action"]==2 else -1 if q["action"]==3 else 0) for q in prefix)
                if not yaw%12:continue
                options["next_archived"]=archived[u]
                row["archived_offset"]=u-t
                break
            shot=HERE/"private_turn"/run_id/f"{t}.png"
            if int(steps[t]["steps_remaining"])>=2:
                assert shot.exists(),(run_id,t)
                options["turn_left"]=shot
            for which,file in options.items():
                policy.pending.add((eid,int(node.iid)))
                image=read_rgb(file)
                ob=SimpleNamespace(episode_id=eid,goal_text=goal,rgb=image)
                r=policy.evaluate(agent,ob,node)
                size=cv2.resize(image[:,:,:3],(518,518),interpolation=cv2.INTER_AREA)
                label=goal_category(goal)
                cat=policy._boxes(size,label);unbound=0
                for box,conf in cat:
                    if conf<.4:continue
                    # Diagnostic count only; never causes a change to the frozen rule.
                    sem=policy.clip.score(size,box,label)
                    if sem is not None and (sem["competing"]==label or sem["minimum_margin"]<=.01):unbound+=1
                row[which]=dict(restored=r["decision"]=="allow",reason=r["reason"],
                    target_bound=r["evidence"]["current_bound"],category_boxes=len(cat),locally_supported=unbound)
            outputs.append(row)
    return outputs


def summary(rows):
    out={}
    for n in ("next_archived","turn_left"):
        tab={}
        for key,seq in (("originally_credited",[r for r in rows if r["originally_correct"]]),("originally_no_new",[r for r in rows if not r["originally_correct"]])):
            a=[r[n] for r in seq if n in r]
            tab[key]=dict(initially_held=len(seq),available=len(a),restored=sum(v["restored"] for v in a),
                any_category_proposals=sum(v["category_boxes"]>0 for v in a),local_semantic_support=sum(v["locally_supported"]>0 for v in a),
                geometrically_bound=sum(v["target_bound"] for v in a),reasons=dict(Counter(v["reason"] for v in a)))
        out[n]=tab
    return out


if __name__=="__main__":
    os.umask(0o077);cv2.setNumThreads(1)
    policy=ClaimControlVision();result={}
    try:
        for g in ("dev","controls","heldout"):
            rows=run(g,policy);result[g]=summary(rows)
            (HERE/("private_recovery_"+g+".json")).write_text(json.dumps(rows))
            print(g,len(rows),result[g],flush=True)
    finally:policy.close()
    (HERE/"single_challenge.json").write_text(json.dumps(result,indent=2))
