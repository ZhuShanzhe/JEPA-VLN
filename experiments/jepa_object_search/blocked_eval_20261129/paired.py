"""Paired task-level changes with original grid, cached obstacle memory, and triggered subsets."""
import argparse
from collections import Counter
import json
from evaluate import OLD, HERE, tasks, read, write


def add(group, result, budget):
    group[result["outcome"]] += 1
    group["groups"] += 1
    for k in ("actions","bumps","forward","down","up","ever_clear_level","clear_after_recovery","clear_at_trigger"):
        group[k] += result.get(k,0)
    group["reached_budget"] += result["actions"] == budget
    group["early_unreported"] += result["outcome"]=="unreported" and result["actions"]<budget


def aggregate(arm):
    final={}
    for suite in ("72","94"):
        groups={k:Counter() for k in ("grid","cached_pitch",arm,"triggered","old_nine","gained","lost","waypoint_selected","waypoint_reached")}
        transitions={k:Counter() for k in ("grid","cached_pitch","triggered_vs_cached","unchanged_without_trigger")}
        diag=Counter()
        matched=Counter()
        per_house=[]
        for index in range(3):
            house,items=tasks(suite,index)
            per=Counter()
            for n,_,b in items:
                dest=HERE/"private"/arm/suite/house/n
                r=read(dest/"score.json")
                trace=read(dest/"trace.json")
                assert sum(trace["bumps"])==r["bumps"] and len(trace["actions"])-1==r["actions"]<=b
                assert r["down"]==r["up"] and trace["pitch_deg"][-1]==0
                refs={ref:read(OLD/"private_final"/suite/ref/house/n/"score.json") for ref in ("grid","cached_pitch")}
                for ref,old in refs.items():
                    add(groups[ref],old,b)
                    transitions[ref][old["outcome"]+"->"+r["outcome"]]+=1
                add(groups[arm],r,b)
                add(per,r,b)
                low=r["low"]
                for k,v in low.items():
                    if isinstance(v,(float,int)) and k!="first_recovery_step":
                        diag[k]+=v
                prior=refs["cached_pitch"]["outcome"]
                changed=prior+"->"+r["outcome"]
                if "first_recovery_step" in low:
                    add(groups["triggered"],r,b)
                    transitions["triggered_vs_cached"][changed]+=1
                    if r["clear_after_recovery"]:
                        matched["later_clear_"+r["outcome"]]+=1
                    if low.get("recovery_reached",0)>0:
                        matched["reached_at_least_once_later_clear"]+=r["clear_after_recovery"]
                        matched["reached_at_least_once_later_not_clear"]+=not r["clear_after_recovery"]
                    ts=low["first_recovery_step"]
                    old_trace=read(HERE/"private/control_replay"/suite/house/n/"trace.json")
                    if old_trace["actions"][:ts+1] == trace["actions"][:ts+1]:
                        matched["identical_action_prefix"]+=1
                        old_clear=any(old_trace["posthoc_clear_level"][ts+1:])
                        new_clear=r["clear_after_recovery"]
                        matched["prior_later_clear"]+=old_clear
                        matched["new_later_clear"]+=new_clear
                        matched["gained_later_clear"]+=new_clear and not old_clear
                        matched["lost_later_clear"]+=old_clear and not new_clear
                        matched["new_fwd_after_obstruction"]+=trace["actions"][ts+1:].count(1)
                        matched["old_fwd_after_obstruction"]+=old_trace["actions"][ts+1:].count(1)
                    else:
                        matched["prefix_disagreement"]+=1
                else:
                    transitions["unchanged_without_trigger"][changed]+=1
                if low.get("recovery_waypoints",0)>0:
                    add(groups["waypoint_selected"],r,b)
                if low.get("recovery_reached",0)>0:
                    add(groups["waypoint_reached"],r,b)
                if refs["grid"]["outcome"]=="correct" and prior!="correct":
                    add(groups["old_nine"],r,b)
                if prior=="correct" and r["outcome"]!="correct":
                    add(groups["lost"],r,b)
                if prior!="correct" and r["outcome"]=="correct":
                    add(groups["gained"],r,b)
            per_house.append(per)
        assert groups[arm]["groups"]==int(suite) and groups["old_nine"]["groups"]==(3 if suite=="72" else 6)
        old_arms=read(OLD/("final_paired_"+suite+".json"))["arms"]
        for control in ("grid","cached_pitch"):
            for k in ("correct","false","unreported","actions","bumps","forward","down","up","ever_clear_level"):
                assert groups[control][k]==old_arms[control].get(k,0),k
        final[suite]=dict(groups=groups,transitions=transitions,action_diagnostics=diag,
                          matched_visibility=matched,by_house=per_house)
    write(HERE/(arm+"_paired.json"),final)
    print(json.dumps({s:dict(grouped=v["groups"],transitions=v["transitions"]) for s,v in final.items()}))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--arm",default="frozen",choices=["frozen","trained"])
    aggregate(ap.parse_args().arm)
