"""Separate lost visual opportunities from missed reports and changed action budgets."""
from collections import Counter
import json
from low_panel import HERE, RUNS, PREFIX, tasks, read


def main():
    out={}
    for suite in ("72","94"):
        transitions=Counter()
        groups={}
        for i in range(3):
            house,items=tasks(suite,i)
            for n,_,b in items:
                root=RUNS/suite
                old=read(root/"grid"/house/n/"score.json")
                cur=read(root/"cached_pitch"/house/n/"score.json")
                tr=old["outcome"]+"->"+cur["outcome"]
                transitions[tr]+=1
                label=("loss" if old["outcome"]=="correct" and cur["outcome"]!="correct" else
                       "gain" if old["outcome"]!="correct" and cur["outcome"]=="correct" else "other")
                c=groups.setdefault(label,Counter())
                c["n"]+=1;c["old_seen"]+=old["ever_clear_level"];c["new_seen"]+=cur["ever_clear_level"]
                c["new_budget_ended"]+=cur["status"]=="budget_exhausted"
                c["new_down"]+=cur["down"];c["new_forward"]+=cur["forward"];c["old_forward"]+=old["forward"]
                c["old_stall"]+=old["bumps"];c["new_stall"]+=cur["bumps"]
                c["new_early_end_unreported"]+=cur["outcome"]=="unreported" and cur["actions"]<b
                c["new_found_blocker"]+=bool(cur["low"].get("probe_blocked") or cur["low"].get("known_obstacle_vetoes"))
        out[suite]=dict(paired=transitions,groups=groups)
    (HERE/(PREFIX+"paired_diagnosis.json")).write_text(json.dumps(out,indent=2)+"\n")
    print(out)

if __name__=="__main__":main()
