"""Compare the cost-aware branch to the prior grid planner at each frozen request."""
from collections import Counter
import json
from low_panel import HERE, RUNS, tasks, read, FINAL

if __name__=="__main__":
    assert FINAL
    output={}
    for suite in ("72","94"):
        pairs=Counter();agg=Counter()
        for i in range(3):
            house,items=tasks(suite,i)
            for idx,_,bud in items:
                def fetch(arm):
                    return read(RUNS/suite/arm/house/idx/"score.json")
                grid,r=fetch("grid"),fetch("cost_aware")
                pairs[grid["outcome"]+"->"+r["outcome"]]+=1
                agg[r["outcome"]]+=1
                for k in ("forward","actions","bumps","down"):agg[k]+=r[k]
                agg["extra_observation_groups"]+=int(r["down"]>0)
                agg["groups_with_collision"]+=int(r["bumps"]>0)
                agg["groups_reaching_step_cap"]+=int(r["actions"]==bud)
        output[suite]=dict(cost_aware=agg,paired=pairs)
    (HERE/"final_cost_pairing.json").write_text(json.dumps(output,indent=2)+"\n")
    print(output)
