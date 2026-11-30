"""Predict from saved RGB before joining the official outcomes. Fixed prompts and greedy decoding."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"claim_control_vision_20261130e"))
from replay_visual import evaluate, cases
from consensus import ConsensusVision


if __name__=="__main__":
    model=ConsensusVision()
    groups={}
    try:
        for group in ("dev","heldout","controls"):
            stats=Counter()
            reasons=Counter()
            dev=[]
            for receipt in cases(group):
                result=evaluate(receipt,model)
                for r in result["rows"]:
                    stats["requested"]+=1
                    stats["new"]+=int(bool(r["new"]))
                    if r["decision"]=="reobserve":
                        stats["deferred"]+=1
                        stats["deferred_new"]+=int(bool(r["new"]))
                        stats["deferred_official_fp"]+=int(bool(r["fp"]))
                    if r["evidence"].get("second_opinion"):
                        reasons[tuple(r["evidence"]["second_opinion"])]+=1
                    if group=="dev":
                        dev.append({k:r[k] for k in ("step","decision","reason","new","fp")})
            print(group,stats,reasons,flush=True)
            groups[group]=dict(stats=stats,second_opinions={",".join(k):v for k,v in reasons.items()})
            if group=="dev":groups[group]["events"]=dev
            (HERE/"visual_control.json").write_text(json.dumps(groups,indent=2)+"\n")
    finally:
        model.close()
