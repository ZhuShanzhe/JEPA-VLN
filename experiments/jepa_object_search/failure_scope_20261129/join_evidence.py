"""Count distinct frozen-policy cases across independent visibility, low-check and verifier replays."""
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
WITNESS=HERE.parent/"scope_witness_20261129"
DECISIONS=HERE.parent/"scope_decisions_20261129"

def read(path):
    return json.loads(path.read_text())

def main():
    out=defaultdict(Counter)
    disjoint=Counter()
    sort_by_minimum=defaultdict(Counter)
    focused=defaultdict(Counter)
    for case in read(HERE/"private_classification.json"):
        path=Path(case["case"]+".json")
        primary=WITNESS/"private"/path
        e=read(primary)
        short=WITNESS/"private_short"/path
        label=case["stage"]
        c=out[label]
        c["cases"]+=1
        c["witness_area_with_low_checks"]+=e["strict"]
        c["witness_body_only"]+=e["physical"] and not e["strict"]
        c["witness_all_steps_previously_clear"]+=e["strict"] and bool(e.get("coverage")) and set(e["coverage"])=={"clear"}
        impossible=short.is_file() and not read(short)["visible"]
        c["proved_area_impossible_from_trigger"]+=impossible
        if impossible: assert not e["physical"]
        category=("budgeted_low_checked_witness" if e["strict"] else "body_witness_only" if e["physical"] else
                  "exhausted_from_trigger" if impossible else "no_certificate")
        disjoint[label+"/"+category]+=1
        turn=WITNESS/"private_turns"/path
        if turn.exists():
            yaw=read(turn)["turn_steps"]
            if yaw is not None:
                best="area_at_trigger" if yaw==0 else "pure_turn"
            elif e["strict"]:
                best="previously_clear_approach" if bool(e["coverage"]) and set(e["coverage"])=={"clear"} else "additional_low_observation_approach"
            else:
                best=category
            sort_by_minimum[label][best]+=1
            if label!="early_incorrect_report":
                routes=DECISIONS/"private/frozen"/case["case"]/"pools_all.json"
                pools=read(routes) if routes.exists() else []
                c=focused[label]
                c["cases"]+=1
                c["admitted_candidate_with_visible_endpoint_or_enroute"]=c.get("admitted_candidate_with_visible_endpoint_or_enroute",0)+int(any(r["any_seen"] or "reached_clear" in r["rows"] for r in pools))
                if best in ("area_at_trigger","exhausted_from_trigger"):
                    c[best]+=1
                elif (best in ("pure_turn","previously_clear_approach","additional_low_observation_approach")
                      or any(r["any_seen"] or "reached_clear" in r["rows"] for r in pools)
                      or case["other_same_prefix"]):
                    c["alternative_with_low_checks_or_paired_success"]+=1
                elif best=="body_witness_only":
                    c["alternative_physically_clear_but_low_veto"]+=1
                else:
                    c["undetermined"]+=1
    assert sum(disjoint.values())==109
    result=dict(by_failure_stage=dict(out),partition=dict(disjoint),least_demanding_tested_evidence=sort_by_minimum,
                focus_with_combined_witnesses=focused)
    (HERE/"reachability_by_stage.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(focused))

if __name__=="__main__":
    main()
