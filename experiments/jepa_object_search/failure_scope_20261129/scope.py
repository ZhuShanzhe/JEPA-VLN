"""Join episode outcomes, alternative controllers with the same prefix and offline verifier checks."""
from collections import Counter, defaultdict
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT/"blocked_eval_20261129/private"


def read(p):
    return json.loads(p.read_text())


def main():
    categories = defaultdict(Counter)
    evidence = defaultdict(Counter)
    totals = Counter()
    per_case = []
    for p in sorted((DATA/"frozen").glob("*/*/*/score.json")):
        case = p.parent.relative_to(DATA/"frozen")
        score, trace = read(p), read(p.parent/"trace.json")
        frame_path = HERE/"private_frames"/case.parent/(case.name+".json")
        detail = read(frame_path)
        totals[score["outcome"]]+=1
        if score["outcome"]=="correct":
            continue
        low=score["low"]
        t=low.get("first_recovery_step")
        if t is None:
            stage="recovery_not_triggered"
        elif score["outcome"]=="false":
            stage="early_incorrect_report"
        elif score["clear_after_recovery"]:
            stage="qualifying_size_unreported"
        elif not low.get("recovery_waypoints",0):
            stage="no_alternate_selected"
        elif not low.get("recovery_reached",0):
            stage="selected_not_reached"
        else:
            stage="arrived_without_qualifying_size"
        categories[stage][score["outcome"]]+=1
        field=("verifier_never_received_large_target" if not detail.get("area_frames",0) else
               "no_proposed_box_on_large_target" if not detail.get("proposed_frames",0) else
               "no_box_met_scoring_on_large_target" if not detail.get("qualified_frames",0) else
               "scoring_box_at_multiple_positions" if detail.get("two_displaced_qualified") else
               "scoring_box_without_verified_view_separation")
        evidence[stage][field]+=1
        paired=[]
        if t is not None:
            for arm in ("trained","control_replay"):
                d=DATA/arm/case
                other=read(d/"score.json")
                if other["outcome"]=="correct" and other["actions"]>t:
                    actions=read(d/"trace.json")["actions"]
                    if trace["actions"][:t+1]==actions[:t+1]:
                        paired.append(arm)
            if paired:
                evidence[stage]["other_policy_correct_after_identical_prefix"]+=1
        per_case.append(dict(case=str(case),stage=stage,boxes=field,other_same_prefix=paired))
    assert sum(totals.values())==166
    assert sum(sum(v.values()) for v in categories.values())==len(per_case)==109
    (HERE/"private_classification.json").write_text(json.dumps(per_case))
    result=dict(default_policy="frozen", totals=dict(totals),categories=categories,evidence=evidence,
                frame_protocol="Physical replay verified all 166 original first accept steps, outcomes and bumps. "
                "Box quality is scored after replay against the requested instance on the actual horizontal frames processed by the verifier. "
                "After trigger uses t > first_recovery_step. View separation uses the auxiliary verifier displacement setting; it does not prove anchor validity.")
    (HERE/"classification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    main()
