"""Aggregate same-run diagnostics, without releasing case-level paths or reference masks."""
from collections import Counter, defaultdict
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    grouped=defaultdict(Counter)
    ref=HERE.parent/"blocked_eval_20261129/private/frozen"
    for f in sorted((HERE/"private/frozen").glob("*/*/*/decisions.json")):
        d=f.parent
        origin=ref/d.relative_to(HERE/"private/frozen")
        read=lambda p:json.loads(p.read_text())
        r=read(d/"score.json"); trace=read(d/"trace.json")
        assert r==read(origin/"score.json") and trace==read(origin/"trace.json")
        assert r["outcome"]!="correct"
        nodes=read(f)
        l=r["low"]
        after=r["clear_after_recovery"]
        key="area_met" if after else ("no_selected" if not l.get("recovery_waypoints") else
            "none_reached" if not l.get("recovery_reached") else "reached_small_or_hidden")
        categories=[key]
        if not r["ever_clear_level"]:
            categories.append("never_area/"+key)
        for category in categories:
            g=grouped[category]
            g["episodes"]+=1; g[r["outcome"]]+=1
            g["already_area_at_or_before_trigger"]+=any(trace["posthoc_clear_level"][:l["first_recovery_step"]+1])
            g["budget_ended"]+=r["status"]=="budget_exhausted"
            g["had_later_prefix_veto"]+=l.get("recovery_prefix_rejected",0)>0
            g["repeated_block_events"]+=l.get("recovery_triggers",0)>1
            g["forward_stalled_any"]+=r["bumps"]>0
            g["forward_stalled_after"]+=any(trace["bumps"][l["first_recovery_step"]+1:])
            if not nodes:
                g["never_asked_for_candidates"]+=1
            elif not any(n["reasons"].get("enumerated",0) for n in nodes):
                g["no_grid_route_enumerated_anytime"]+=1
            elif not any(n.get("geometry",0) for n in nodes):
                g["all_geometric_routes_filtered"]+=1
            elif not any(n.get("checked_ok",0) for n in nodes):
                g["all_reviewed_prefixes_vetoed"]+=1
            else:
                g["passed_initial_checker"]+=1
            for name in ("visited","excluded_goal","known_low_obstacle","already_inspected_unknown","insufficient_budget"):
                g["any_filter_"+name]+=any(n["reasons"].get(name,0)>0 for n in nodes)
            if not after and l.get("recovery_waypoints",0):
                pool=read(d/"pool.json")
                vals=pool["rows"]
                g["first_pool_episodes"]+=1
                g["first_pool_routes"]+=len(vals)
                g["one_or_more_verified_clear"]+="reached_clear" in vals
                g["one_or_more_reachable"]+=any(x.startswith("reached") for x in vals)
                g["chosen_verified_clear"]+=pool["chosen"]=="reached_clear"
                g["better_alternative_certified"]+=pool["chosen"]!="reached_clear" and "reached_clear" in vals
                g["chosen_"+pool["chosen"]]+=1
                pools=read(d/"pools_all.json")
                g["all_pool_decisions"]+=len(pools)
                g["all_pool_routes"]+=sum(len(p["rows"]) for p in pools)
                g["pool_ever_clear_along_or_end"]+=any(p["any_seen"] for p in pools)
                g["pool_ever_clear_at_end"]+=any("reached_clear" in p["rows"] for p in pools)
                g["chosen_ever_clear_along_or_end"]+=any(p["chosen_seen"] for p in pools)
                g["missed_ranking_opportunity"]+=any(p["any_seen"] and not p["chosen_seen"] for p in pools)
    assert sum(v["episodes"] for k,v in grouped.items() if "/" not in k)==77
    out=dict(protocol="77 failed after a logged real blockage on the primary frozen-weight arm. "
             "Navigation, primitive sequences, contact, pitch, post-hoc visibility flags and scores reproduced exactly. "
             "Terminal visibility measured by same-instance pixel area >=369. In the no-later-clear selected subset "
             "replay all initially admitted actions for the first selected waypoint, with live physics and unchanged "
             "low-memory footprint checks including charged camera scans. Endpoint-only, conditional on following "
             "that plan; downstream two-forward learned rechecks, new goal selection and reports intentionally omitted. "
             "These conditional witnesses do not establish an online completion, and limited first-pool negatives "
             "do not establish impossible geometry. 'never_area/' rows overlap the main categories.",
             counts=grouped)
    (HERE/"decision_summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(grouped))


if __name__=="__main__":
    main()
