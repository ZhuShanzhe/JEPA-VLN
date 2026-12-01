"""Per-receipt accounting for the paired native and fixed-horizon study."""
from common import HERE,digest,evidence,lines,put,read,receipt_for


def visible_by(first,t):
    return first is not None and first<=t


def count_before(firsts,cutoff):
    return sum(t is not None and t<cutoff for t in firsts.values())


def analyze(profile,c):
    n=c["ordinal"];r,path,ep=evidence(profile,c);origin=receipt_for(profile,c)
    audit=read(HERE/f"private/{profile}/case_{n}.json")
    assert digest(origin)==audit["receipt_sha256"] and audit["result_sha256"]==r["result_sha256"]
    ids=set(ep["paper"]["episode_definition"]["target_object_ids"])
    first_near={int(k):v for k,v in audit["first_near"].items()}
    final_only=set(audit["terminal_only"])
    assert set(first_near).isdisjoint(final_only) and set(first_near)|final_only==set(ep["approached_target_ids"])
    assert {int(k) for k in audit["target_vis"]}==ids
    any_frame={i:audit["target_vis"][str(i)]["any"] for i in ids}
    moderate={i:audit["target_vis"][str(i)]["moderate"] for i in ids}
    report_first={};on_frame={};events=ep["report_events"];quota=c["quota"]
    official_quota=None;tp=fp=over=outside=dual=new_reports=0;mr=on=unknown=unresolved=0
    for e in events:
        t=e["step"];new=set(e["new_targets"]);near=set(e["near_targets"]);frame=audit["frames"][str(t)]
        assert new==near-set(report_first) and near<=ids
        assert all(first_near[i]<=t for i in new)
        assert bool(e["is_true_positive"])==bool(new)
        tp+=len(new);fp+=int(e["is_false_positive"])
        outside+=not near;over+=len(e.get("over_quota_targets",[]));dual+=bool(e["is_false_positive"] and (near-set(e["new_targets"])))
        new_reports+=bool(new);unresolved+=not frame["aligned"]
        for i in new:
            report_first[i]=t
            current=frame["pixels"][str(i)]>0 if frame["aligned"] else None
            on_frame[i]=current
            mr+=visible_by(moderate[i],t);on+=current is True;unknown+=current is None
        if len(report_first)>=quota and official_quota is None:official_quota=t
    assert set(report_first)==set(ep["reached_targets"]) and len(report_first)==ep["found_count"] and tp==ep["true_positive_count"]
    assert outside+over==ep["false_positive_count"] and bool(len(report_first)>=quota)==bool(ep["success"])
    assert official_quota==ep["all_required_found_step"]
    steps=ep["steps_taken"]
    claim_steps=sorted(v["step"] for v in ep["paper"]["agent_trace"]["final_memory"]["report_claims"])
    acts={e["step"] for e in events}
    assert all(t in acts for t in claim_steps)
    internal_quota=claim_steps[quota-1] if len(claim_steps)>=quota else None
    kth_report=events[quota-1]["step"] if len(events)>=quota else None
    log=path.parent/"agent/fixed_budget.jsonl"
    events_fixed=lines(log) if profile.startswith("fixed_") and log.is_file() else []
    if not profile.startswith("fixed_"):assert not log.exists()
    intercepts=[x for x in events_fixed if x.get("event") in {"native_quota_finish_suppressed","explicit_finish_replaced"}]
    assert all(0<=x["step"]<steps and ep["paper"]["steps"][x["step"]]["action"]!=0 for x in intercepts if x["step"]<steps-1)
    first_stop=min((x["step"] for x in intercepts),default=None)
    # At suppressed STOP t, a historical policy would have issued 0 on the same input.
    # The replacement action at t and every following action are excluded from that prefix.
    cutoff=steps if first_stop is None else first_stop
    prefix_claims=count_before(report_first,cutoff)
    public_label={i:f"T{k:02d}" for k,i in enumerate(sorted(ids),1)}
    def first_additional(boundary):
        if boundary is None:return None
        step=min((t for t in report_first.values() if t>=boundary),default=None)
        if step is None:return None
        return {"step":step,"targets":sorted(public_label[i] for i,t in report_first.items() if t==step)}
    per_instance={str(i):dict(first_any_pixels=any_frame[i],second_qualifying_moderate_frame=moderate[i],
        first_actionable_near=first_near.get(i),terminal_only=i in final_only,
        first_credit=report_first.get(i),pixels_at_first_credit=on_frame.get(i),
        moderate_before_or_at_credit=visible_by(moderate[i],report_first[i]) if i in report_first else None) for i in ids}
    put(HERE/f"private/{profile}/instances_{n}.json",dict(result_sha256=r["result_sha256"],targets=per_instance,
        native_suppression_or_explicit_finish_steps=[{"step":x["step"],"event":x["event"]} for x in intercepts]))
    return dict(steps=steps,termination=ep["paper"]["completion"]["termination_reason"],quota=quota,annotated=len(ids),
        credited=len(report_first),capped_credited=min(len(report_first),quota),official_success=bool(ep["success"]),
        actionable_near=len(first_near),terminal_only=len(final_only),any_along=count_before(any_frame,steps),
        moderate_along=count_before(moderate,steps),credited_precredit_moderate=mr,
        credited_precredit_any=sum(visible_by(any_frame[i],t) for i,t in report_first.items()),
        credited_seen_on_frame_lower=on,credited_seen_on_frame_upper=on+unknown,
        at_least_one_prior_moderate_without_credit=sum(moderate[i] is not None and i not in report_first for i in ids),
        reports=len(events),reports_adding_new=new_reports,official_tp=tp,official_fp=ep["false_positive_count"],
        official_repeat=ep["repeat_report_count"],official_fp_events=fp,events_fp_with_previously_credited=dual,
        no_nearby_report=outside,over_quota_claims=over,unresolved_report_frames=unresolved,
        kth_emitted_report_step=kth_report,kth_recorded_claim_step=internal_quota,official_quota_step=official_quota,
        additional_after_kth_claim=None if internal_quota is None else sum(t>internal_quota for t in report_first.values()),
        first_additional_after_kth_claim=first_additional(None if internal_quota is None else internal_quota+1),
        first_suppressed_stop_step=first_stop,same_path_prefix_credit=prefix_claims if first_stop is not None else None,
        additional_after_suppressed_stop=len(report_first)-prefix_claims if first_stop is not None else None,
        first_additional_after_suppressed_stop=first_additional(first_stop),
        controlled_prefix_before_quota_prompt_changes=(first_stop is not None and (internal_quota is None or first_stop<=internal_quota+1)),
        intercepted_opportunities=len({x["step"] for x in intercepts}))


def paired(c,before,after):
    n=c["ordinal"]
    left=read(HERE/f"private/{before}/instances_{n}.json")["targets"];right=read(HERE/f"private/{after}/instances_{n}.json")["targets"]
    assert left.keys()==right.keys()
    a={i for i in left if left[i]["first_credit"] is not None};b={i for i in right if right[i]["first_credit"] is not None}
    return dict(both=len(a&b),only_before=len(a-b),only_after=len(b-a))
