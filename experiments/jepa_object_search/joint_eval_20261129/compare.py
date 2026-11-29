"""Score paired whole-panel performance, prior success retention and prespecified mechanism strata."""
from collections import Counter
from joint_panel import HERE, OLD, pairs, register, read, write


def tally(c,r,trace):
    c["groups"]+=1
    c[r["outcome"]]+=1
    for k in ("actions","bumps","forward","down","ever_clear_level","clear_after_recovery"):
        c[k]+=int(r.get(k,0))
    if "first_recovery_step" in r["low"]:
        c["triggered"]+=1
    if any(trace["posthoc_clear_level"][1:]):
        c["area_after_start"]+=1


def main():
    register()
    targets=read(HERE/"private/prespecified.json")
    names=("all","72","94","triggered","never_triggered","seven","turn","seen_candidate","missing_candidate","old_success")
    groups={s:{name:Counter() for name in ("old","joint","changes")} for s in names}
    counters=Counter()
    prefixes=Counter()
    for key,src,budget in pairs():
        orig=OLD/"private/frozen"/key
        cur=HERE/"private/joint"/key
        a,b=read(orig/"score.json"),read(cur/"score.json")
        ta,tb=read(orig/"trace.json"),read(cur/"trace.json")
        assert len(tb["actions"])-1==b["actions"]<=budget
        assert tb["pitch_deg"][-1]==0 and b["down"]==b["up"] and b["low"].get("probes_on_known_clear",0)==0
        y=a["low"].get("first_recovery_step")
        z=b["low"].get("first_recovery_step")
        assert y==z
        if y is None:
            prefixes["same_full_actions_without_trigger"] += ta["actions"]==tb["actions"]
            assert ta["actions"]==tb["actions"] and a["outcome"]==b["outcome"]
        else:
            prefixes["same_prefix_through_trigger"] += ta["actions"][:z+1]==tb["actions"][:z+1]
            assert ta["actions"][:z+1]==tb["actions"][:z+1]
        sections=["all",key.parts[0],"never_triggered" if y is None else "triggered"]
        if str(key) in targets:
            sections.extend(["seven",targets[str(key)]])
        if a["outcome"]=="correct":
            sections.append("old_success")
        for group in sections:
            table=groups[group]
            tally(table["old"],a,ta)
            tally(table["joint"],b,tb)
            table["changes"][a["outcome"]+"->"+b["outcome"]]+=1
        for k,v in b["low"].items():
            if k!="first_recovery_step" and isinstance(v,(int,float)):
                counters[k]+=v
    assert groups["seven"]["joint"]["groups"]==7 and groups["old_success"]["old"]["groups"]==57
    assert sum(prefixes.values())==166
    write(HERE/"paired.json",dict(groups=groups,paired_prefix=prefixes,policy_counts=counters))
    print({k:(groups[k]["joint"]["correct"],groups[k]["joint"]["ever_clear_level"],groups[k]["joint"]["false"]) for k in names})


if __name__=="__main__":
    main()
