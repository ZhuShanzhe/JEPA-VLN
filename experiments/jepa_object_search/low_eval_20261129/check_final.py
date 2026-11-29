"""Verify release fingerprints, first-report accounting and measured camera costs for all arms."""
import hashlib
import json
from pathlib import Path
from low_panel import HERE,ROOT,RUNS,MODES,FINAL,read,tasks


def check():
    if not FINAL:raise RuntimeError("Select the frozen release with LOW_EVAL_REVISION=final")
    frozen=read(HERE/"final_panel_design.json")
    for name,h in frozen["sha256"].items():
        if not name.startswith("tasks_"):
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    result={}
    for suite in ("72","94"):
        totals={}
        for arm in MODES:
            count=0
            down=0
            for i in range(3):
                house,items=tasks(suite,i)
                for idx,_,budget in items:
                    r=read(RUNS/suite/arm/house/idx/"score.json")
                    assert 0<=r["bumps"]<=r["forward"]<=r["actions"]<=budget
                    assert r["down"]==r["up"]==r["low"].get("new_probe_pairs",0)
                    if arm in ("level_only","grid","passive"):
                        assert r["down"]==0
                    if arm in ("cached_pitch","cost_aware"):
                        assert r["low"].get("probes_on_known_clear",0)==0
                    if arm!="grid":
                        assert r["bumps"]==r["low"].get("forward_stalls",0)
                    if arm=="grid":
                        prior=read(HERE/"private_runs"/suite/arm/house/idx/"score.json")
                        assert prior==r
                    count+=1;down+=r["down"]
            assert count==int(suite)
            totals[arm]=dict(complete=count,physical_tilt_pairs=down)
        result[suite]=totals
    (HERE/"final_acceptance.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)

if __name__=="__main__":check()
