import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from replay_visual import HERE,evaluate,cases
from shadow import ShadowClaimControl


if __name__=="__main__":
    os.umask(0o077)
    with TemporaryDirectory(dir=HERE) as tmp:
        gate=ShadowClaimControl()
        class Hook:
            def evaluate(self,agent,obs,node):
                agent.output_dir=tmp
                return gate.evaluate(agent,obs,node)
        observer=Hook()
        try:
            results=[r for pf in cases("dev") for r in evaluate(pf,observer)["rows"]]
        finally:gate.close()
        log=[json.loads(s) for s in (Path(tmp)/"claim_control_vision_shadow.jsonl").read_text().splitlines()]
        assert len(log)==len(results)==3
        assert all(r["decision"]=="allow" and a["applied_decision"]=="allow" for r,a in zip(results,log))
        assert [r["step"] for r in log if r["recommendation"]=="reobserve"]==[82]
        out=dict(actual_replayed_opportunities=3,recommendations_recorded=3,suggested_review=1,applied_holds=0,
                 native_correct_report_opportunities_preserved=sum(r["new"]>0 for r in results))
        (HERE/"shadow_contract.json").write_text(json.dumps(out,indent=2))
        print(out)
