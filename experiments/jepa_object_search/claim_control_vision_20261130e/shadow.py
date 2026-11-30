"""Log source-evidence diagnostics while always retaining the native report path."""
import json
from pathlib import Path
from visual_gate import ClaimControlVision


class ShadowClaimControl:
    def __init__(self,device="cuda"):
        self.verifier=ClaimControlVision(device)

    def evaluate(self,agent,obs,node):
        result=self.verifier.evaluate(agent,obs,node)
        row=dict(step=int(obs.step_count),instance=int(node.iid),mode="shadow",applied_decision="allow",
                 recommendation=result["decision"],reason=result["reason"],evidence=result["evidence"])
        output=getattr(agent,"output_dir",None)
        if output:
            try:
                with (Path(output)/"claim_control_vision_shadow.jsonl").open("a",encoding="utf-8") as fp:
                    fp.write(json.dumps(row)+"\n")
            except OSError as exc:
                row["log_error"]=type(exc).__name__
                reporter=getattr(agent,"_log_event",None)
                if callable(reporter):reporter("Visual shadow log unavailable: "+type(exc).__name__)
        return dict(decision="allow",reason="shadow_only",evidence=row)

    def close(self):
        self.verifier.close()
