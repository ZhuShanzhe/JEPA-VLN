"""Run the integrated policy unchanged and record which optional branches actually execute."""
import json
from pathlib import Path
from agent import OpeningAndVerificationAgent


class TracedOpeningAndVerificationAgent(OpeningAndVerificationAgent):
    def _branch_event(self,obs,stage,**fields):
        if getattr(self,"output_dir",None):
            row=dict(step=int(obs.step_count),stage=stage,**fields)
            with (Path(self.output_dir)/"actual_branches.jsonl").open("a") as f:
                f.write(json.dumps(row)+"\n")

    def _verification_view_action(self,obs,node):
        action=super()._verification_view_action(obs,node)
        self._branch_event(obs,"verification_view",action=action)
        return action

    def _activate_frontier(self,obs,cluster,source):
        ret=super()._activate_frontier(obs,cluster,source)
        if cluster.get("reason")=="opening_reinspection":
            self._branch_event(obs,"opening_activation",
                               active=getattr(self,"_opening_active",None) is not None)
        return ret
