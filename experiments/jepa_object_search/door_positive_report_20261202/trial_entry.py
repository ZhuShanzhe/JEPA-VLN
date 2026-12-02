from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / d) for d in (
    "revisit_breakpoints_20261201", "door_duplicate_review_20261202",
)]
import branch
from duplicate_agent import DuplicateReviewAgent


class ReportAuditAgent(DuplicateReviewAgent):
    def _report_found(self, instance_id=None):
        reference = self._jepa_reference.get(instance_id)
        action = super()._report_found(instance_id)
        if action == 6:
            details = {"jepa_verified": reference is not None}
            if reference is not None:
                source, row, _ = reference
                details.update(source_step=source.step, source_box=row["native"]["bbox"])
            self._door_event(self._last_observation, "door_positive_report_emitted", **details)
        return action


if __name__ == "__main__":
    ordinal, arm, output = sys.argv[1:]
    cut = int(os.environ["DOOR_POSITIVE_CUT"])
    budget = int(os.environ["DOOR_POSITIVE_BUDGET"])
    name = f"report_{cut+1}" if budget == 28 else f"report_{cut+1}_one"
    assert int(ordinal) == 32 and arm == name and 0 <= cut <= 272 and budget in (1, 28)
    branch.PANEL[32] = cut, budget, "uncredited_white_door"
    branch.PersistentRevisitAgent = ReportAuditAgent
    branch.run(32, "new", Path(output))
