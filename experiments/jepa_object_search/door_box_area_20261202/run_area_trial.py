"""Run the existing white-door report policy with only the box area cap disabled."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "door_positive_report_20261202"))
from trial_entry import ReportAuditAgent, branch


class UncappedDoorAgent(ReportAuditAgent):
    max_door_box_area = None


if __name__ == "__main__":
    ordinal, arm, output = sys.argv[1:]
    assert int(ordinal) == 32 and arm == "uncapped"
    branch.PANEL[32] = 11, 28, "uncredited_white_door"
    branch.PersistentRevisitAgent = UncappedDoorAgent
    branch.run(32, "new", Path(output))
