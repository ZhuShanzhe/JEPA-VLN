from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "revisit_breakpoints_20261201"))
import branch
from duplicate_agent import ArchivedDuplicateReviewAgent, DuplicateReviewAgent


if __name__ == "__main__":
    ordinal, arm, output = sys.argv[1:]
    assert int(ordinal) == 32
    cut, _, label = branch.PANEL[32]
    branch.PANEL[32] = cut, 28, label
    branch.PersistentRevisitAgent = {
        "duplicate_review": DuplicateReviewAgent,
        "archived_conflict": ArchivedDuplicateReviewAgent,
    }[arm]
    branch.run(32, "new", Path(output))
