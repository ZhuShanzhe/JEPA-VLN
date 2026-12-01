"""Use the previous reconstructed-breakpoint runner with exactly one changed policy."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"revisit_breakpoints_20261201"))
import branch
from recovery_agent import RecoveringRevisitAgent


if __name__=="__main__":
    ordinal,arm,output=sys.argv[1:]
    if arm=="visual":
        branch.PersistentRevisitAgent=RecoveringRevisitAgent
    elif arm!="previous":
        raise ValueError("unknown positioning arm")
    branch.run(int(ordinal),"new",Path(output))
