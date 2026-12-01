"""Replay the same navigation breakpoint with evidence recovery enabled."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"revisit_breakpoints_20261201"))
import branch
from evidence_agent import InstanceEvidenceAgent


if __name__=="__main__":
    ordinal,arm,output=sys.argv[1:]
    assert arm=="guarded_inputs"
    branch.PersistentRevisitAgent=InstanceEvidenceAgent
    branch.run(int(ordinal),"new",Path(output))
