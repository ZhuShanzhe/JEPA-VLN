from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"revisit_breakpoints_20261201"))
import branch
from color_revisit_agent import ColorRevisitAgent

if __name__=="__main__":
    ordinal,arm,output=sys.argv[1:]
    assert int(ordinal)==32 and arm in ("color_revisit","archived_conflict")
    cut,_,label=branch.PANEL[32]
    branch.PANEL[32]=cut,28,label
    agent=ColorRevisitAgent
    if arm=="archived_conflict":
        from conflict_replay import ArchivedConflictAgent
        agent=ArchivedConflictAgent
    branch.PersistentRevisitAgent=agent
    branch.run(32,"new",Path(output))
