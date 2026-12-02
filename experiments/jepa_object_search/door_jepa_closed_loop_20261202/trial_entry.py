from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"revisit_breakpoints_20261201"))
import branch
from jepa_door_agent import JepaDoorAgent

if __name__=="__main__":
    ordinal,arm,output=sys.argv[1:]
    assert int(ordinal)==32 and arm=="jepa_identity"
    cut,_,label=branch.PANEL[32]
    branch.PANEL[32]=cut,28,label
    branch.PersistentRevisitAgent=JepaDoorAgent
    branch.run(32,"new",Path(output))
