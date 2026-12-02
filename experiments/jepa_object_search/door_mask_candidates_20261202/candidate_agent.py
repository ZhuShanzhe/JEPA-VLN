"""Full-image alternative and native mask overlap inside the tiered policy."""
from functools import partial
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'door_confidence_20261202'))
from tiered_agent import TieredDoorAgent,branch
from door_perception import choose,make_candidates
from overlap import same_region


class MaskCandidateAgent(TieredDoorAgent):
    select_regions=staticmethod(partial(choose,full_image=True))
    refine_regions=staticmethod(partial(make_candidates,same_region=same_region))


if __name__=='__main__':
    ordinal,arm,output=sys.argv[1:]
    assert int(ordinal)==32 and arm=='mask_candidates'
    branch.PANEL[32]=11,28,'white_door_mask_candidates'
    branch.PersistentRevisitAgent=MaskCandidateAgent
    branch.run(32,'new',Path(output))
