import numpy as np
from branch_geometry import ExitMemory
from level_branches import SupportMap

def unit_test():
    m=SupportMap()
    flat={(x,y) for x in range(-8,9) for y in range(-2,21)}
    m.layer=dict(height=0., flat=flat.copy(),lower=set(),visits={(0,0)},ground={k:0. for k in flat})
    pose=(0.,0.,0.)
    assert not m.descent_ahead(pose,[1]*8)
    m.layer['flat']={p for p in flat if p[1]<8}
    m.layer['lower']={(x,y) for x in range(-3,4) for y in range(9,18)}
    m.layer['ground']={p:(-.32 if p in m.layer['lower'] else 0.) for p in flat}
    assert m.descent_ahead(pose,[1]*6) and not m.descent_ahead(pose,[2,2,2,1,1])
    m.layer['ground']={p:-.19 for p in flat}
    assert not m.descent_ahead(pose,[1]*6)
    merged=m.supported_cells({(0,2):3,(1,2):4,(0,12):3,(20,0):1,(0,3):1})
    assert merged[(0,2)]==3 and merged[(1,2)]==4 and merged[(0,12)]==4
    assert (20,0) not in merged and (0,3) not in merged
    assert m.alternative(ExitMemory(),{},pose,.1,5,40,np.array([1.,1.])) is None
    print('geometry invariant checks pass',flush=True)

if __name__=="__main__":
    unit_test()
