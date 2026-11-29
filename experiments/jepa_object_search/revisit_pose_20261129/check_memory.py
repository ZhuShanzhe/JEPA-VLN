import math
import numpy as np
from view_memory import ViewMemory


def check():
    p=np.array([0.,0.])
    m=ViewMemory([p],[math.radians(179)],[(p+2,None)])
    exact,_=m.similarity(p,math.radians(-180))
    assert exact
    near,affinity=m.similarity(p+np.array([.1285,0]),math.radians(179))
    assert not near and 0.<affinity<1.
    other,affinity=m.similarity(p,math.radians(120))
    assert not other and affinity==0.
    assert not m.similarity(p+2,0.)[0]


if __name__=="__main__":
    check()
