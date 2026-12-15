"""A frozen candidate menu conditioned on the current RGB-box depth."""
import math


def turns(n):
    n=(int(n)+6)%12-6
    return (2,)*n if n>=0 else (3,)*(-n)


def menu(anchor):
    out=[]
    # Move first, then face the point estimated from the original box.
    for side in (0,-1,1,-2,2,-3,3):
        for steps in (2,4,7):
            yaw=side*math.pi/6
            dx=-.25*steps*math.sin(yaw)
            dz=.25*steps*math.cos(yaw)
            bearing=math.atan2(-(anchor[0]-dx),anchor[2]-dz)
            for offset in (0,-1,1):
                plan=turns(side)+(1,)*steps+turns(round((bearing-yaw)/(math.pi/6))+offset)
                if len(plan)<=14 and plan not in out:out.append(plan)
    return out
