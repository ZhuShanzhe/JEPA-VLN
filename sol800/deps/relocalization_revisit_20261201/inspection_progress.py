"""Keep an inspection waypoint across a short localization gap."""
from dataclasses import dataclass
import math


TURN=math.pi/6


@dataclass
class InspectionProgress:
    episode: str
    instance: int
    scale: float
    epoch: int
    step: int
    pose: tuple
    remaining: tuple
    expected: tuple
    last_action: int
    scans: int=0

    @classmethod
    def issued(cls,episode,iid,epoch,step,pose,scale,action,remaining):
        x,y,yaw=map(float,pose)
        if action==1:
            expected=(x+.25*math.cos(yaw)/scale,y+.25*math.sin(yaw)/scale,yaw)
        else:
            expected=(x,y,yaw+(TURN if action==2 else -TURN))
        return cls(episode,iid,scale,epoch,step,(x,y,yaw),tuple(remaining),expected,action)

    def scan(self,step,previous,contact):
        """Use only a stationary scan until a newly measured pose is available."""
        if self.scans>=2 or contact or step!=self.step+1 or previous!=self.last_action:
            return None
        action=3 if self.last_action==2 else 2
        self.step=step
        self.last_action=action
        self.scans+=1
        return action

    def resume(self,step,previous,contact,pose,scale,epoch,budget):
        if (contact or step!=self.step+1 or previous!=self.last_action or epoch!=self.epoch
                or abs(scale/self.scale-1)>.02):
            return None
        # Recovery scans are stationary. A verified return to the saved
        # position lets us align to the original post-action heading.
        if math.dist(pose[:2],self.expected[:2])*scale>.115:
            return None
        delta=math.remainder(self.expected[2]-pose[2],math.tau)
        turns=round(delta/TURN)
        if abs(delta-turns*TURN)>math.radians(12) or abs(turns)>2:
            return None
        correction=(2 if turns>0 else 3,)*abs(turns)
        remaining=correction+self.remaining
        return remaining if len(remaining)<=budget else None
