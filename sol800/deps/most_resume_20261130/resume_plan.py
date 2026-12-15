"""Measured acknowledgement of a committed route in MOST-Nav map coordinates."""
import math


TURN=math.pi/6
FORWARD_M=.25
MAX_POSITION_ERROR_M=.115
MAX_HEADING_ERROR=math.radians(12)
MAX_SCAN_ACTIONS=2


def moved(pose,action,scale):
    x,y,h=pose
    if action==1:return (x+FORWARD_M*math.cos(h)/scale,y+FORWARD_M*math.sin(h)/scale,h)
    if action in (2,3):return (x,y,h+(TURN if action==2 else -TURN))
    raise ValueError("Unknown planar primitive")


class RouteLease:
    def __init__(self,step,pose,scale,actions,goal,family,deadline):
        if not actions or any(a not in (1,2,3) for a in actions):raise ValueError("Invalid primitive list")
        if not (scale>0 and all(math.isfinite(v) for v in (*pose,scale,*goal))):
            raise ValueError("Invalid metric waypoint")
        self.actions=tuple(actions)
        self.scale=float(scale)
        self.goal=tuple(goal)
        self.source_point=None
        self.family=family
        self.deadline=int(deadline)
        self.poses=[tuple(pose)]
        for action in self.actions:self.poses.append(moved(self.poses[-1],action,scale))
        self.index=0
        self.actual_index=0
        self.last_step=int(step)
        self.last_issued=None
        self.last_turn=None
        self.missing=0
        self.invalid=None

    def issued(self,step,action):
        if step!=self.last_step:raise ValueError("Action issued outside acknowledged observation")
        self.last_issued=int(action)
        if action in (2,3):self.last_turn=action

    def observe_actual(self,step,actual,bump):
        if step==self.last_step:return
        if step!=self.last_step+1:self.invalid="unobserved_action_gap"
        elif self.last_issued is None or actual!=self.last_issued:self.invalid="outer_action_differed"
        elif actual==1 and bump:self.invalid="physical_collision"
        elif self.actual_index>=len(self.actions) or actual!=self.actions[self.actual_index]:
            self.invalid="scan_left_planned_prefix"
        else:self.actual_index+=1
        self.last_step=int(step)
        self.last_issued=None

    def verify(self,pose,scale):
        if self.invalid:return self.invalid
        if not all(math.isfinite(v) for v in (*pose,scale)) or scale<=0:return "unreliable_metric_pose"
        if abs(scale/self.scale-1)>.02:return "scale_changed"
        x,y,h=self.poses[self.actual_index]
        if math.hypot(pose[0]-x,pose[1]-y)*scale>MAX_POSITION_ERROR_M:
            return "position_deviated"
        if abs(math.remainder(pose[2]-h,math.tau))>MAX_HEADING_ERROR:
            return "heading_deviated"
        self.index=self.actual_index
        self.missing=0
        return None

    def scan(self,native_action):
        # No WAIT primitive. Only rotate the body on the spot. A scan is charged as an
        # action and cannot advance the *confirmed* cursor without a later metric pose.
        if self.missing>=MAX_SCAN_ACTIONS or self.invalid:return None
        self.missing+=1
        next_action=self.actions[self.actual_index] if self.actual_index<len(self.actions) else None
        if next_action in (2,3):return next_action
        return self.last_turn or (native_action if native_action in (2,3) else 2)
