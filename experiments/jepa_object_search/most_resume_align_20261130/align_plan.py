"""Keep reacquisition rotations separate from path progress and re-align before translation."""
import math
from resume_plan import RouteLease,MAX_POSITION_ERROR_M,MAX_HEADING_ERROR,TURN


class AlignmentLease(RouteLease):
    def __init__(self,*args):
        super().__init__(*args)
        self.scan_offset=0
        self.role=None

    def issued(self,step,action,role="plan"):
        if role not in ("plan","scan","align"):raise ValueError("Unknown physical action role")
        if role!="plan" and action not in (2,3):raise ValueError("Recovery movements must be rotations")
        super().issued(step,action)
        self.role=role

    def observe_actual(self,step,actual,bump):
        if step==self.last_step:return
        if (step==self.last_step+1 and self.last_issued==actual and self.role in ("scan","align")
                and actual in (2,3) and not self.invalid):
            if (self.role=="scan" and self.scan_offset==0 and self.actual_index<len(self.actions)
                    and actual==self.actions[self.actual_index]):
                # A scan can coincide with the next *turn*. A later measurement is still required.
                self.actual_index+=1
            else:
                self.scan_offset+=1 if actual==2 else -1
            self.last_issued=None
            self.last_step=step
        else:
            super().observe_actual(step,actual,bump)
        self.role=None

    def verify(self,pose,scale):
        if self.invalid:return self.invalid
        if not all(math.isfinite(v) for v in (*pose,scale)) or scale<=0:return "unreliable_metric_pose"
        if abs(scale/self.scale-1)>.02:return "scale_changed"
        x,y,h=self.poses[self.actual_index]
        if math.hypot(pose[0]-x,pose[1]-y)*scale>MAX_POSITION_ERROR_M:return "position_deviated"
        if abs(math.remainder(pose[2]-(h+self.scan_offset*TURN),math.tau))>MAX_HEADING_ERROR:
            return "heading_deviated"
        self.index=self.actual_index
        if self.scan_offset:return "align_to_waypoint_prefix"
        self.missing=0
        return None
