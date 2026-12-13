"""Follow discrete headings and review the active registered instance en route."""
from hashlib import sha256
import math
from unittest.mock import patch

import cv2
import numpy as np

from metric_instance_geometry import camera_coordinates, camera_matrix
from native_metric_anchor import make_instance_visual_reference
from obstacle_detour import clearance_patch, swept_state

FORWARD_LIMIT_DEG = 16.
TURN_STEP_DEG = 30.
FORWARD_M = .25
REVIEW_DEPTH_M = 2.15
MOVE, LEFT, RIGHT = 1, 2, 3


def heading_error(follower):
    # Native next_action has already removed reached intermediate waypoints.
    waypoint = follower.path[0]
    direction = math.atan2(waypoint[1]-follower.y, waypoint[0]-follower.x)
    return math.degrees((direction-follower.yaw+math.pi) % math.tau-math.pi)


def choose_heading(error, proposed, current, alternate, reversing):
    """Compare the next physical forward sweep when two headings bracket a route."""
    turn = LEFT if error > 0 else RIGHT
    if proposed not in (MOVE, LEFT, RIGHT):
        return proposed
    if abs(error) > FORWARD_LIMIT_DEG:
        return proposed
    near_tie = abs(error) >= TURN_STEP_DEG-FORWARD_LIMIT_DEG
    if near_tie and alternate == "clear" and current != "clear":
        return turn
    if current == "clear" or (current == "unknown" and alternate != "clear"
                              and proposed == MOVE and not reversing):
        return MOVE
    if near_tie and current == "blocked" and alternate == "blocked":
        return None
    if near_tie and reversing and alternate != "clear":
        return None
    if current == "blocked":
        return None
    return proposed


def current_evidence(agent, obs, cid, node):
    odometry = agent._metric_instance_camera
    live = odometry.frames.get(int(obs.step_count))
    anchor = agent._metric_instance_anchors.get(cid)
    if anchor is None or live is None or anchor.component != live.component:
        return None, "missing_aligned_view"
    saved=getattr(agent,"_metric_instance_visual_refs",{}).get(cid)
    if saved is None:
        source=odometry.frames.get(anchor.source_step)
        if source is not None:
            saved=make_instance_visual_reference(source,agent._metric_instance_inputs[cid][2])
    if saved is None or live.bundle.step <= saved[0]:
        return None, "missing_source_or_new_view"
    ray = camera_coordinates(live.pose, anchor.point)
    if not np.isfinite(ray).all() or not .30 < ray[2] <= REVIEW_DEPTH_M or np.linalg.norm(ray) > 2.35:
        return None, "outside_review_range"
    image = live.bundle.rgb
    h,w = image.shape[:2]
    x,y = (camera_matrix(live.bundle.hfov) @ ray)[:2]/ray[2]
    if not (14 < x < w-14 and 14 < y < h-14):
        return None, "target_outside_camera"
    ix,iy = int(x),int(y)
    depth = live.bundle.metric_depth()[iy-13:iy+14,ix-13:ix+14]
    support = np.isfinite(depth) & (np.abs(depth-ray[2]) < max(.16,ray[2]*.13))
    if np.count_nonzero(support) < 18:
        return None, "target_depth_not_supported"
    # The original region is evidence for identity. The current crop is a
    # proposal around the depth-supported bearing, not a new detection.
    stored=[]
    for packet in saved[1]:
        frame=cv2.imdecode(np.frombuffer(packet,np.uint8),cv2.IMREAD_COLOR)
        if frame is None:
            return None,"invalid_stored_visual_reference"
        stored.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    original_view,original=stored
    margin = min(135,max(64,int(125/ray[2])))
    nearby = image[max(0,iy-margin):min(h,iy+margin),max(0,ix-margin):min(w,ix+margin)]
    if original.size == 0 or nearby.size == 0:
        return None, "empty_review_crop"
    return dict(node=node, cid=cid, image=image, original_view=original_view,
                original_crop=original, current_crop=nearby, range_m=float(np.linalg.norm(ray)),
                support=int(support.sum()), pixel=[ix,iy]), "evidence_ready"


class ObservedReport:
    def _forward_sweep(self, obs, follower, relative):
        # ObstacleDetour stores prior blocked headings in the live release.
        depth = getattr(obs,"depth",None)
        if depth is None:
            return "unknown"
        cells = clearance_patch(
            np.asarray(depth)*self._obstacle_depth_factor,self._obstacle_camera_height,
            math.radians(self._obstacle_down),self._room_camera_hfov,
            self._obstacle_body_radius,self._obstacle_body_height)
        check = getattr(self,"_can_move_heading",None)
        state = check(obs,cells,relative) if check is not None and hasattr(self,"_blocked_headings") else swept_state(cells,relative)
        grid = self.grid
        if state != "unknown" or grid is None:
            return state
        yaw = follower.yaw+relative*math.radians(TURN_STEP_DEG)
        start = (follower.x,follower.y)
        distance = FORWARD_M/follower.scale
        end = (start[0]+math.cos(yaw)*distance,start[1]+math.sin(yaw)*distance)
        return "clear" if grid.line_of_sight(start,end) else "unknown"

    def _resolve_repeated_heading(self,obs,error,current,alternate):
        history = getattr(self,"_heading_history",None)
        if not history or len(history["views"])!=2 or len(history["turns"])<2:
            return None
        if history["asked"]:
            return MOVE if history["committed"]==history["side"] and current=="clear" else None
        first,second = history["turns"][-2:]
        if first==second or abs(error)<TURN_STEP_DEG-FORWARD_LIMIT_DEG:
            return None
        legal = {}
        if current=="clear":
            legal["current"] = MOVE
        if alternate=="clear":
            legal["other"] = LEFT if error>0 else RIGHT
        if not legal:
            return None
        if self.vlm is None or not self.vlm.enabled:
            return MOVE if current=="clear" else legal.get("other")
        history["asked"]=True
        self.vlm.set_trace_context(episode=str(obs.episode_id),step=int(obs.step_count),
                                   event="discrete_heading_oscillation")
        images=[("current_heading",self.vlm.encode_rgb(obs.rgb)),
                ("other_heading",self.vlm.encode_rgb(history["views"][1-history["side"]]))]
        prompt=(f"These two views are adjacent physical headings at the same location. "
                f"The current heading is {error:+.1f} degrees from our route toward its waypoint. "
                f"Verified next-step options: {list(legal)}. Select one listed heading that lets "
                'navigation continue forward safely. Return JSON with key heading, current or other.')
        reply=self.vlm.chat_json(prompt,images,trace_kind="heading_oscillation_review")
        choice=(reply or {}).get("heading") if isinstance(reply,dict) else None
        if not isinstance(choice,str) or choice not in legal:
            choice="current" if "current" in legal else "other"
        history["committed"]=history["side"] if choice=="current" else 1-history["side"]
        self._route_log(obs,"discrete_heading_upper_choice",choice=choice,verified=list(legal))
        return legal[choice]

    def _record_heading_observation(self,obs):
        previous = getattr(obs,"previous_action",None)
        history = getattr(self,"_heading_history",None)
        iid = getattr(self,"target_instance_id",None)
        if (not history or history["episode"]!=obs.episode_id or history["iid"]!=iid
                or previous not in (LEFT,RIGHT) or history["expected"]!=previous
                or history["step"]+1!=obs.step_count):
            self._heading_history=dict(episode=obs.episode_id,iid=iid,views=[obs.rgb.copy()],
                turns=[],side=0,asked=False,committed=None,expected=None,step=obs.step_count)
            return
        if history["turns"] and history["turns"][-1]==previous:
            history.update(views=[obs.rgb.copy()],turns=[],side=0,asked=False,committed=None)
        else:
            history["turns"]=(history["turns"]+[previous])[-2:]
            history["side"]=1-history["side"]
            if len(history["views"])==1:
                history["views"].append(obs.rgb.copy())
            else:
                history["views"][history["side"]]=obs.rgb.copy()
        history["step"]=obs.step_count
        history["expected"]=None

    def _review_observed_instance(self, obs, plan):
        node = self.instance_store.get(plan["iid"])
        if node is None or node.reported or getattr(self, "_returning", None):
            return None
        evidence, reason = current_evidence(self,obs,plan["cid"],node)
        if evidence is None:
            self._route_log(obs,"observed_report_gate",instance=node.iid,reason=reason)
            return None
        frame = self._metric_instance_camera.frames[obs.step_count]
        location = frame.pose[:3,3]
        digest = sha256(evidence["image"].tobytes()).hexdigest()
        reviewed = getattr(self,"_observed_report_reviewed",{})
        self._observed_report_reviewed = reviewed
        key = (str(obs.episode_id),node.iid)
        past = reviewed.setdefault(key,[])
        if any(digest == old or np.linalg.norm(location-pos)<.20 for old,pos in past):
            return None
        verdict = self._ask_observed_report(obs,evidence)
        if verdict is None:
            return None
        past.append((digest,location.copy()))
        self._route_log(obs,"observed_report_review",instance=node.iid,range_m=evidence["range_m"],
                        depth_support=evidence["support"],verdict=verdict)
        if not all(verdict.get(k) is True for k in ("same_instance","clear_evidence","report_now")):
            return None
        self._last_observation = obs
        self._verified_emission = (id(obs),node.iid)
        try:
            return self._report_found(node.iid)
        finally:
            self._verified_emission = None

    def _ask_observed_report(self, obs, evidence):
        if self.vlm is None or not self.vlm.enabled:
            return None
        self.vlm.set_trace_context(episode=str(obs.episode_id),step=int(obs.step_count),
                                   event="observed_instance_report_review")
        prompt = (
            f"Navigation task: {obs.goal_text}. Review the active, already registered and unreported "
            "instance at the CURRENT real observation position. The first two images preserve the original "
            "view and its reviewed object crop. The third image is the current view, and the fourth is an "
            "unaltered crop around the location indicated by aligned RGB-D. The crop can contain distractors. "
            "Decide if the same physical instance is clearly visible now, with scene and object evidence, "
            "and whether we are at a usable nearby viewpoint to report this instance now. A similar object, "
            "glow alone, or an unclear crop is insufficient. Do not infer arrival from a planned waypoint. "
            f"The associated measured region is about {evidence['range_m']:.2f} metres away. "
            'Return JSON with boolean keys same_instance, clear_evidence, report_now, and a short reason.')
        labels = ("registered_source","registered_object","current_view","current_region")
        names = ("original_view","original_crop","image","current_crop")
        images = [(label,self.vlm.encode_rgb(evidence[name])) for label,name in zip(labels,names)]
        result = self.vlm.chat_json(prompt, images, trace_kind="observed_report_review")
        return result if isinstance(result,dict) else None

    def _review_without_global_plan(self,obs,iid):
        if iid is None or not hasattr(self,"_metric_instance_camera"):
            return None
        node=self.instance_store.get(iid)
        if node is None or node.reported or getattr(self,"_returning",None):
            return None
        rows=sorted(self._metric_node_observations(node),key=lambda row:row.step,reverse=True)
        for row in rows:
            cid=row.candidate_id
            if cid not in self._metric_instance_anchors:
                self._bind_instance_anchor(cid)
            if cid in self._metric_instance_anchors:
                # Reviewed identity and aligned RGB-D can be used even when
                # the global map cannot plan safely from here.
                return self._review_observed_instance(obs,{"iid":iid,"cid":cid})
        return None

    def _explore_action(self,obs):
        # A rejected plan can send an active instance through exploration for
        # this step. The active instance can still be reviewed at this pose.
        if not (getattr(self,"_scanning",False) or getattr(self,"_adjusting",False)):
            report=self._review_without_global_plan(obs,getattr(self,"target_instance_id",None))
            if report is not None:
                return report
        return super()._explore_action(obs)

    def _nav_action(self,obs):
        from agents.navigator import PathFollower
        native_step = PathFollower.next_action
        used_follower = False
        self._record_heading_observation(obs)

        def discrete(follower):
            nonlocal used_follower
            move, arrived = native_step(follower)
            if follower is not self.follower or not follower.path or arrived or move not in (MOVE,LEFT,RIGHT):
                return move,arrived
            used_follower = True
            error = heading_error(follower)
            if abs(error)>FORWARD_LIMIT_DEG:
                return move,arrived
            previous = getattr(obs,"previous_action",None)
            preferred = LEFT if error>0 else RIGHT
            current = self._forward_sweep(obs,follower,0)
            alternate = (self._forward_sweep(obs,follower,1 if error>0 else -1)
                         if abs(error)>=TURN_STEP_DEG-FORWARD_LIMIT_DEG else "unknown")
            reversing = previous in (LEFT,RIGHT) and previous != preferred
            chosen = self._resolve_repeated_heading(obs,error,current,alternate)
            if chosen is None:
                chosen = choose_heading(error,move,current,alternate,reversing)
            self._route_log(obs,"discrete_heading_comparison",error_deg=error,
                            current=current,alternate=alternate,native=move,chosen=chosen)
            return chosen,False

        with patch.object(PathFollower,"next_action",discrete):
            outcome = super()._nav_action(obs)
        self._heading_history["expected"]=outcome[0] if used_follower else None
        plan = getattr(self,"_metric_instance_plan",None)
        if (not outcome[1] and not outcome[2] and used_follower and plan
                and getattr(self,"target_instance_id",None)==plan["iid"]):
            report = self._review_observed_instance(obs,plan)
            if report is not None:
                return report,False,False
        elif outcome==(None,False,False):
            report=self._review_without_global_plan(obs,getattr(self,"target_instance_id",None))
            if report is not None:
                return report,False,False
        return outcome


def install_observed_report(agent):
    agent.__class__ = type("ObservedReportAgent",(ObservedReport,type(agent)),{})


