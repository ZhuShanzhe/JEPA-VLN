"""Review one centered view, then prefer a different reachable sightline."""
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from pose_actions import align_action,orientation_rows


STAGE=Path(__file__).resolve().parent
CAMERA_LIMIT=3
MOVING_MIN_M=.20


def choose_view(rows, relocation):
    """A centered stationary check can use one turn. Later checks need parallax."""
    if not relocation:
        stationary=[r for r in rows if not r["moving"] and r["predicted_actions"]<=1]
        if stationary:
            return max(stationary,key=lambda r:r["score"]-.025*r["predicted_actions"]-.20*r.get("center_error",0.))
    moving=[r for r in rows if r["moving"]]
    return max(moving,key=lambda r:r["score"]-.025*r["predicted_actions"],default=None)


def duplicate_observation(purpose, exact_screened, reason=""):
    # Upstream navigation, arrival, map recovery and safety reasons retain the
    # original authority. Unknown reasons never turn into a denial.
    return purpose=="observe" and exact_screened and reason=="recheck_same_frame"


class BoundedView:
    def act(self,obs):
        episode=str(obs.episode_id)
        if episode!=getattr(self,"_camera_budget_episode",None):
            self._camera_budget_episode=episode
            self._camera_turns=Counter()
        self._camera_request=None
        action=super().act(obs)
        request=self._camera_request
        if request is not None and action==request[1]:
            group,_,purpose=request
            self._camera_turns[group]+=1
            if purpose=="initial_center" and getattr(self,"_returning",None):
                self._returning["initial_center_turn_done"]=True
            self._route_log(obs,"bounded_relook_camera_action",group=group,action=int(action),
                            purpose=purpose,camera_turns=self._camera_turns[group])
        return action

    def _jepa_acquire_turn(self,obs,raw,box,lease):
        original=lease["original"]
        group=original.get("queue_group")
        if self._camera_turns[group]>=CAMERA_LIMIT:
            return None
        if lease.get("last_geometry_failure") in ("no_reachable_ranked_view","no_reachable_view_cells"):
            return None  # The map was available and the bounded planner exhausted useful views.
        action=super()._jepa_acquire_turn(obs,raw,box,lease)
        if action in (2,3,4,5):
            # Missing geometry is a distinct purpose even if the angle was seen before.
            self._camera_request=(group,action,"geometry")
        return action

    def _rank_positions(self,geom,scale,distinct_view):
        job=geom.get("relook_job")
        if job is None or not getattr(self,"_sight_snapshot",None):
            return super()._rank_positions(geom,scale,distinct_view)
        origin=self.align_R @ geom["camera"][:3,3]
        target=self.align_R @ geom["point"]
        direction=self.align_R @ geom["camera"][:3,2]
        source_heading=math.atan2(direction[1],direction[0])
        source_pitch=math.atan2(direction[2],np.linalg.norm(direction[:2]))
        current=np.array([self.follower.x,self.follower.y])
        obs=self._last_observation
        options=self._relook_options(geom,scale,distinct_view)
        if options is None:
            return None,[]
        active=getattr(self,"_active_review",None)
        group=job.get("queue_group")
        turns_left=CAMERA_LIMIT-self._camera_turns[group]
        if active is None or active["group"]!=group:
            return None,[]
        remaining=active["budget"]-self._cue_groups[group].used
        pitch=-self._obstacle_down
        focal=np.diag(geom["intrinsics"])[:2]/518.
        depth=job.get("bound_depth")
        if depth is not None:
            depth=np.asarray(depth)
        counts={"moving":Counter(),"stationary":Counter()}
        rows=[]
        # Include locally reachable alternatives even when the clue came from a
        # different station. Source-centred offsets alone miss lateral exits.
        heading=self.follower.yaw
        ahead=np.array([math.cos(heading),math.sin(heading)])
        left=np.array([-ahead[1],ahead[0]])
        local_offsets=[(current-origin[:2])*scale+a*ahead+b*left
                       for a in (-.25,0.,.25,.50) for b in (-.50,-.25,0.,.25,.50)]
        points=[current,*(origin[:2]+off/scale for off in options[0]+local_offsets)]
        cells=set()
        for point in points:
            moving=np.linalg.norm((point-current)*scale)>=MOVING_MIN_M
            stats=counts["moving" if moving else "stationary"]
            stats["proposed_positions"]+=1
            if not moving:
                point=current
            cell=(moving,self.grid.world_to_cell(point))
            if cell in cells:
                stats["same_cell"]+=1
                continue
            cells.add(cell)
            if moving and self.grid.nearest_traversable(cell[1],0)!=cell[1]:
                stats["blocked_or_unknown_cell"]+=1
                continue
            if moving and (any(np.linalg.norm((point-tried)*scale)<.16
                               for tried in job.get("bounded_failed_positions",[]))
                           or options[1].blocked(np.r_[point,origin[2]]*scale,target*scale)):
                stats["failed_view_or_blocked_ray"]+=1
                continue
            path=self.grid.astar(current,point,snap_radius=0) if moving else [tuple(current)]
            if not path:
                stats["no_path"]+=1
                continue
            path=self.grid.shortcut(path) if moving else path
            if not path or (moving and np.linalg.norm((np.asarray(path[-1])[:2]-current)*scale)<MOVING_MIN_M):
                stats["path_does_not_translate"]+=1
                continue
            # Send the actual endpoint to the follower and judge that same pose.
            point=np.asarray(path[-1])[:2]
            d=target-np.r_[point,origin[2]]
            if not .25<=np.linalg.norm(d[:2])*scale<=4.0:
                stats["out_of_view_range"]+=1
                continue
            alternatives=orientation_rows(point,origin,target,source_heading,source_pitch,heading,pitch,
                path,scale,remaining,focal,depth,allow_zero=not moving)
            before=len(rows)
            for option in alternatives:
                if option["alignment_actions"]>turns_left:
                    continue
                if not moving and (job.get("translate_after_review") or option["predicted_actions"]>1):
                    continue
                # The first peek and post-move review must actually aim at
                # the cue, using the joint estimate of yaw and tilt.
                x,y,z=option["projected"]
                center_error=max(abs(focal[0]*x/z),abs(focal[1]*y/z))
                if center_error>(.32 if moving else .22):
                    continue
                rows.append(dict(option,xy=point.tolist(),path=path,moving=moving,
                    meters=float(sum(np.linalg.norm(np.asarray(a)-b) for a,b in zip(path,path[1:]))*scale),
                    height=origin[2],view_offset=float(np.linalg.norm((point-origin[:2])*scale)),
                    center_error=center_error))
            if len(rows)==before:
                stats["no_centered_orientation_in_budget"]+=1
            else:
                stats["admitted_orientations"]+=len(rows)-before
        if not rows:
            self._route_log(obs,"bounded_view_candidates",source_frame=job["frame"],filters=counts,
                            remaining=remaining,camera_turns_left=turns_left,selected=None)
            return None,[]
        with tempfile.TemporaryDirectory(prefix="bounded_view_",dir=STAGE/"trial58") as folder:
            packet=Path(folder)/"view.npz"
            np.savez(packet,source=geom["axial"]*scale,box=geom["box"],crop=geom["crop"],focal=focal,
                views=[r["projected"] for r in rows],yaw=[r["relative_yaw"] for r in rows],aux=[r["aux"] for r in rows])
            runtime=STAGE.parent
            text=subprocess.check_output([str(runtime/"mapping_runtime/env/bin/python"),"-B",
                str(runtime/"jepa_joint_pose_20261209/score_menu.py"),str(packet)],text=True,timeout=95)
        reply=json.loads(next(line.split(" ",1)[1] for line in text.splitlines() if line.startswith("REVISIT_VIEWS ")))
        if len(reply["scores"])!=len(rows) or len(reply["boxes"])!=len(rows):
            raise ValueError("joint head results do not match the candidate menu")
        for row,score,box in zip(rows,reply["scores"],reply["boxes"]):
            row.update(score=score,box=box)
        valid=[row for row in rows if math.isfinite(row["score"]) and row["score"]>.08]
        if getattr(self,"_er_on",False) and valid:
            prior=len(valid)
            valid=[row for row in valid if self._er_candidate(job,row,current,heading,scale)]
            self._route_log(obs,"review_path_checked",frame=job["frame"],before=prior,after=len(valid))
        choice=choose_view(valid,job.get("translate_after_review",False))
        if choice is not None:
            job.update(sight_goal_xy=np.asarray(choice["xy"]),sight_anchor=target,bounded_view=True,
                       bounded_view_moving=choice["moving"],bounded_view_reviewed=False)
        else:
            job.pop("bounded_view",None)
        self._route_log(obs,"bounded_view_candidates",source_frame=job["frame"],filters=counts,
            remaining=remaining,camera_turns_left=turns_left,
            best_scores={key:max((r["score"] for r in valid if r["moving"]==value),default=None)
                         for key,value in (("moving",True),("stationary",False))},
            selected=None if choice is None else {k:choice[k] for k in ("moving","meters","yaw","tilt","score","predicted_actions")})
        return choice,rows

    def _same_snapshot_plan(self,obs,job,snapshot):
        reason=super()._same_snapshot_plan(obs,job,snapshot)
        if reason is None and job.get("bounded_view"):
            self.follower.reach_m=min(self.follower.reach_m,.16)
        return reason

    def _review_centered_image(self,obs,job):
        budget=self._review_budget(job)
        if job.get("bounded_view_reviewed"):
            return None
        job["bounded_view_reviewed"]=True
        current=self._remember_route_image(obs,job)
        fid=self._tool_capture_frame().get("frame_id")
        if type(fid) is int:
            current["ids"]=(fid,*current["ids"])
        row=self._attach_exact_route_frame(current,{job["frame"]})
        if row is None or duplicate_observation("observe",row["digest"] in budget["reviewed"],"recheck_same_frame"):
            return None
        return self._review_sightline_view(obs,job,row,budget)

    def _finish_centered_view(self,obs,job,replan=True):
        answer=self._review_centered_image(obs,job)
        if answer is not None:
            return answer
        if replan:
            job["translate_after_review"]=True
            return self._replan_sightline(obs,job,np.array([self.follower.x,self.follower.y]))
        return self._finish_sightline(obs,job,False,"terminal_centered_view_insufficient")

    def _sightline_action(self,obs,job,proposed,arrived):
        if not job.get("bounded_view"):
            return super()._sightline_action(obs,job,proposed,arrived)
        if not arrived:
            # Route alignment, motion and obstacle handling keep their original
            # meaning, even when a visual direction was already observed.
            return None
        action=align_action(self.follower.yaw,-self._obstacle_down,job["yaw"],job["tilt"])
        if action is None:
            return self._finish_centered_view(obs,job)
        if not job.get("bounded_view_moving") and job.get("initial_center_turn_done"):
            job["translate_after_review"]=True
            return self._replan_sightline(obs,job,np.array([self.follower.x,self.follower.y]))
        if self._camera_turns[job.get("queue_group")]>=CAMERA_LIMIT:
            return self._finish_sightline(obs,job,False,"camera_probe_limit")
        group=job.get("queue_group")
        self._camera_request=(group,action,"align_relook" if job.get("bounded_view_moving") else "initial_center")
        self._retained_offered=(int(obs.step_count),job["cid"],action)
        return action,False,False

    def _replan_sightline(self,obs,job,current_xy):
        if job.get("bounded_view_moving"):
            job.setdefault("bounded_failed_positions",[]).append(job["sight_goal_xy"].copy())
        return super()._replan_sightline(obs,job,current_xy)

    def _nav_action(self,obs):
        job=getattr(self,"_returning",None)
        if (job and job.get("bounded_view") and self.follower is not None
                and not self._review_motion_available() and not self._last_motion_failed
                and self.follower.distance_to_goal()*self.follower.scale<=self.follower.reach_m
                and align_action(self.follower.yaw,-self._obstacle_down,job["yaw"],job["tilt"]) is None
                and (getattr(self.client,"last_frame_snapshot_revision",None) or {}).get("num_loop_closures")
                    ==job["revision"].get("num_loop_closures")):
            # The last charged action may have produced the best evidence.
            # Review that real terminal frame without allowing a fourth turn.
            return self._finish_centered_view(obs,job,replan=False)
        return super()._nav_action(obs)


def install_bounded_view(agent):
    agent.__class__=type("BoundedViewQueueAgent",(BoundedView,type(agent)),{})
