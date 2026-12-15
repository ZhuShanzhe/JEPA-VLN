"""MOST-Nav local waypoint bridge with measured, bounded recovery after localization gaps."""
import json
import math
import hashlib
import os
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/"most_resume_20261130"),str(ROOT/"most_resume_yaw_20261130")]
from resume_agent import ResumeRevisitAgent, ResumeChannel, camera_patch
from align_plan import AlignmentLease
import sensor_bridge


class AlignedRevisitAgent(ResumeRevisitAgent):
    def _init_resume(self):
        super()._init_resume()
        self._prior_turn_view=None

    def _missing(self,obs,native,reason):
        lease=self._lease
        step=int(obs.step_count)
        if lease is not None:
            scan=lease.scan(native[0])
            if scan is not None:
                lease.issued(step,scan,role="scan")
                self._note_live(obs,"recovery_scan",action=scan,native=native[0],reason=reason,
                                remaining=len(lease.actions)-lease.index,confirmed=lease.index,
                                scan_in_gap=lease.missing,goal_map=lease.goal)
                return scan,False,False
            self._note_live(obs,"release_to_native",reason=lease.invalid or "recovery_limit",
                            sensor_reason=reason,confirmed=lease.index,goal_map=lease.goal)
            self._reset_live()
        self._note_live(obs,"native_fallback",reason=reason,native=native[0],stuck=bool(native[2]))
        return native

    def _local_choice(self,obs,node,native):
        result=super()._local_choice(obs,node,native)
        step=int(obs.step_count)
        rgb=getattr(obs,"rgb",None)
        if (self._lease is not None and self._lease.family=="pure_turn" and 1 not in self._lease.actions and
                result[0] in (2,3) and getattr(self,"_adjust_pitch_steps",None)==0 and
                isinstance(rgb,np.ndarray) and rgb.shape==(1280,1280,3) and rgb.dtype==np.uint8):
            self._prior_turn_view=(self._lease,step,result[0],rgb.copy())
        else:self._prior_turn_view=None
        return result

    def _verified_pure_turn(self,obs,lease,actual,native):
        previous=self._prior_turn_view
        step=int(obs.step_count)
        if (lease.family!="pure_turn" or 1 in lease.actions or lease.invalid or lease.scan_offset or
                previous is None or previous[0] is not lease or previous[1]!=step-1 or previous[2]!=actual or
                lease.index!=lease.actual_index-1 or getattr(self,"_adjust_pitch_steps",None)!=0 or
                self._last_motion_failed):
            return None
        rgb=getattr(obs,"rgb",None)
        if not isinstance(rgb,np.ndarray) or rgb.shape!=(1280,1280,3) or rgb.dtype!=np.uint8:return None
        if self._live_epoch is None:return None
        # A visual rotation proves relative orientation only within a stable native map epoch.
        try:live_epoch=self.client.get_state().get("num_loop_closures")
        except (AttributeError,ConnectionError,TimeoutError,OSError):return None
        if live_epoch is None:return None
        if live_epoch!=self._live_epoch:
            self._note_live(obs,"release_to_native",reason="map_epoch_changed",goal_map=lease.goal)
            self._reset_live()
            return native
        from yaw_evidence import verify_yaw
        evidence=verify_yaw(previous[3],rgb,actual)
        previous_sha=self._archive_turn_view(previous[3])
        current_sha=self._archive_turn_view(rgb)
        self._note_live(obs,"visual_yaw",actual=int(actual),ok=bool(evidence["ok"]),reason=evidence["reason"],
                        previous_rgb_sha256=previous_sha,current_rgb_sha256=current_sha)
        if not evidence["ok"]:return None
        lease.index=lease.actual_index
        lease.missing=0
        if lease.index==len(lease.actions):
            self._note_live(obs,"waypoint_verified",confirmed=lease.index,remaining=0,
                            evidence="visual_rotation_only",goal_map=lease.goal)
            self._reset_live()
            return native
        chosen=lease.actions[lease.index]
        if chosen not in (2,3):raise ValueError("Visual-only validation cannot authorize translation")
        lease.issued(step,chosen)
        self._note_live(obs,"continue_verified_turn",action=chosen,native=native[0],confirmed=lease.index,
                        remaining=len(lease.actions)-lease.index-1,goal_map=lease.goal)
        return chosen,False,False

    def _archive_turn_view(self,rgb):
        import cv2
        digest=hashlib.sha256(rgb.tobytes(order="C")).hexdigest()
        folder=Path(self._live_log).parent/"private_yaw_rgb"
        folder.mkdir(mode=0o700,exist_ok=True)
        path=folder/(digest+".png")
        if not path.exists():
            ok,png=cv2.imencode(".png",cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            if not ok:raise OSError("Private yaw evidence encoding failed")
            temporary=path.with_suffix(".partial")
            with open(temporary,"wb",opener=lambda name,flags:os.open(name,flags,0o600)) as out:
                out.write(png.tobytes())
            temporary.replace(path)
        return digest

    def _on_motion(self,obs,node,native):
        action,_,stuck=native
        step=int(obs.step_count)
        actual=getattr(obs,"previous_action",None)
        bump=bool(self._last_motion_failed and actual==1)
        lease=self._lease
        if lease is not None:
            lease.observe_actual(step,actual,bump)
            observed_map=getattr(self,"_frontier_server_revision",None) or {}
            if ("num_loop_closures" in observed_map and self._live_epoch is not None and
                    observed_map["num_loop_closures"]!=self._live_epoch):
                self._note_live(obs,"release_to_native",reason="map_epoch_changed",goal_map=lease.goal)
                self._reset_live()
                return native
            if step>=lease.deadline or lease.invalid=="unobserved_action_gap":
                self._note_live(obs,"release_to_native",reason=lease.invalid or "local_budget_spent",goal_map=lease.goal)
                self._reset_live()
                return native
            target=self._target_point(node)
            if (lease.source_point is not None and target is not None and
                    math.dist(lease.source_point,target)*lease.scale>.25):
                self._note_live(obs,"release_to_native",reason="registered_target_relocated",goal_map=lease.goal)
                self._reset_live()
                return native
            pure=self._verified_pure_turn(obs,lease,actual,native)
            if pure is not None:return pure
        packet,reason=sensor_bridge.project_native(self,obs,node)
        if packet is None:
            dist=self._instance_distance_m(node)
            close=dist is not None and dist<=self.report_near_dist_m
            capture_key=(str(obs.episode_id),step)
            if (lease is not None or bump or stuck or (close and action==1)) and capture_key!=self._last_capture_key:
                self._last_capture_key=capture_key
                prior=reason
                packet,reason=sensor_bridge.project_current_after_capture(self,obs,node)
                self._note_live(obs,"capture",prior_reason=prior,result=reason,
                                active_waypoint=lease is not None,**getattr(self,"_jepa_last_capture_metrics",{}))
        if packet is None:return self._missing(obs,native,reason)
        epoch=(packet.get("map_revision") or {}).get("num_loop_closures")
        if epoch!=self._live_epoch:
            self._reset_live()
            self._live_epoch=epoch
            if lease is not None:
                self._note_live(obs,"release_to_native",reason="map_epoch_changed",goal_map=lease.goal)
                return native
        cells=camera_patch(self,packet)
        if cells is None:return self._missing(obs,native,"unobserved_or_unscaled_map")
        packet=dict(packet,cells=cells)
        resume=None
        invalid=None
        if lease is not None:
            prior_gap=lease.missing
            current_target=self._target_point(node)
            if lease.source_point is not None and current_target is not None:
                if math.dist(lease.source_point,current_target)*packet["scale"]>.25:
                    self._note_live(obs,"release_to_native",reason="registered_target_relocated",goal_map=lease.goal)
                    self._reset_live()
                    return native
            invalid=lease.verify(packet["map_pose"],packet["scale"])
            if invalid=="align_to_waypoint_prefix":
                rotate=3 if lease.scan_offset>0 else 2
                lease.issued(step,rotate,role="align")
                self._note_live(obs,"align_after_scan",action=rotate,native=action,confirmed=lease.index,
                                offset=lease.scan_offset,goal_map=lease.goal)
                return rotate,False,False
            if invalid in ("scale_changed","unreliable_metric_pose"):
                self._note_live(obs,"release_to_native",reason=invalid,goal_map=lease.goal)
                self._reset_live()
                return native
            if invalid:
                self._note_live(obs,"discard_waypoint",reason=invalid,confirmed=lease.index,
                                observed_actions_prefix=lease.actual_index,goal_map=lease.goal)
                self._lease=None
            else:
                resume=list(lease.actions[lease.index:])
                self._note_live(obs,"waypoint_verified",confirmed=lease.index,remaining=len(resume),
                                recovered_after_scan=bool(prior_gap),goal_map=lease.goal)
        ref=None
        if not self._live_anchored and packet.get("box") is None:
            ref,why=sensor_bridge.project_registered(self,obs,node)
            if ref is None:return self._missing(obs,native,"registered_source_"+why)
            if packet["map_revision"]!=ref["map_revision"]:
                return self._missing(obs,native,"reference_current_snapshot_mismatch")
            packet.update(ref_rgb=ref["rgb"],ref_depth=ref["depth"],ref_pose=ref["map_pose"],
                          ref_scale=ref["scale"],ref_anchor_xyz=ref.get("anchor_xyz"))
        if self._live_channel is None:self._live_channel=ResumeChannel()
        box=packet.get("box")
        meta=dict(segment=json.dumps([self._live_key,self._live_generation]),step=step,
                  native_action=None if action is None else int(action),stuck=bool(stuck or invalid),
                  bump=bump,box=None if box is None else list(map(int,box)),available=max(0,300-step),
                  ref_box=None if ref is None else list(map(int,ref["box"])),
                  resume_actions=resume,discard_waypoint=bool(invalid))
        reply=self._live_channel.infer(packet,meta)
        self._live_anchored=reply["reason"] not in ("scale_changed","nonconsecutive_metric_origin","no_source_box_depth")
        chosen=reply.get("action")
        self._note_live(obs,"worker",native=action,current_source=packet.get("source"),**reply)
        if chosen is None:
            self._lease=None
            if not self._live_anchored:self._reset_live()
            rejected=reply["reason"] in ("no_admitted_waypoint","current_clearance_blocked","current_clearance_unknown")
            if lease is not None and action==1 and rejected and (invalid or (resume and resume[0]==1)):
                # Do not return the identical native forward the clearance check just vetoed.
                turn=lease.last_turn or 2
                self._note_live(obs,"unsafe_forward_withheld",native=1,action=turn,reason=reply["reason"])
                self._reset_live()
                return turn,False,False
            return native
        if chosen not in (1,2,3):raise ValueError("Illegal JEPA movement")
        if reply["reason"]=="scored_waypoint":
            self._lease=AlignmentLease(step,packet["map_pose"],packet["scale"],[chosen]+reply["remaining_actions"],
                                   reply["goal_map"],reply["family"],reply["deadline"])
            self._lease.source_point=self._target_point(node)
        else:
            if (self._lease is None or not resume or chosen!=resume[0] or
                tuple(reply["remaining_actions"])!=tuple(resume[1:])):
                raise ValueError("Inconsistent host and worker waypoint suffix")
        self._lease.issued(step,chosen)
        return int(chosen),False,False

    @staticmethod
    def _target_point(node):
        point=getattr(node,"point",None)
        if point is not None and len(point)==3 and all(math.isfinite(float(v)) for v in point):
            return tuple(map(float,point))
        return None
