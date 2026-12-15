"""Preserve a pending inspection across temporary failures of current-frame localization."""
import atexit
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"persistent_revisit_20261201"))
from persistent_agent import PersistentRevisitAgent,ViewChannel,camera_patch,sensor_bridge
from inspection_progress import InspectionProgress


RECOVERABLE={"rgb_pointmap_mismatch","current_frame_not_mapped_or_localized",
             "current_rgb_not_localized","stale_map_step","different_pointmap_revision",
             "no_current_frame_id","insufficient_current_geometry","captured_current_frame_not_mapped"}


class RecoveryChannel(ViewChannel):
    def __init__(self):
        self.temp=tempfile.TemporaryDirectory(prefix="recovered_view_")
        self.path=Path(self.temp.name)/"packet.npz"
        interpreter=os.environ.get("MOST_POLICY_PYTHON",ROOT.parent/"jepa_instance_bench_20261016/policy_env/bin/python")
        env={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
             "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
        for key in ("LD_LIBRARY_PATH","PYTHONPATH","PYTHONHOME"):
            env.pop(key,None)
        self.proc=subprocess.Popen([str(interpreter),"-u",str(HERE/"recovery_worker.py")],
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env)
        self.buffer=b""
        atexit.register(self.close)
        self.read("LIVE_READY",180)


def from_recent_anchors(agent,obs):
    """Test nearby registered RGB and point maps against the actual live image."""
    scale=agent._frontier_scale
    align=agent.align_R
    rev=agent._frontier_server_revision
    frame_id=(agent._last_feed_info or {}).get("frame_id")
    if (not scale or align is None or not isinstance(rev,dict) or frame_id is None
            or agent._last_frontier_step!=obs.step_count):
        return None
    stride=6
    frames=agent.client.get_frame_points(stride=stride)
    if agent.client.last_frame_snapshot_revision!=rev:
        return None
    candidates=[f for f in frames if 0<=int(frame_id)-int(f["frame_id"])<=20]
    for frame in sorted(candidates,key=lambda x:int(x["frame_id"]),reverse=True)[:4]:
        meta,raw=agent.client.get_frame_image(int(frame["frame_id"]))
        if not meta.get("found") or raw is None:
            continue
        bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        try:
            image,depth,_,_,_,rotation,pose=sensor_bridge.render(
                frame,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),scale,align,stride,live_rgb=obs.rgb)
        except sensor_bridge.MissingGeometry:
            continue
        x,y=(align@(pose[:3,3]/scale))[:2]
        direction=align@rotation[:,2]
        return dict(rgb=image,depth=depth,map_pose=(float(x),float(y),math.atan2(direction[1],direction[0])),
                    scale=float(scale),box=None,map_revision=rev)
    return None


class RecoveringRevisitAgent(PersistentRevisitAgent):
    def _review_init(self):
        super()._review_init()
        self._rr_saved_route=None
        self._rr_capture_step=None
        self._rr_retry_count=0
        self._rr_retry_turn=None

    def _start_inspection(self,obs,iid):
        started=super()._start_inspection(obs,iid)
        if started:
            self._rr_saved_route=None
            self._rr_retry_count=0
            self._rr_retry_turn=None
        return started

    def _capture_current(self,obs,node):
        if self._rr_capture_step==obs.step_count:
            return None,"same_step_already_captured"
        self._rr_capture_step=int(obs.step_count)
        fresh=self._tool_capture_frame()
        if fresh.get("frame_id") is None:
            return None,"capture_not_available"
        self.client.flush_map()
        if not self.client.wait_idle(timeout=12.,poll=.2):
            return None,"mapping_busy_after_capture"
        self._plan_exploration(obs,select=False)
        return sensor_bridge.project_native(self,obs,node,mapped_current_id=int(fresh["frame_id"]))

    def _relocalize(self,obs,node,reason):
        self._rv_log(obs,node.iid,"localization_retry",stage="current_pose",reason=reason)
        try:
            packet=from_recent_anchors(self,obs)
            if packet is not None:
                self._rv_log(obs,node.iid,"localization_recovered",method="verified_recent_anchor")
                return packet
            packet,why=self._capture_current(obs,node)
            self._rv_log(obs,node.iid,"localization_recovered" if packet is not None else "capture_unresolved",
                         method="fresh_aligned_keyframe",reason=why)
            return packet
        except (OSError,RuntimeError,ValueError,TimeoutError,cv2.error) as exc:
            self._rv_log(obs,node.iid,"capture_unresolved",method="fresh_aligned_keyframe",reason=type(exc).__name__)
            return None

    def _scan_with_gap(self,obs,node,reason):
        if self._rr_retry_count>=2 or self._last_motion_failed:
            return None
        previous=getattr(obs,"previous_action",None)
        pending=self._rr_saved_route
        if pending is None:
            action=3 if self._rr_retry_turn==2 else 2
        else:
            action=pending.scan(int(obs.step_count),previous,self._last_motion_failed)
            if action is None:
                self._rv_log(obs,node.iid,"waypoint_invalidated",reason="unverified_action_feedback")
                self._rr_saved_route=None
                return None
        self._rr_retry_count+=1
        self._rr_retry_turn=action
        self._rv_log(obs,node.iid,"recommended_action",stage="localization_scan",reason=reason,action=action,
                     saved_suffix=len(pending.remaining) if pending else 0)
        return action

    def _current_packet(self,obs,node):
        return sensor_bridge.project_native(self,obs,node)

    def _accept_current_packet(self,obs,node,packet):
        return packet

    def _reference_packet(self,obs,node,packet,order):
        return sensor_bridge.project_registered(self,obs,SimpleNamespace(observation_ids=order))

    def _clearance(self,packet):
        return camera_patch(self,packet)

    def _verification_view_action(self,obs,node):
        if not self._rv_view_context or self._rv_active is None:
            return super()._verification_view_action(obs,node)
        packet,reason=self._current_packet(obs,node)
        pose_was_missing=packet is None
        if packet is None and reason in RECOVERABLE:
            packet=self._relocalize(obs,node,reason)
        if packet is None:
            self._rv_log(obs,node.iid,"blocked",stage="current_pose",reason=reason)
            return self._scan_with_gap(obs,node,reason) if reason in RECOVERABLE else None
        packet=self._accept_current_packet(obs,node,packet)
        cells=self._clearance(packet)
        epoch=packet["map_revision"].get("num_loop_closures")
        if cells is None or epoch is None:
            self._rv_log(obs,node.iid,"blocked",stage="clearance_map",reason="missing_grid_or_epoch")
            return self._scan_with_gap(obs,node,"clearance_map_unavailable")
        steps=min(self.review_leg_steps-self._rv_active["actions"],int(obs.max_steps)-int(obs.step_count)-1)
        if steps<1:
            return None
        t=int(obs.step_count)
        prev=getattr(obs,"previous_action",None)
        pose=packet["map_pose"]
        saved=self._rr_saved_route
        recovery=bool(self._rv_active["recover"])
        resume=None
        if saved is not None and (saved.scans or pose_was_missing):
            resume=saved.resume(t,prev,self._last_motion_failed,pose,packet["scale"],epoch,steps)
            if resume is None:
                self._rv_log(obs,node.iid,"waypoint_invalidated",reason="recovered_pose_cannot_resume_suffix")
                self._rv_attempt+=1
                recovery=True
                self._rv_active["recover"]=True
            else:
                self._rv_log(obs,node.iid,"waypoint_resumed",scans=saved.scans,remaining=len(resume))
        cue=self._rv_cues.get(node.iid)
        order=list(reversed(cue.observation_ids)) if cue else node.observation_ids
        ref=None
        if resume is None:
            ref,why=self._reference_packet(obs,node,packet,order)
            if ref is None or ref["map_revision"]!=packet["map_revision"]:
                self._rv_log(obs,node.iid,"blocked",stage="registered_source",
                             reason=why if ref is None else "map_revision_mismatch")
                return self._turn_toward_box(obs,node,packet)
            box=packet.get("box")
            if box is not None and not self._rv_active["tilted"] and abs(self._rv_pitch)<=30:
                left,top,right,bottom=box
                if 60 <= (left+right)/2 <=132:
                    desired=30 if (top+bottom)/2<34 else -30 if (top+bottom)/2>158 else 0
                    if desired!=self._rv_pitch and abs(desired-self._rv_pitch)==30:
                        self._rv_active["tilted"]=True
                        action=4 if desired>self._rv_pitch else 5
                        self._rv_log(obs,node.iid,"recommended_action",stage="pitch_geometry",action=action)
                        return action
        if getattr(self,"_rr_recovery_channel",None) is None:
            self._rr_recovery_channel=RecoveryChannel()
        source=dict(packet,cells=cells)
        if ref is not None:
            source.update(ref_pose=ref["map_pose"],ref_scale=ref["scale"],ref_anchor_xyz=ref.get("anchor_xyz"),
                          ref_rgb=ref["rgb"],ref_depth=ref["depth"])
        reply=self._rr_recovery_channel.infer(source,dict(step=t,epoch=epoch,previous=prev,
            bump=bool(self._last_motion_failed and prev==1),remaining=steps,
            token=[str(obs.episode_id),str(node.iid),self._rv_attempt],
            ref_box=list(map(int,ref["box"])) if ref is not None else None,
            recover=recovery,resume=resume))
        action=reply.get("action")
        if action is not None and action not in (1,2,3):
            raise ValueError("invalid recovered navigation action")
        self._rv_log(obs,node.iid,"recommended_action" if action else "blocked",
                     stage="route_worker",reason=reply["reason"],action=action)
        if action is not None:
            self._rr_saved_route=InspectionProgress.issued(str(obs.episode_id),node.iid,epoch,t,pose,
                packet["scale"],action,reply["remaining_actions"])
            return action
        self._rr_saved_route=None
        if reply["reason"]=="no_admitted_observation_pose":
            return self._turn_toward_box(obs,node,packet)
        if not recovery and steps>1 and reply["reason"] in ("no_safe_next_step","pose_or_feedback_changed"):
            self._rv_active["recover"]=True
            self._rv_attempt+=1
            return self._verification_view_action(obs,node)
        return None
