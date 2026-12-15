"""MOST-Nav local waypoint bridge with measured, bounded recovery after localization gaps."""
import atexit
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"most_live_revisit"))
from live_revisit_agent import Channel, LiveRevisitAgent, camera_patch
from resume_plan import RouteLease
import sensor_bridge


class ResumeChannel(Channel):
    def __init__(self):
        self.temp=tempfile.TemporaryDirectory(prefix="resume_waypoint_",dir=os.environ.get("TMPDIR"))
        self.path=Path(self.temp.name)/"packet.npz"
        env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",CUDA_VISIBLE_DEVICES="")
        for key in ("LD_LIBRARY_PATH","PYTHONPATH","PYTHONHOME"):env.pop(key,None)
        python=ROOT.parent/"jepa_instance_bench_20261016/policy_env/bin/python"
        self.proc=subprocess.Popen([str(python),"-u",str(HERE/"resume_worker.py")],
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env)
        self.buffer=b""
        atexit.register(self.close)
        self.read("LIVE_READY",180)


class ResumeRevisitAgent(LiveRevisitAgent):
    def __init__(self):
        super().__init__()
        self._init_resume()

    def _init_resume(self):
        self._lease=None
        self._last_call=None
        self._last_result=None
        self._last_capture_key=None

    def _reset_live(self):
        super()._reset_live()
        self._lease=None
        self._last_call=None

    def _missing(self,obs,native,reason):
        lease=self._lease
        step=int(obs.step_count)
        if lease is not None:
            scan=lease.scan(native[0])
            if scan is not None:
                lease.issued(step,scan)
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
        action,arrived,stuck=native
        step=int(obs.step_count)
        key=(str(obs.episode_id),node.iid if node is not None else None)
        if self._live_key!=key:
            self._reset_live()
            self._live_key=key
        if arrived or node is None or node.reported or (action not in (1,2,3) and not stuck):
            self._note_live(obs,"native_priority",native=action,arrived=bool(arrived),has_instance=node is not None)
            self._reset_live()
            return native
        call=(key,step)
        if self._last_call==call:return self._last_result
        result=self._on_motion(obs,node,native)
        self._last_call=call
        self._last_result=result
        return result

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
            return native
        if chosen not in (1,2,3):raise ValueError("Illegal JEPA movement")
        if reply["reason"]=="scored_waypoint":
            self._lease=RouteLease(step,packet["map_pose"],packet["scale"],[chosen]+reply["remaining_actions"],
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
