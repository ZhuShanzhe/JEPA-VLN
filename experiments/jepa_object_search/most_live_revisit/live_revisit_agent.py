"""MOST-Nav plus the frozen local JEPA route scorer. Native target registration and REPORT own all results."""
import atexit
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import math
import tempfile
import time

import numpy as np

from agents.nav_agent import NavAgent

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.append(str(ROOT/"layout_map_bridge_20261129"))
from layout_memory import DX,DZ


def camera_patch(agent,packet):
    grid=agent._frontier_grid
    x,y,h=packet["map_pose"]
    scale=float(packet["scale"])
    if grid is None or not np.isclose(grid.unit_per_m*scale,1.,rtol=.001):
        return None
    # Only consume the same registered native map that the unmodified baseline has.
    # In particular the adapter never asks the benchmark observation for its GPS or depth.
    wx=x+(DZ*math.cos(h)+DX*math.sin(h))/scale
    wy=y+(DZ*math.sin(h)-DX*math.cos(h))/scale
    ix=np.floor((wx-grid.origin[0])/grid.res).astype(int)
    iy=np.floor((wy-grid.origin[1])/grid.res).astype(int)
    inside=(ix>=0)&(iy>=0)&(ix<grid.free.shape[1])&(iy<grid.free.shape[0])
    row,col=iy[inside],ix[inside]
    cells=np.zeros_like(DX,dtype=np.uint8)
    cells[inside]=np.where(grid.obstacle[row,col],2,
                            (grid.geometry_observed[row,col]&grid.free[row,col]).astype(np.uint8))
    return cells if cells.any() else None


class Channel:
    def __init__(self):
        self.temp=tempfile.TemporaryDirectory(prefix="live_revisit_",dir=os.environ.get("TMPDIR"))
        self.path=Path(self.temp.name)/"packet.npz"
        env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",CUDA_VISIBLE_DEVICES="")
        for k in ("PYTHONPATH","LD_LIBRARY_PATH","PYTHONHOME"):
            env.pop(k,None)
        python=ROOT.parent/"jepa_instance_bench_20261016/policy_env/bin/python"
        self.proc=subprocess.Popen([str(python),"-u",str(HERE/"live_worker.py")],
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env)
        self.buffer=b""
        atexit.register(self.close)
        self.read("LIVE_READY",180)

    def read(self,prefix,timeout):
        end=time.monotonic()+timeout
        pattern=prefix.encode()
        while True:
            while b"\n" in self.buffer:
                line,self.buffer=self.buffer.split(b"\n",1)
                if line.startswith(pattern):return line[len(pattern):].decode().strip()
            wait=end-time.monotonic()
            if wait<=0 or not select.select([self.proc.stdout],[],[],wait)[0]:
                raise TimeoutError("JEPA local inference exceeded engineering timeout")
            block=os.read(self.proc.stdout.fileno(),65536)
            if not block:raise RuntimeError("JEPA worker exited before inference response")
            self.buffer+=block

    def infer(self,packet,meta):
        extra={k:packet[k] for k in ("ref_rgb","ref_depth","ref_pose","ref_scale","ref_anchor_xyz","anchor_xyz")
               if k in packet and packet[k] is not None}
        np.savez(self.path,rgb=packet["rgb"],depth=packet["depth"],map_pose=packet["map_pose"],
                 scale=packet["scale"],cells=packet["cells"],**extra)
        self.proc.stdin.write((json.dumps(dict(path=str(self.path),meta=meta))+"\n").encode())
        self.proc.stdin.flush()
        return json.loads(self.read("LIVE_RESULT ",60))

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        try:self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        self.temp.cleanup()


class LiveRevisitAgent(NavAgent):
    def __init__(self):
        super().__init__()
        self._live_channel=None
        self._live_key=None
        self._live_epoch=None
        self._live_generation=0
        self._live_issued_step=None
        self._live_anchored=False
        self._live_log=Path(self.output_dir)/"revisit_decisions.jsonl"

    def _note_live(self,obs,stage,**stats):
        row=dict(episode=str(obs.episode_id),step=int(obs.step_count),stage=stage,**stats)
        with self._live_log.open("a") as f:f.write(json.dumps(row)+"\n")

    def _reset_live(self):
        self._live_generation+=1
        self._live_issued_step=None
        self._live_anchored=False

    def _nav_action(self,observation):
        native=super()._nav_action(observation)
        node=self.instance_store.get(self.target_instance_id) if self.target_instance_id is not None else None
        return self._local_choice(observation,node,native)

    def _local_choice(self,obs,node,native):
        action,arrived,stuck=native
        step=int(obs.step_count)
        key=(str(obs.episode_id), node.iid if node is not None else None)
        if key!=self._live_key:
            self._reset_live()
            self._live_key=key
        if arrived or node is None or node.reported or (action not in (1,2,3) and not stuck):
            self._note_live(obs,"native_priority",native=action,arrived=bool(arrived),stuck=bool(stuck),
                            has_instance=node is not None)
            self._reset_live()
            return native
        if self._live_issued_step is not None and step!=self._live_issued_step+1:
            self._reset_live()
        from sensor_bridge import project_native
        packet,reason=project_native(self,obs,node)
        bump=bool(self._last_motion_failed and obs.previous_action==1)
        if packet is None:
            distance=self._instance_distance_m(node)
            close=distance is not None and distance<=self.report_near_dist_m
            # Ask the native mapper to finish this observed RGB frame only where local
            # motion might be useful. The blocking mapper operation performs no physical action.
            if bump or stuck or (close and action==1):
                from sensor_bridge import project_current_after_capture
                prior_reason=reason
                packet,reason=project_current_after_capture(self,obs,node)
                self._note_live(obs,"capture",prior_reason=prior_reason,result=reason,
                                **getattr(self,"_jepa_last_capture_metrics",{}))
        if packet is None:
            self._note_live(obs,"native_fallback",reason=reason,native=action,stuck=bool(stuck))
            if self._live_issued_step is not None:self._reset_live()
            return native
        revision=packet.get("map_revision") or {}
        epoch=revision.get("num_loop_closures")
        if epoch!=self._live_epoch:
            self._reset_live()
            self._live_epoch=epoch
        cells=camera_patch(self,packet)
        if cells is None:
            self._note_live(obs,"native_fallback",reason="unobserved_or_unscaled_map",native=action)
            if self._live_issued_step is not None:self._reset_live()
            return native
        packet=dict(packet,cells=cells)
        reference=None
        ref_reason=None
        if not self._live_anchored and packet.get("box") is None:
            from sensor_bridge import project_registered
            reference,ref_reason=project_registered(self,obs,node)
            if reference is None:
                self._note_live(obs,"native_fallback",reason="registered_source_"+ref_reason,native=action)
                return native
            if packet["map_revision"]!=reference["map_revision"]:
                self._note_live(obs,"native_fallback",reason="reference_current_snapshot_mismatch",native=action)
                return native
            packet.update(ref_rgb=reference["rgb"],ref_depth=reference["depth"],ref_pose=reference["map_pose"],
                          ref_scale=reference["scale"],ref_anchor_xyz=reference.get("anchor_xyz"))
        if self._live_channel is None:self._live_channel=Channel()
        box=packet.get("box")
        meta=dict(segment=json.dumps([key,self._live_generation]),step=step,
                  native_action=None if action is None else int(action),stuck=bool(stuck),
                  bump=bump,
                  box=None if box is None else list(map(int,box)),available=max(0,300-step),
                  ref_box=None if reference is None else list(map(int,reference["box"])))
        reply=self._live_channel.infer(packet,meta)
        self._live_anchored=reply["reason"] not in ("scale_changed","nonconsecutive_metric_origin","no_source_box_depth")
        chosen=reply.get("action")
        self._note_live(obs,"worker",native=action,stuck=bool(stuck),has_source_box=box is not None,
                        mapper_frame=packet.get("frame_id"),current_source=packet.get("source"),
                        memory_source=None if reference is None else reference.get("source"),
                        scale_source=getattr(self,"scale_source",None),**reply)
        if chosen is None:
            self._live_issued_step=None
            return native
        if chosen not in (1,2,3):raise ValueError("JEPA must return a planar movement")
        self._live_issued_step=step
        return int(chosen),False,False
