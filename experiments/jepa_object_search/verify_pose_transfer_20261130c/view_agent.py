import atexit
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"most_live_revisit"))
from live_revisit_agent import Channel,camera_patch
import sensor_bridge


class ViewChannel(Channel):
    def __init__(self):
        self.temp=tempfile.TemporaryDirectory(prefix="verify_view_",dir=os.environ.get("TMPDIR"))
        self.path=Path(self.temp.name)/"packet.npz"
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                 HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        for key in ("LD_LIBRARY_PATH","PYTHONPATH","PYTHONHOME"):env.pop(key,None)
        interpreter=os.environ.get("MOST_POLICY_PYTHON",ROOT.parent/"jepa_instance_bench_20261016/policy_env/bin/python")
        self.proc=subprocess.Popen([str(interpreter),"-u",str(HERE/"worker.py")],
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env)
        self.buffer=b""
        atexit.register(self.close)
        self.read("LIVE_READY",180)


class VerificationViewMixin:
    def _verification_view_action(self,obs,node):
        packet,why=sensor_bridge.project_native(self,obs,node)
        if packet is None:return None
        ref,why=sensor_bridge.project_registered(self,obs,node)
        if ref is None or ref["map_revision"]!=packet["map_revision"]:return None
        cells=camera_patch(self,packet)
        epoch=packet["map_revision"].get("num_loop_closures")
        if cells is None or epoch is None:return None
        if getattr(self,"_verify_channel",None) is None:self._verify_channel=ViewChannel()
        source=dict(packet,cells=cells,ref_pose=ref["map_pose"],ref_scale=ref["scale"],
                    ref_anchor_xyz=ref.get("anchor_xyz"),ref_rgb=ref["rgb"],ref_depth=ref["depth"])
        budget=self.max_review_actions-self._rr_pending.get(node.iid,{}).get("actions",0)
        meta=dict(step=int(obs.step_count),epoch=epoch,previous=getattr(obs,"previous_action",None),
                  bump=bool(getattr(self,"_last_motion_failed",False) and obs.previous_action==1),
                  remaining=max(0,min(budget,14,int(obs.max_steps)-int(obs.step_count)-1)),
                  token=[str(obs.episode_id),str(node.iid)],ref_box=list(map(int,ref["box"])))
        reply=self._verify_channel.infer(source,meta)
        if reply.get("action") not in (None,1,2,3):raise ValueError("invalid verification action")
        return reply.get("action")
