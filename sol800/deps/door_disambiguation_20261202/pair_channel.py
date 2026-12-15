import atexit
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from recovery_agent import ViewChannel


class PairChannel(ViewChannel):
    def __init__(self,worker_path=None):
        here=Path(__file__).resolve().parent
        python=os.environ.get("MOST_POLICY_PYTHON",here.parents[1]/"jepa_instance_bench_20261016/policy_env/bin/python")
        self.temp=tempfile.TemporaryDirectory(prefix="door_pair_")
        self.path=Path(self.temp.name)/"input.npz"
        env={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
             "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
        for key in ("LD_LIBRARY_PATH","PYTHONHOME","PYTHONPATH"):
            env.pop(key,None)
        self.proc=subprocess.Popen([str(python),"-u",str(worker_path or here/"pair_view_worker.py")],
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env)
        self.buffer=b""
        atexit.register(self.close)
        self.read("LIVE_READY",180)

    def infer_pair(self,packet,ref,meta):
        np.savez(self.path,rgb=packet["rgb"],depth=packet["depth"],cells=packet["cells"],
                 anchors=ref["anchors"],boxes=ref["boxes"],**{f"crop_{i}":p for i,p in enumerate(ref["crops"])})
        self.proc.stdin.write((json.dumps(dict(path=str(self.path),meta=meta))+"\n").encode())
        self.proc.stdin.flush()
        return json.loads(self.read("LIVE_RESULT ",90))
