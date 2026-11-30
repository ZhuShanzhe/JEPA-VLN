"""Local CPU worker for frozen CLIP. Missing visual evidence leaves the original report eligible."""
from pathlib import Path
import base64
import json
import os
import select
import subprocess
import sys
import cv2
import numpy as np


class SemanticChannel:
    def __init__(self):
        self.process=None
        self.disabled=False

    def score(self,image,box,label):
        if self.disabled:return None
        try:
            if self.process is None:
                executable=os.environ.get("REPORT_CLIP_PYTHON",sys.executable)
                self.process=subprocess.Popen([executable,"-Bu",__file__,"serve"],stdin=subprocess.PIPE,
                     stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,env={**os.environ,"HF_HUB_OFFLINE":"1","OMP_NUM_THREADS":"1"})
            ok,png=cv2.imencode(".png",cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
            if not ok:return None
            req=dict(image=base64.b64encode(png).decode(),box=box.tolist(),label=label)
            self.process.stdin.write((json.dumps(req)+"\n").encode())
            self.process.stdin.flush()
            if not select.select([self.process.stdout],[],[],30)[0]:raise TimeoutError("local crop worker")
            return json.loads(self.process.stdout.readline())
        except (OSError,ValueError,TimeoutError):
            self.disabled=True
            self.close()
            return None

    def close(self):
        if self.process is not None:
            self.process.stdin.close()
            if self.process.poll() is None:self.process.terminate()
            self.process.wait()
            self.process=None


if __name__=="__main__":
    from semantic import Semantic
    model=Semantic()
    for line in sys.stdin:
        req=json.loads(line)
        png=np.frombuffer(base64.b64decode(req["image"]),np.uint8)
        rgb=cv2.cvtColor(cv2.imdecode(png,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        print(json.dumps(model.score(rgb,np.asarray(req["box"]),req["label"])),flush=True)
