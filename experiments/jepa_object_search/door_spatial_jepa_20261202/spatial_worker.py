"""Keep spatial inference in the policy environment and batch candidate crops."""
import atexit
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'jepa_reid_v20/adapter'))
from model_worker import MatcherProcess


class SpatialProcess(MatcherProcess):
    def __init__(self, checkpoint, device='cpu'):
        python=ROOT.parent/'jepa_instance_bench_20261016/policy_env/bin/python'
        self.process=subprocess.Popen(
            [str(python),'-u',str(Path(__file__).resolve()),str(checkpoint),device],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'})
        atexit.register(self.close)
        try:
            if self.read(150)!={'ready':True}:
                raise RuntimeError('spatial matcher did not start')
        except Exception:
            self.close()
            raise

    def compare_views(self,images,boxes,geometry):
        if not (2<=len(images)==len(boxes)==len(geometry)<=8):
            raise ValueError('invalid number of spatial views')
        buf=io.BytesIO()
        np.savez(buf,boxes=np.asarray(boxes,float),geometry=np.asarray(geometry,np.float32),
                 **{f'image_{i}':np.frombuffer(b,np.uint8) for i,b in enumerate(images)})
        data=buf.getvalue()
        self.process.stdin.write(struct.pack('>I',len(data)))
        self.process.stdin.write(data)
        self.process.stdin.flush()
        result=self.read(60)
        if 'error' in result:
            raise RuntimeError(result['error'])
        return result


def reply(root,weights,device):
    import torch
    from spatial_head import Encoder, encode, load_head, raster_inputs

    torch.set_num_threads(4)
    stream=sys.stdin.buffer
    out=sys.stdout
    sys.stdout=sys.stderr
    encoder=Encoder(root).to(device).eval()
    head,threshold=load_head(weights,device)
    print(json.dumps({'ready': True}),file=out,flush=True)
    while header:=stream.read(4):
        size,=struct.unpack('>I',header)
        if size>64*1024*1024:
            raise ValueError('oversized spatial matcher packet')
        try:
            with np.load(io.BytesIO(stream.read(size)),allow_pickle=False) as values:
                boxes=values['boxes']
                geom=torch.from_numpy(values['geometry']).to(device)
                crop=[raster_inputs(values[f'image_{i}'].tobytes(),box) for i,box in enumerate(boxes)]
            with torch.inference_mode():
                obj,scene=encode(encoder,crop)
                num=len(obj)-1
                scores=head(obj[:1].expand(num,-1), obj[1:], scene[:1].expand(num,-1),scene[1:],
                            geom[:1].expand(num,-1),geom[1:])[0].sigmoid()
                row=dict(scores=scores.cpu().tolist(),threshold=threshold)
            if not np.isfinite(row['scores']).all():
                raise ValueError('invalid spatial scores')
        except (RuntimeError, ValueError, OSError, KeyError, IndexError) as exc:
            row=dict(error=type(exc).__name__)
        print(json.dumps(row,allow_nan=False),file=out,flush=True)


if __name__=='__main__':
    reply(ROOT,Path(sys.argv[1]),sys.argv[2])
