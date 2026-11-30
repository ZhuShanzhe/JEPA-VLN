"""Offline RGB detections on unaltered RGB available to the native mapper at each frame."""
import json,os,sys
from pathlib import Path
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;RT=ROOT/'mapping_runtime'
sys.path.insert(0,str(ROOT/'jepa_reid_v21/detector'))
from proposal_worker import ProposalWorker
def read(p):return json.loads(p.read_bytes())
def main():
    os.umask(0o077);out=HERE/'private';out.mkdir(exist_ok=True)
    early='--early' in sys.argv
    model=ProposalWorker(ROOT/'b_verification/env/bin/python',ROOT,'cuda',mode='base')
    try:
        blank=model.detect(np.zeros((512,512,3),dtype=np.uint8),'doorway. open door. corridor opening')
        print('blank',len(blank),flush=True)
        for r in read(RT/'pilots/jepa_round1_five_20261120/panel.json')['rows']:
            n=r['ordinal']
            if n not in (1,14,21,32):continue
            ref=read(RT/'pilots/most_live_revisit_20261129/comparison/accepted/second'/(r['episode_id']+'.json'))
            result=Path(ref['result']);records=[json.loads(l) for l in (result.parent/'agent/action_trace.jsonl').read_text().splitlines()]
            frames=RT/'runs'/ref['evidence']['server_run']/'mapping/diagnostics'/(r['episode_id']+'_frames')
            spec={}
            for a in records:
                t=a['step'];fid=a['mapping_frame_id']
                if t not in (range(0,29,2) if early else range(122,151,2)):continue
                f=frames/('rgb_%06d.jpg'%fid) if fid is not None else None
                if not f or not f.is_file():spec[t]=None;continue
                im=np.asarray(Image.open(f).convert('RGB'))
                result=model.detect(im,'doorway. open door. corridor opening')
                h,w=im.shape[:2]
                spec[t]=[dict(xyxy=(np.array(q['xyxy'])/[w,h,w,h]).tolist(),score=q['score'],phrase=q['phrase']) for q in result]
            (out/(f'early_rgb_{n}.json' if early else f'rgb_{n}.json')).write_text(json.dumps(spec))
            print(n,len(spec),[(k,len(v)) for k,v in spec.items() if v],flush=True)
    finally:model.close()
if __name__=='__main__':main()
