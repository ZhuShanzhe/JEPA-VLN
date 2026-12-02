"""Offline reconstruction of native SAM choices from the exact archived images and IDs."""
from pathlib import Path
import json
import os
import sys

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def recover():
    os.umask(0o077)
    receipt,=(HERE/'trials/native_route').glob('*/accepted.json')
    folder=receipt.parent
    data=json.loads((folder/'decision_evidence_private.json').read_bytes())
    side=json.loads((folder/'mapper/mapper_process.json').read_bytes())['run']
    mapper=ROOT/'mapping_runtime/runs'/side/'mapping'
    qpath,=(mapper/'diagnostics').glob('*queries.jsonl')
    queries=[json.loads(v) for v in qpath.read_bytes().splitlines()]
    footprints={}
    picks=[]
    returned=set()
    for row in data['decisions']:
        for tool in row['tools']:
            req=tool['request']
            out=tool.get('response',{}).get('result') or {}
            if req.get('name')=='propose_candidates' and out.get('frame_id') is not None:
                fid=int(out['frame_id'])
                for m in out.get('masks',[]):
                    footprints[(fid,int(m['mask_id']))]=m.get('area_frac')
            if req.get('name')=='pick_segment':
                for mid in req.get('mask_ids',[]):
                    picks.append((int(req['frame_id']),int(mid)))
                for proposal in out.get('proposals',[]):
                    if isinstance(proposal,dict) and proposal.get('mask_id') is not None:
                        returned.add((int(out.get('frame_id',req['frame_id'])),int(proposal['mask_id'])))
    invoked={(int(v['frame_id']),int(mid)) for v in queries if v.get('cmd')=='pick_segment'
             for mid in v.get('mask_ids',[])}
    real={(int(v['frame_id']),int(mid)) for v in queries if v.get('cmd')=='pick_segment'
          and v.get('num_candidates',0)==len(v.get('mask_ids',[])) for mid in v.get('mask_ids',[])}|returned
    keys=sorted(invoked|real|set(picks)|set(footprints))
    sys.path.insert(0,str(ROOT/'private_sources/MOST-Nav'))
    from mapping.sam_backend import SAMRefiner
    results={}
    records=[]
    if keys:
        model=SAMRefiner(ckpt=str(ROOT/'mapping_runtime/weights/sam_vit_h_4b8939.pth'))
        assert model.load()
    for fid in sorted({k[0] for k in keys}):
        src=mapper/'keyframes'/f'frame_{fid:06d}.png'
        segments={}
        if src.is_file():
            image=Image.open(src).convert('RGB').resize((518,518),Image.Resampling.BICUBIC)
            segments={int(v['mask_id']):v for v in model.segment_all(np.ascontiguousarray(image))}
        for k in (k for k in keys if k[0]==fid):
            mid=k[1]
            v=segments.get(mid)
            record=dict(frame=fid,mask_id=mid,requested=k in picks,invoked=k in invoked,executed=k in real,offered=k in footprints,
                        verification='missing_frame_or_native_mask')
            if v is not None:
                area=float(np.asarray(v['mask'],bool).mean())
                orig=footprints.get(k)
                record['area_check']=None if orig is None else round(abs(area-float(orig)),6)
                if orig is not None and record['area_check']>.001:
                    record['verification']='mismatched_original_area'
                else:
                    record['verification']='same_id_area_verified' if orig is not None else 'same_native_id_no_preview_area'
                    results[f'{fid}_{mid}']=np.asarray(v['mask'],np.uint8)
                    record['box']=list(map(int,v['bbox']))
            records.append(record)
    (folder/'mask_recovery_private.json').write_text(json.dumps(records))
    np.savez_compressed(folder/'recovered_native_masks_private.npz',**results)
    print('requested',len(set(picks)),'executed',len(real),'recovered',len(results),flush=True)


if __name__=='__main__':
    recover()
