"""Offline recovery of the actual native reference mask for independent semantic scoring."""
from pathlib import Path
import json
import os
import sys
import numpy as np
from PIL import Image
from live_forecasts import gate_sources

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def main(arm):
    os.umask(0o077)
    sys.path.insert(0,str(ROOT/'private_sources/MOST-Nav'))
    from mapping.sam_backend import SAMRefiner
    receipt,=(HERE/'trials'/arm).glob('*/accepted.json')
    run=json.loads(receipt.read_bytes())['run_id']
    side=json.loads((receipt.parent/'mapper/mapper_process.json').read_bytes())['run']
    base=ROOT/'mapping_runtime/runs'
    logs=[json.loads(r) for r in (base/run/'agent/persistent_revisit.jsonl').read_bytes().splitlines()]
    calls=[json.loads(r) for r in (base/run/'agent/vlm_calls.jsonl').read_bytes().splitlines()]
    sources={r['source_step']+1:r['frame'] for r in logs if r['event']=='cue_review_started'}
    issued={}
    for r in logs:
        if r['event']=='cue_review_started':
            issued.setdefault(r['source_step']+1,set()).add(r['step'])
    refrows={tuple([int(r['reference_action']),*np.rint(r['reference_box']).astype(int)]):r for r in logs if r['event']=='instance_forecast_issued'}
    for gate in gate_sources(logs):
        source=int(gate['source_action'])
        sources.setdefault(source,int(gate['source_frame']))
        refrows.setdefault(tuple([source,*np.rint(gate['box']).astype(int)]),gate)
    model=SAMRefiner(ckpt=str(ROOT/'mapping_runtime/weights/sam_vit_h_4b8939.pth'))
    assert model.load()
    path=base/side/'mapping'
    qfile,=(path/'diagnostics').glob('*queries.jsonl')
    queries=[json.loads(s) for s in qfile.read_bytes().splitlines()]
    recovered={}
    for source in sorted({k[0] for k in refrows}):
        fid=sources.get(source)
        if fid is None:continue
        p=path/'keyframes'/f'frame_{fid:06d}.png'
        if not p.exists():continue
        picked={int(m) for r in queries if r.get('cmd')=='pick_segment' and r.get('frame_id')==fid for m in r.get('mask_ids',())}
        image=Image.open(p).convert('RGB').resize((518,518),Image.Resampling.BICUBIC)
        segments=model.segment_all(np.ascontiguousarray(image))
        candidates=[r for r in segments if int(r['mask_id']) in picked]
        # The same native endpoint may have selected a GPT point when the
        # suggested numbered region did not contain the provided point.
        byid={r['mask_id']:r for r in segments}
        for call in calls:
            if call.get('context',{}).get('step') not in issued.get(source,()) or call.get('kind')!='instance_region_review':continue
            for obj in (call.get('parsed_output') or {}).get('objects',[]):
                if obj.get('target_match')=='no':continue
                seed=np.asarray(obj.get('point'),dtype=float)
                if seed.shape!=(2,) or not np.isfinite(seed).all():continue
                hit=model.segment_at_point(np.ascontiguousarray(image),tuple(np.clip(seed*.518,0,517)))
                if hit:candidates.append(hit)
                chosen=byid.get(obj.get('mask_id'))
                if chosen is not None:
                    candidates.append(chosen)
        for key in refrows:
            if key[0]!=source:continue
            pairs=[r for r in candidates if tuple(r['bbox'])==tuple(key[1:])]
            if pairs and all(np.array_equal(pairs[0]['mask'],v['mask']) for v in pairs):
                recovered['_'.join(map(str,key))]=np.asarray(pairs[0]['mask'],dtype=np.uint8)
    np.savez_compressed(receipt.parent/'trial_masks_private.npz',**recovered)
    print('reference masks with unique native box and verified original mask or prompt',len(recovered),'of',len(refrows))


if __name__=='__main__':main(sys.argv[1])
