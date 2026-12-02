"""Freeze three unused frames before generating any SAM ID / point controls."""
import json
from pathlib import Path
from cross_category import DATA,HERE,ROOT,rows,fingerprint


def main():
    existing=json.loads((HERE/'category_freeze.json').read_bytes())
    used={r['house'] for r in existing['pairs']}
    detections={r['frame_id']:r['boxes'] for r in rows(ROOT/'jepa_reid_v21/detector/predictions.jsonl')}
    frames=sorted(rows(DATA/'frames.jsonl'),key=lambda r:r['frame_id'])
    selected=[]
    for cat in ('mirror','stool','bookcase'):
        for f in frames:
            if f['split']!='test' or f['category']!=cat or f['house'] in used or f['view']!=0: continue
            if not detections[f['frame_id']]:continue
            d=max(detections[f['frame_id']],key=lambda r:r['score'])
            selected.append(dict(category=cat,house=f['house'],frame=f['frame_id'],detector=d['xyxy']))
            used.add(f['house'])
            break
    assert len(selected)==3
    out=dict(selection='First lexicographically sorted unseen-house view 0 with a source detection for each of mirror, stool, bookcase. Three different houses, excluding the two earlier cases. No region selection outputs consulted.',
             control='Using highest source detection, locate its source annotation by IoU >=0.5. Identify highest native-mask bbox IoU to that annotation, requiring >=0.5. First (largest) native distractor disjoint from annotated bounding box and detector. Use distance-transform interior points for each mask. Test correct/wrong ID crossed with correct/drifted point. No replacing unconstructible pairs. These are synthetic replies for isolated interface testing.',
             original_sha256=fingerprint(HERE/'category_freeze.json'),frames=selected)
    dest=HERE/'region_control_freeze.json'
    if dest.exists():assert json.loads(dest.read_bytes())==out
    else:dest.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(selected),flush=True)


if __name__=='__main__':main()
