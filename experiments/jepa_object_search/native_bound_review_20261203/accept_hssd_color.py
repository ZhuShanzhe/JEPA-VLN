"""Verify the actual rendered RGB/masks and the disjoint HSSD house/material partitions."""
from collections import Counter,defaultdict
from itertools import combinations
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
OUT=HERE/'color_training_private'


def accept():
    rows=[];validations=[]
    for proof in sorted((OUT/'houses').glob('*/complete.json')):
        accepted=json.loads(proof.read_bytes())
        r=[json.loads(line) for line in proof.with_name('records.jsonl').read_bytes().splitlines()]
        assert accepted['rows']==len(r)==192 and all(v['house']==accepted['house'] for v in r)
        assert accepted['target_warm_vs_neutral_mae']>2 and accepted['room_warm_vs_neutral_mae']>0.1
        rows.extend(r);validations.append(accepted)
    assert len(validations)==18 and len({r['rgb'] for r in rows})==len(rows)==3456
    partitions=defaultdict(list)
    for r in rows:
        partitions[r['split']].append(r)
        assert r['label']==int(r['family'] in ('white','off_white'))
        for k in ('rgb','mask'):
            path=(OUT/r[k]).resolve();assert OUT in path.parents and path.is_file()
        with Image.open(OUT/r['rgb']) as image:
            assert image.size==(256,256) and image.mode=='RGB';image.verify()
        with Image.open(OUT/r['mask']) as mask:
            m=np.asarray(mask)
            assert m.shape==(256,256) and set(np.unique(m))=={0,255}
            assert np.count_nonzero(m)==r['semantic_pixels']>=550
    assert {k:len(v) for k,v in partitions.items()}=={'train':1920,'calibration':768,'test':768}
    for a,b in combinations(partitions.values(),2):
        for field in ['house','material','intrinsic_srgb']:
            f=lambda r:tuple(r[field]) if isinstance(r[field],list) else r[field]
            assert not set(map(f,a)).intersection(map(f,b))
    stats={}
    for k,ls in partitions.items():
        pos=sum(r['label'] for r in ls);assert 2*pos==len(ls)
        stats[k]=dict(images=len(ls),positive=pos,negative=len(ls)-pos,houses=len({r['house'] for r in ls}),
                     materials=len({r['material'] for r in ls}),families=dict(Counter(r['family'] for r in ls)))
    payload=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows)
    tmp=OUT/'manifest.jsonl.partial';tmp.write_text(payload);os.replace(tmp,OUT/'manifest.jsonl')
    med=lambda k:round(float(np.median([v[k] for v in validations])),3)
    report=dict(images=len(rows),splits=stats,material_formula_overlap=0,house_overlap=0,material_id_overlap=0,
        target_median_lighting_mae=med('target_warm_vs_neutral_mae'),background_median_lighting_mae=med('room_warm_vs_neutral_mae'),
        poses_per_material=2,light_setups=6,source='Habitat-Sim renderings of counterbalanced rigid objects in HSSD official training houses',
        manifest_sha256=hashlib.sha256(payload.encode()).hexdigest())
    (HERE/'hssd_color_acceptance.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':accept()
