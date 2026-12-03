"""Publish only complete RGB/mask pairs with house and reflectance isolation across both capture campaigns."""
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


def check():
    baseline=HERE.parent/'native_bound_review_20261203/color_training_private/manifest.jsonl'
    old=[json.loads(l) for l in baseline.read_bytes().splitlines()]
    ls=[];proof=[]
    for f in sorted((OUT/'houses').glob('*/complete.json')):
        r=json.loads(f.read_bytes()); rows=[json.loads(l) for l in f.with_name('records.jsonl').read_bytes().splitlines()]
        assert r['rows']==len(rows)>=420 and r['rows']+r['excluded']==480
        assert r['target_lighting_mae']>3 and r['room_lighting_mae']>.1
        proof.append(r);ls.extend(rows)
    assert len(proof)==17 and len({r['rgb'] for r in ls})==len(ls)
    groups=defaultdict(list)
    for r in ls:
        groups[r['split']].append(r)
        assert r['label']==int(r['family'] in ('white','off_white'))
        cp=OUT/r['rgb'];mp=OUT/r['mask']
        assert OUT in cp.resolve().parents and OUT in mp.resolve().parents
        with Image.open(cp) as img:
            assert img.size==(256,256) and img.mode=='RGB';img.verify()
        with Image.open(mp) as binary:
            m=np.asarray(binary);assert m.shape==(256,256) and set(np.unique(m))=={0,255}
            assert np.count_nonzero(m)==r['semantic_pixels']>=350
    assert {k:len({r['house'] for r in v}) for k,v in groups.items()}=={'train':10,'calibration':3,'test':4}
    for a,b in combinations([old,*groups.values()],2):
        for field in ['house','intrinsic_srgb','material']:
            key=lambda v:tuple(v[field]) if isinstance(v[field],list) else v[field]
            assert not set(map(key,a)).intersection(map(key,b))
    report={}
    for k,rows in groups.items():
        pos=sum(r['label'] for r in rows); assert .47*len(rows)<=pos<=.53*len(rows)
        report[k]=dict(images=len(rows),positive=pos,negative=len(rows)-pos,materials=len({r['material'] for r in rows}),
            houses=len({r['house'] for r in rows}),families=dict(Counter(r['family'] for r in rows)))
    contents=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in ls)
    tmp=OUT/'manifest.jsonl.partial';tmp.write_text(contents);os.replace(tmp,OUT/'manifest.jsonl')
    final=dict(images=len(ls),splits=report,overlap_with_first_campaign=False,overlap_within_campaign=False,
        target_day_to_lamp_median_absolute_difference=float(np.median([p['target_lighting_mae'] for p in proof])),
        room_day_to_lamp_median_absolute_difference=float(np.median([p['room_lighting_mae'] for p in proof])),
        quality_filtered=sum(p['excluded'] for p in proof),planned_exposures=17*480,
        acceptance_rules='Minimum 350 visible pixels; raw target entirely black or saturated on >85% excluded; at most 60% image coverage.',
        manifest_sha256=hashlib.sha256(contents.encode()).hexdigest())
    (HERE/'diversity_acceptance.json').write_text(json.dumps(final,indent=2)+'\n');print(json.dumps(final))


if __name__=='__main__':check()
