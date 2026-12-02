"""Regenerate semantic masks only after paid choices, and check exact archived annotations."""
from io import BytesIO
import csv
import json
import re
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=ROOT/'jepa_reid_v21/data'
RAW=HERE/'category_private'
sys.path[:0]=[str(ROOT/'jepa_reid_v20/collect'),str(ROOT/'jepa_reid_v20/model'),str(DATA)]
from build_frames import open_sim
from collect_views import inventory
from replay_depth import observe
from cross_category import iou,rows


def score():
    assets=ROOT.parent/'jepa_vln_data_20261014/raw/hssd-hab-compat'
    finished=json.loads((RAW/'known_choices.json').read_bytes())
    frames={r['frame_id']:r for r in rows(DATA/'frames.jsonl')}
    scored=[]
    for group in finished:
        first=frames[group['src']]
        source=max(first['boxes'],key=lambda o:iou(group['detector'],np.array(o['xyxy'])/384),default=None)
        if not source or iou(group['detector'],np.array(source['xyxy'])/384)<.5:
            scored.append(dict(category=group['category'],reason='source detector has no annotated match'))
            continue
        import habitat_sim
        config_class=habitat_sim.SimulatorConfiguration
        def software_config():
            cfg=config_class()
            cfg.gpu_device_id=-1
            return cfg
        with patch.object(habitat_sim,'SimulatorConfiguration',software_config):
            sim=open_sim(assets,first['house'])
        try:
            inventory(sim,assets)  # Apply original per-object semantic identifiers, in identical order.
            with (assets/'metadata/fpmodels-with-decomposed.csv').open() as f:
                tags={v['id']:(v['main_wnsynsetkey'] or v['wnsynsetkey']).split('.')[0] for v in csv.DictReader(f)}
            labels_by_sid={}
            for name,ob in sim.get_rigid_object_manager().get_objects_by_handle_substring('').items():
                asset=next((a for a in re.findall(r'[a-fA-F0-9]{40}',name) if a in tags),None)
                if asset is not None:labels_by_sid[int(ob.semantic_id)]=tags[asset]
            ident=source['instance']
            result=dict(category=group['category'])
            for stage,key,choices in [('reference','src','source_choices'),('future','dst','future_choices')]:
                r=frames[group[key]]
                labels=[v for v in r['boxes'] if v['instance']==ident]
                if not labels:
                    result[stage]=dict(same_instance_visible=False)
                    continue
                T=np.asarray(r['T_world_from_camera'])
                obs,_=observe(sim,dict(camera_heading_deg=r['camera_heading_deg'],
                                       pitch_deg=np.rad2deg(np.arcsin(T[1,2])),camera_xyz=T[:3,3]))
                original=np.asarray(Image.open(DATA/r['rgb']).convert('RGB'))
                memory=BytesIO()
                Image.fromarray(obs['rgb'][:,:,:3]).save(memory,format='JPEG',quality=93)
                memory.seek(0)
                reproduced=np.asarray(Image.open(memory)).astype(float)
                mae=float(np.abs(reproduced-original).mean())
                sid=int(ident.split(':')[-1])
                semantic=np.squeeze(obs['ids'])
                mask=(semantic==sid)
                yy,xx=np.where(mask)
                rect=np.array([xx.min(),yy.min(),xx.max()+1,yy.max()+1])
                assert np.max(np.abs(rect-labels[0]['xyxy']))<=1 and abs(mask.sum()-labels[0]['pixels'])<=2
                assert mae<2.,'Mismatch between generated semantic viewpoint and original RGB'
                pixels=np.asarray(Image.fromarray(mask).resize((518,518),Image.Resampling.NEAREST))
                labels_full=np.asarray(Image.fromarray(semantic.astype(np.int32)).resize((518,518),Image.Resampling.NEAREST))
                np.savez_compressed(RAW/f"holdout_{r['frame_id']}.npz",semantic=labels_full,target_id=sid)
                out=[]
                for obj in group[choices]:
                    pred=np.load(RAW/obj['mask_file']).astype(bool)
                    inter=int(np.count_nonzero(pred&pixels))
                    ids,area=np.unique(labels_full[pred],return_counts=True)
                    dominant=int(ids[np.argmax(area)])
                    out.append(dict(label=obj['label'],mask_iou=round(inter/max(1,int((pred|pixels).sum())),4),
                                    mask_purity=round(inter/max(1,int(pred.sum())),4),
                                    target_coverage=round(inter/max(1,int(pixels.sum())),4),
                                    dominant_semantic_type=labels_by_sid.get(dominant,'stage_or_unlabelled'),
                                    dominant_semantic_fraction=round(float(area.max()/pred.sum()),4)))
                result[stage]=dict(same_instance_visible=True,replayed_rgb_mae=round(mae,4),
                                   source_annotation_pixel_difference=int(mask.sum())-int(labels[0]['pixels']),
                                   scores=out)
            scored.append(result)
        finally:
            sim.close()
    (HERE/'category_pixel_scores.json').write_text(json.dumps(dict(
        stage='After the four paid initial draws. Same object ID in both views; semantic bounds and area checked against archived labels.',pairs=scored),indent=2)+'\n')
    print(json.dumps(scored),flush=True)


if __name__=='__main__':
    score()
