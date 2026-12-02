"""Capture independent holdout target pixels only for post-hoc evaluation of frozen controls."""
import json
from unittest.mock import patch
import sys

import numpy as np
from PIL import Image
from cross_category import DATA,HERE,ROOT,RAW,rows,iou
sys.path[:0]=[str(ROOT/'jepa_reid_v20/collect'),str(ROOT/'jepa_reid_v20/model'),str(DATA)]
from build_frames import open_sim
from collect_views import inventory
from replay_depth import observe


def run():
    import habitat_sim
    targets={f['frame_id']:f for f in rows(DATA/'frames.jsonl')}
    cfg_class=habitat_sim.SimulatorConfiguration
    def cpu_cfg():
        cfg=cfg_class();cfg.gpu_device_id=-1
        return cfg
    for j,exam in enumerate(json.loads((HERE/'region_control_freeze.json').read_bytes())['frames'],4):
        f=targets[exam['frame']]
        det=np.array(exam['detector'])/384
        obj=max(f['boxes'],key=lambda o:iou(det,np.array(o['xyxy'])/384),default=None)
        if not obj or iou(det,np.array(obj['xyxy'])/384)<.5:continue
        assets=ROOT.parent/'jepa_vln_data_20261014/raw/hssd-hab-compat'
        with patch.object(habitat_sim,'SimulatorConfiguration',cpu_cfg):
            sim=open_sim(assets,f['house'])
        try:
            inventory(sim,assets)
            T=np.asarray(f['T_world_from_camera'])
            episode,_=observe(sim,dict(camera_heading_deg=f['camera_heading_deg'],
                                       pitch_deg=np.rad2deg(np.arcsin(T[1,2])),camera_xyz=T[:3,3]))
            mask=(episode['ids'].squeeze()==int(obj['instance'].split(':')[-1]))
            y,x=np.where(mask);bounds=[x.min(),y.min(),x.max()+1,y.max()+1]
            assert np.max(np.abs(np.array(bounds)-obj['xyxy']))<=1 and abs(mask.sum()-obj['pixels'])<=2
            np.save(RAW/'independent'/f'{j}_target.npy',
                    np.asarray(Image.fromarray(mask).resize((518,518),Image.Resampling.NEAREST)))
        finally:
            sim.close()


if __name__=='__main__':run()
