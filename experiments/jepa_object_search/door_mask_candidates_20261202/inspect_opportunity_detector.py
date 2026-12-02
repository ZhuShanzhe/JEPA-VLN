"""Run the live raw-cue detector on replay RGB, including the images skipped by its sampling cadence."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/'persistent_revisit_20261201'),str(ROOT/'jepa_reid_v21/detector')]
from persistent_agent import usable_box
from proposal_worker import ProposalWorker


def main():
    os.umask(0o077)
    private = HERE/'private_opportunity_frames'
    summary = json.loads((HERE/'six_opportunities.json').read_bytes())
    source = {(r['action_number'],r['target_ordinal']):r for r in
              json.loads((private/'opportunities.json').read_bytes())['opportunities']}
    worker = ProposalWorker(ROOT/'b_verification/env/bin/python',ROOT,'cuda','base')
    saved = {}
    try:
        for row in summary['opportunities']:
            n = row['action_number']
            if n not in saved:
                bgr = cv2.imread(str(private/f'{n}_rgb.png'))
                rgb = cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),(518,518),interpolation=cv2.INTER_AREA)
                saved[n] = sorted(worker.detect(rgb,'door'),key=lambda v:-v['score'])
            boxes = saved[n]
            raw = source[n,row['target_ordinal']]
            target = np.asarray(raw['target_pixel_box'])*518/raw['frame_size'][0]
            pairs = []
            for i,r in enumerate(boxes[:2]):
                b = np.asarray(r['xyxy'])
                area = np.prod(np.maximum(np.minimum(b[2:],target[2:])-np.maximum(b[:2],target[:2]),0))
                total = np.prod(b[2:]-b[:2])+np.prod(target[2:]-target[:2])-area
                usable = bool(usable_box(SimpleNamespace(frame_id=row['mapper_frame'],bbox=b)))
                pairs.append(dict(rank=i+1,confidence=round(float(r['score']),4),usable_box=usable,
                                  passes_raw_cue=usable and r['score']>=.52,target_box_iou=round(float(area/total),4)))
            row.update(raw_cue_sampling_slot=(n-1)%6==0,offline_top_detector_boxes=pairs)
            print(n,row['target_ordinal'],pairs,flush=True)
    finally:
        worker.close()
    (HERE/'six_opportunities.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    main()
