"""Read physical replay labels after evaluation and trace each report to its contemporaneous sources."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np


HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'native_cue_queue_20261203'))
import cue_attribution as audit


def run(stage, arm, attribution):
    receipt,=(stage/'trials'/arm).glob('*/accepted.json')
    trial=receipt.parent
    _, _, evidence, _, reviews, _, _=audit.indices(trial,audit.read(receipt))
    info=audit.read(attribution)
    target_ids=audit.read(trial/'attribution_meta_private.json')['target_ids']
    native=audit.read(trial/'cue_actual_masks_private.json')
    proposals=evidence['proposals']
    by_cid={}
    with np.load(trial/'attribution_views_private.npz') as frames, np.load(trial/'cue_actual_masks_private.npz') as masks:
        actions=frames['semantic_actions'].tolist()
        labels=frames['semantic']
        for row,review in zip(info['source_masks'],reviews):
            if not row['scorable']:
                continue
            assert row['review_action']==review['action'] and row['kind']==review['kind']
            action=row['source_action'];frame=review['fid']
            semantic=labels[actions.index(action)]
            for picked in row['selected']:
                if not picked['match']:
                    continue
                mid=picked['mask_id'];mask=masks[f'{frame}_{mid}'].astype(bool)
                assert mask.any()
                n=int(mask.sum())
                fractions=[];ious=[]
                for target in target_ids:
                    expected=semantic==target
                    shared=int((mask&expected).sum())
                    fractions.append(round(shared/n,5))
                    ious.append(round(shared/int((mask|expected).sum()),4))
                assert np.allclose(ious,picked['match']['iou'],atol=0.00011)
                box=native[str(frame)]['masks'][str(mid)]
                for proposal in proposals:
                    if proposal['frame_id']==frame and proposal['bbox']==box:
                        record=dict(source_action=action,mask_id=mid,target_iou=ious,target_pixel_fractions=fractions,
                                    semantic_class=picked['match']['dominant'],semantic_class_fraction=picked['match']['purity'])
                        cid=proposal['candidate_id']
                        if cid in by_cid: assert by_cid[cid]==record
                        by_cid[cid]=record
    obs={o['oid']:by_cid.get(o['candidate_id']) for o in evidence['observations']}
    def describe(ids):
        sources=[dict(observation_id=i,**obs[i]) for i in ids if obs.get(i)]
        unresolved=[i for i in ids if not obs.get(i)]
        full_evidence=any(s['target_iou'][4]>=.5 for s in sources)
        clean=bool(sources) and full_evidence and not unresolved and all(
            s['target_pixel_fractions'][4]>=.9 for s in sources)
        return dict(observation_count=len(ids),unresolved_observations=unresolved,
                    clean_target5_with_complete_view=clean,bound_sources=sources)
    claims=[dict(action=c['step']+1,instance=c['instance_id'],**describe(c['observation_ids']))
            for c in evidence['claims'] if c['step']>=228]
    nodes=[dict(instance=n['iid'],**describe(n['observation_ids'])) for n in evidence['nodes']
           if any(obs.get(i) and obs[i]['target_iou'][4]>=.5 for i in n['observation_ids'])]
    result=dict(claims=claims,nodes_with_target5_anchor=nodes,any_clean_target5_node=any(
        n['clean_target5_with_complete_view'] for n in nodes),any_clean_target5_claim=any(
        c['clean_target5_with_complete_view'] for c in claims),
        diagnostic_rule='At least one source with target IoU >=0.5, each stated source >=90% target pixels, and every observation identified.')
    audit.write(stage/'source_identity_summary.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',type=Path)
    parser.add_argument('arm')
    parser.add_argument('attribution',type=Path)
    args=parser.parse_args()
    run(args.stage,args.arm,args.attribution)
