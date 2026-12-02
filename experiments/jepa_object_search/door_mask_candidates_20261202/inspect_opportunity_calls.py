"""Join actual model/mapper calls to missed frames and test native SAM availability offline."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'private_sources/MOST-Nav'))
from mapping.sam_backend import SAMRefiner


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def main():
    os.umask(0o077)
    private = HERE/'private_opportunity_frames'
    verified = json.loads((private/'opportunities.json').read_bytes())
    action_file, = (HERE/'trials/full').glob('*/executed_actions_private.json')
    recorded = json.loads(action_file.read_bytes())
    traces = [p for p in (ROOT/'mapping_runtime/runs').glob('breakpoint_*/agent/action_trace.jsonl')
              if abs(p.stat().st_mtime-action_file.stat().st_mtime)<1200
              and [r['actual_action']['id'] for r in read_rows(p)]==recorded]
    trace, = traces
    records = read_rows(trace)
    agent = trace.parent
    mapper_id = json.loads((action_file.parent/'mapper/mapper_process.json').read_bytes())['run']
    mapper = ROOT/'mapping_runtime/runs'/mapper_id/'mapping'
    queries = read_rows(next((mapper/'diagnostics').glob('*queries.jsonl')))
    captions = read_rows(next((mapper/'diagnostics').glob('*frame_captions.jsonl')))
    calls = read_rows(agent/'vlm_calls.jsonl')
    decisions = read_rows(agent/'decision_trace.jsonl')
    events = read_rows(agent/'persistent_revisit.jsonl')
    native_sam = SAMRefiner(ckpt=str(ROOT/'mapping_runtime/weights/sam_vit_h_4b8939.pth'))
    assert native_sam.load(),native_sam.disabled_reason
    frame_stats = {}
    for row in verified['opportunities']:
        n = row['action_number']
        target = row['target_ordinal']
        action = records[n-1]
        fid = action['mapping_frame_id']
        if n not in frame_stats:
            keyframe = Image.open(mapper/'keyframes'/f'frame_{fid:06d}.png').convert('RGB')
            sim_rgb = Image.open(private/f'{n}_rgb.png').convert('RGB')
            raw = np.asarray(keyframe.resize((112,112)),dtype=float)
            expected = np.asarray(sim_rgb.resize((112,112)),dtype=float)
            mad = float(abs(raw-expected).mean())
            assert mad < 1
            rgb = np.ascontiguousarray(np.array(keyframe.resize((518,518),Image.Resampling.BICUBIC)))
            masks = native_sam.segment_all(rgb)
            frame_stats[n] = masks
        else:
            masks = frame_stats[n]
        target_img = Image.open(private/f'{n}_target_{target}.png')
        truth = np.array(target_img.resize((518,518),Image.Resampling.NEAREST))>0
        def get_match(mask):
            m = mask['mask'].astype(bool)
            common = int((m & truth).sum())
            return dict(mask_id=int(mask['mask_id']),iou=round(common/max(1,int((m|truth).sum())),4),
                        purity=round(common/max(1,int(m.sum())),4),coverage=round(common/max(1,int(truth.sum())),4))
        best = max(map(get_match,masks),key=lambda x:x['iou'],default=None)
        row.update(mapper_frame=fid,keyframe=action['mapping']['is_keyframe'],
                   action_name=action['actual_action']['name'],mode=action['agent_mode'],
                   decision_calls=sum(v['context'].get('step')==n-1 and v['kind']=='decision' for v in calls),
                   white_door_split_calls=sum(v['context'].get('step')==n-1 and v['kind']=='door_instance_split' for v in calls),
                   actual_sam_segment_calls=sum(v.get('frame_id')==fid and v['cmd']=='som_segment' for v in queries),
                   actual_sam_pick_calls=sum(v.get('frame_id')==fid and v['cmd']=='pick_segment' for v in queries),
                   caption_results=sum(v.get('frame_id')==fid and v['event']=='caption_result' for v in captions),
                   matching_source_events=sum(v['event']=='door_mask_depth' and v['source_step']==n-1 for v in events),
                   offline_mask_count=len(masks),offline_best_mask=best)
        row.pop('target_pixel_box')
        row.pop('frame_size')
    def tool_pick(step):
        return [dict(frame=z['request']['frame_id'],mask_ids=z['request']['mask_ids'],
                     queued=z['response']['result'].get('queued',False)) for d in decisions if d['step']==step-1
                for z in d['tools'] if z['request']['name']=='pick_segment']
    assert tool_pick(215)==[dict(frame=278,mask_ids=[1],queued=True)]
    assert tool_pick(219)==[dict(frame=282,mask_ids=[1],queued=True)]
    resolved = [z for d in decisions if d['step']==243 for z in d['tools'] if z['request']['name']=='resolve_duplicate']
    assert resolved[0]['response']['result']['reported'] and resolved[0]['request']['duplicate_of']==2
    commit, = [z for d in decisions if d['step']==243 for z in d['tools'] if z['request']['name']=='commit_candidates']
    assert commit['request']['reviews'][0]['candidate_id']=='c35' and commit['response']['result']['duplicate_review'][0]['frame_id']==278
    queued = []
    for v in calls:
        if v['context'].get('step')!=243 or v['kind']!='decision':
            continue
        for line in v['prompt'].splitlines():
            if not line.startswith('{') or 'queued_pick_results' not in line:
                continue
            try:
                queued.extend(json.loads(line).get('queued_pick_results',[]))
            except json.JSONDecodeError:
                continue
    assert any(x.get('frame_id')==278 and any(c.get('candidate_id')=='c35' for c in x.get('proposals',[])) for x in queued)
    assert any(x.get('frame_id')==282 and x.get('error') for x in queued)
    assert [(r['step']+1,r['event']) for r in events if 219<=r['step']+1<=244 and r['event'] in
            ('pick_evidence_delivered','pick_evidence_unavailable')]==[(232,'pick_evidence_delivered'),(243,'pick_evidence_unavailable')]
    verified['earlier_pick_requests'] = {'215':tool_pick(215),'219':tool_pick(219)}
    verified['older_candidate'] = dict(delivery_action=232, review_action=244, candidate='c35', source_frame=278,
                                       merged_with_already_reported_instance=2)
    (HERE/'six_opportunities.json').write_text(json.dumps(verified,indent=2)+'\n')
    for r in verified['opportunities']:
        print(r['action_number'],r['target_ordinal'],r['offline_mask_count'],r['offline_best_mask'])


if __name__=='__main__':
    main()
