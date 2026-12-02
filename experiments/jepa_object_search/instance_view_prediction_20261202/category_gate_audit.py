"""Replay the live source acceptance gate using the four fixed, previously paid selections."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import live_test

HERE=Path(__file__).resolve().parent
RAW=HERE/'category_private'


def main():
    file=HERE/'instance_handoff.py'
    sys.modules['instance_agent']=live_test.agent_module
    spec=importlib.util.spec_from_file_location('audit_instance_handoff',file)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    groups=json.loads((RAW/'known_choices.json').read_bytes())
    decisions=[]
    for item in groups:
        for key,at_start in [('source_choices',True),('future_choices',False)]:
            cue=np.array(item['detector' if at_start else 'forecast'])*518
            fid=item['src' if at_start else 'dst']
            ann=np.load(RAW/f'holdout_{fid}.npz');target=ann['semantic']==ann['target_id']
            made=[]
            checked=[]
            for idx,proposal in enumerate(item[key]):
                rect=np.asarray(proposal['box'])*518
                mask=np.load(RAW/proposal['mask_file'])
                truth_iou=(mask&target).sum()/max(1,(mask|target).sum())
                keep,portion,covered=module.source_support(cue,rect)
                checked.append(dict(index=idx,region_in_cue=round(portion,4),cue_covered=round(covered,4),
                                   would_admit=keep,mask_iou_against_same_instance=round(float(truth_iou),4)))
                made.append(dict(native=dict(candidate_id=idx,bbox=rect)))
            logs=[]
            frame=SimpleNamespace(roi=cue,frame=1,step=1)
            group=SimpleNamespace(first=frame)
            obj=module.BoundInstanceViewAgent.__new__(module.BoundInstanceViewAgent)
            obj._door=group
            obj._pending_door_color=None
            obj._door_event=lambda *a,**kw:logs.append((a[1],kw))
            obj._deferred_sources=[]
            with patch.object(module.InstanceViewAgent,'_metric_frame',return_value=(made,[],0.)):
                result=obj._metric_frame(SimpleNamespace(step_count=1),frame,None,{})
            assert [r['native']['candidate_id'] for r in result[0]]==[r['index'] for r in checked if r['would_admit']]
            decisions.append(dict(category=item['category'],stage='initial_reference' if at_start else 'prospective_reference_only',
                candidates=checked,kept=len(result[0]),all_rejected=not bool(result[0]),
                newly_correct=0))
    out=dict(source_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),additional_api_calls=0,
             protocol='Call original source_support and _metric_frame on frozen native regions with depth-gate success assumed to isolate region acceptance. Initial-reference rows correspond to runtime applicability. Future rows are diagnostic if reused as new source; they are not normally gated during an ongoing pair.',rows=decisions)
    (HERE/'category_gate_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)


if __name__=='__main__':
    main()
