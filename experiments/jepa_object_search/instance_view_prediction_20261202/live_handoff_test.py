"""Independently run the explicit handoff adapter with the same fixed checkpoint."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import live_test

if __name__=='__main__':
    out=Path(sys.argv[1])
    arm=sys.argv[2] if len(sys.argv)>2 else 'instance_handoff'
    file=live_test.HERE/'instance_handoff.py'
    assert hashlib.sha256(file.read_bytes()).hexdigest()=='d9cdbc1f39616d3d4d01acd7cd92eb0f0215a2802c24aa30b3c096d926a62d4e'
    previous,=(live_test.HERE/'trials/instance_view').glob('*/accepted.json')
    before=json.loads(previous.with_name('protocol.json').read_bytes())['sha256']
    for k in ('instance_agent.py','instance_regions.py','instance_view_worker.py','instance_view_channel.py','prediction.py','view_location.pt'):
        assert hashlib.sha256((live_test.HERE/k).read_bytes()).hexdigest()==before[k],('prior version changed',k)
    spec=importlib.util.spec_from_file_location('live_instance_handoff_policy',file)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    # The adapter's import of instance_agent must resolve to the same canonical base class.
    sys.modules['instance_agent']=live_test.agent_module
    spec.loader.exec_module(module)
    live_test.InstanceViewAgent=module.BoundInstanceViewAgent
    if arm=='instance_mask_handoff':
        mask_file=live_test.HERE/'instance_mask_handoff.py'
        frozen=live_test.HERE/'live_mask_freeze.json'
        assert hashlib.sha256(mask_file.read_bytes()).hexdigest()==json.loads(frozen.read_bytes())['sha256']
        sys.modules['instance_handoff']=module
        mask_spec=importlib.util.spec_from_file_location('live_explicit_mask_policy',mask_file)
        mask_module=importlib.util.module_from_spec(mask_spec)
        sys.modules[mask_spec.name]=mask_module
        mask_spec.loader.exec_module(mask_module)
        live_test.InstanceViewAgent=mask_module.MaskEvidenceAgent
    write=live_test.live_branch.b.put
    def record(path,payload):
        if path.name=='protocol.json':
            payload['sha256'][file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
            if arm=='instance_mask_handoff':
                payload['sha256'][mask_file.name]=hashlib.sha256(mask_file.read_bytes()).hexdigest()
        if path.name=='branch.json':payload['arm']=arm
        write(path,payload)
    live_test.live_branch.b.put=record
    live_test.run(out)
