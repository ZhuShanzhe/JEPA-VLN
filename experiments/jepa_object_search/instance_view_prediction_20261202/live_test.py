"""Run one new agent against the previous registered white-door starting state."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PREVIOUS=ROOT/'door_cue_schedule_20261202'
sys.path.insert(0,str(PREVIOUS))
import live_branch
import cue_agent
sys.path.insert(0,str(HERE))
agent_spec=importlib.util.spec_from_file_location('live_instance_view_policy',HERE/'instance_agent.py')
agent_module=importlib.util.module_from_spec(agent_spec)
sys.modules[agent_spec.name]=agent_module
agent_spec.loader.exec_module(agent_module)
InstanceViewAgent=agent_module.InstanceViewAgent


def run(out):
    reference=json.loads((PREVIOUS/'live_new_result.json').read_bytes())
    assert hashlib.sha256((PREVIOUS/'live_branch.py').read_bytes()).hexdigest()=='22fcb2d6dcf50126f7393310015fb6c6b91dbcdc2f877bbb7720ab5c0c025254'
    assert hashlib.sha256((PREVIOUS/'cue_agent.py').read_bytes()).hexdigest()=='ed6d294945a15224721f945d229c7a57783ea6a3814fb67edbe3cf648517f22f'
    assert issubclass(InstanceViewAgent,cue_agent.CueScheduleAgent)
    files=('instance_agent.py','instance_regions.py','instance_view_channel.py','instance_view_worker.py',
           'prediction.py','view_location.pt','live_test.py')
    live_branch.b.put(out/'protocol.json',dict(cut=228,budget=28,
                  sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in files}))
    # Use the same reconstruction and semantic-free AgentObservation path. Override
    # its isolated process-local agent factory, never the prior run or its sources.
    cue_agent.CueScheduleAgent=InstanceViewAgent
    write=live_branch.b.put
    state_checked=False
    def verify_and_write(path,payload):
        nonlocal state_checked
        if path.name=='restored_private.json':
            assert payload==reference['state'],('different start',sorted(k for k,v in payload.items() if reference['state'].get(k)!=v))
            state_checked=True
        if path.name=='branch.json':
            assert state_checked and payload['cut']==228 and payload['budget']==28 and len(payload['events'])==28
            payload['arm']='instance_view'
        write(path,payload)
    live_branch.b.put=verify_and_write
    live_branch.run('new',out)


if __name__=='__main__':
    run(Path(sys.argv[1]))
