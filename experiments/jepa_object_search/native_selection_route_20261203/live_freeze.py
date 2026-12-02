from pathlib import Path
import hashlib
import json
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def digest(file):
    result=hashlib.sha256()
    with file.open('rb') as stream:
        for chunk in iter(lambda:stream.read(4<<20),b''):
            result.update(chunk)
    return result.hexdigest()


def freeze(agent_hash,worker_hash):
    control=json.loads((HERE/'official_archived_control.json').read_bytes())
    official=control['official_checkout']['source_sha256']
    files={f'private_sources/MOST-Nav/{k}':v for k,v in official.items()}
    files.update({f'{HERE.name}/native_route_agent.py':agent_hash,
                  f'{HERE.name}/route_worker.py':worker_hash,
                  '../jepa_instance_bench_20261016/weights/clip_RN50_openai.safetensors':
                      'da0baa37fb2211eee5729ab69ed587eb10d48f5b7076ceeed01552fc3d4cb4ee'})
    for key in ['live_launch.py','live_native.py','run.sh']:
        files[f'{HERE.name}/{key}']=digest(HERE/key)
    for key in ['verification_view_20261130c/private_verification.pt','mapping_runtime/weights/sam_vit_h_4b8939.pth',
                'door_cue_schedule_20261202/live_branch.py','door_cue_schedule_20261202/live_source.py',
                'revisit_breakpoints_20261201/campaign.py']:
        files[key]=digest(ROOT/key)
    for key,expected in files.items():
        assert digest(ROOT/key)==expected,key
    manifest=dict(cut=228,budget=28,model='gpt-4o-2024-11-20',provider='apiyi',future_box_policy=False,
                  reference_arm='instance_mask_handoff',files=files)
    p=HERE/'live_freeze.json'
    if p.exists():
        assert manifest==json.loads(p.read_bytes())
    else:
        with p.open('x') as stream: json.dump(manifest,stream,indent=2)


if __name__=='__main__':freeze(*sys.argv[1:])
