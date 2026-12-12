"""Build a separate episode policy from the verified E motion-only release.

No weights, benchmark inputs or reference agent code are redistributed.
This command prepares a candidate directory. It does not start a run.
"""
import ast
from hashlib import sha256
import json
import os
from pathlib import Path

from build_guard import HERE, digest, once
import sight_guard

BASE_ID = 'bb1304d9f7bb63536736a1534410a3581857ee862914c8a0200c139ab3ed9922'


def prepare():
    src = HERE.parent / ('sol_registered_motion_e_' + BASE_ID[:10])
    ref = src / 'release_live.json'
    parent = json.loads(ref.read_bytes())
    assert parent['policy_bundle'] == BASE_ID
    assert digest(src / 'policy.sha256') == BASE_ID
    assert parent['approach_variant'] == 'e' and not parent['resume_enabled']
    assert parent['action_budget'] == 300 and parent['model'] == 'gpt-6.2-sol'
    data = {}
    for k, h in parent['sha256'].items():
        f = src / k
        if f.is_symlink() or not f.resolve().is_relative_to(src):
            raise ValueError(k)
        raw = f.read_bytes()
        if sha256(raw).hexdigest() != h:
            raise ValueError(k)
        data[k] = raw
    def lines(stamp):
        return ''.join(h+'  '+k+'\n' for k,h in sorted(stamp.items())).encode()
    assert lines(parent['sha256']) == (src/'policy.sha256').read_bytes()
    for name in ('floor_resume.py','cue_handoff.py','report_archive.py','sight_guard.py'):
        assert name not in data
        data[name] = (HERE / name).read_bytes()
    data['visual_approach.py'] = sight_guard.patch(data['visual_approach.py'].decode()).encode()
    call = '            action = int(type(agent).act(agent,obs))'
    data['run_case.py'] = once(data['run_case.py'].decode(), call, '''            import floor_resume, cue_handoff, report_archive
            report_archive.install(agent)
            floor_resume.install(agent)
            cue_handoff.install(agent)
            agent._guard_return_view = True
            floor_resume.before(agent, obs)
''' + call).encode()
    for name, raw in data.items():
        if name.endswith('.py'):
            ast.parse(raw,filename=name)
    hashes = {k:sha256(v).hexdigest() for k,v in data.items()}
    manifest = lines(hashes)
    ident = sha256(manifest).hexdigest()
    where = HERE.parent / ('sol_registered_evidence_e_' + ident[:10])
    where.mkdir(exist_ok=True,mode=0o700)
    assert where.resolve().parent == HERE.parent and not where.is_symlink()
    record = dict(parent,sha256=hashes,source=src.name,source_hash=digest(ref),
                  policy_bundle=ident,scheduler_sha256=hashes['run_case.py'],
                  resume_enabled=True,live_selection=True,claim_archive=True,
                  area_scoped_sight=True)
    data['policy.sha256'] = manifest
    data['release_live.json'] = json.dumps(record,indent=2).encode()
    for k, raw in data.items():
        f = where / k
        if f.is_symlink() or not f.resolve().is_relative_to(where):
            raise ValueError(k)
        f.parent.mkdir(parents=True,exist_ok=True)
        if not f.exists():
            with f.open('xb') as out:
                out.write(raw)
        if f.read_bytes() != raw:
            raise ValueError(k)
    print(where.name,ident,len(hashes))
    return where


if __name__=='__main__':
    os.umask(0o077)
    prepare()
