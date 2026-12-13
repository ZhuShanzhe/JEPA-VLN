"""Build a separate local policy from the frozen evidence release.

Run beside trail_guard.py in a child of the authorized project data directory.
Does not start evaluation, edit the parent release, or access any model service.
"""
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
PARENT = '9ed5b00bd79a708cdad79bbe8b7db0aa1adbc9cab58d10e9086859bb169ad795'


def stamp(data):
    return sha256(data).hexdigest()


def manifest(hashes):
    return ''.join(h + '  ' + k + '\n' for k, h in sorted(hashes.items())).encode()


def require(value, label):
    if not value:
        raise ValueError(label)


def prepare():
    src = HERE.parent / ('sol_registered_evidence_e_' + PARENT[:10])
    require(src.resolve() == src, 'unexpected parent directory')
    ref = (src/'release_live.json').read_bytes()
    parent = json.loads(ref)
    names = parent['sha256']
    index = manifest(names)
    require(parent['policy_bundle'] == PARENT == stamp(index), 'unexpected release')
    require((src/'policy.sha256').read_bytes() == index, 'modified manifest')
    require(parent['approach_variant'] == 'e' and parent['resume_enabled']
            and parent['area_scoped_sight'] and parent['claim_archive']
            and parent['action_budget'] == 300 and parent['model'] == 'gpt-6.2-sol',
            'unexpected scheduler or model')
    data = {}
    for name, expected in names.items():
        f = src/name
        require(f.resolve() == f and f.is_relative_to(src) and '..' not in f.parts, name)
        raw = f.read_bytes()
        require(stamp(raw) == expected, name)
        data[name] = raw
    require('trail_guard.py' not in data, 'already patched')
    require(data['run_case.py'].count(b'agent._guard_return_view = True') == 1,
            'missing route check')
    key = 'visual_approach.py'
    before = b'from sight_guard import preserve'
    require(data[key].count(before) == 1, 'unexpected handoff')
    data[key] = data[key].replace(before, b'from trail_guard import preserve')
    del data['sight_guard.py']
    data['trail_guard.py'] = (HERE/'trail_guard.py').read_bytes()
    for name, body in data.items():
        if name.endswith('.py'):
            for node in ast.walk(ast.parse(body, filename=name)):
                if isinstance(node, ast.ImportFrom):
                    require(node.module != 'sight_guard', 'stale import in ' + name)
                elif isinstance(node, ast.Import):
                    require(all(a.name != 'sight_guard' for a in node.names),
                            'stale import in ' + name)
    hashes = {k: stamp(v) for k, v in data.items()}
    index = manifest(hashes)
    ident = stamp(index)
    dest = HERE.parent / ('sol_registered_trail_e_' + ident[:10])
    record = dict(parent, sha256=hashes, source=src.name, source_hash=stamp(ref),
                  policy_bundle=ident, scheduler_sha256=hashes['run_case.py'],
                  area_scoped_sight=False, direct_trail=True)
    data['policy.sha256'] = index
    data['release_live.json'] = json.dumps(record, indent=2).encode()
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=HERE.parent) as scratch:
            stage = Path(scratch) / dest.name
            stage.mkdir(mode=0o700)
            for name, raw in data.items():
                f = stage/name
                f.parent.mkdir(parents=True, exist_ok=True)
                with f.open('xb') as stream:
                    stream.write(raw)
            stage.rename(dest)
    require(dest.resolve() == dest, 'unexpected release directory')
    for name, raw in data.items():
        f = dest/name
        require(f.resolve() == f and f.read_bytes() == raw, name)
    print(dest.name)
    return dest


if __name__ == '__main__':
    os.umask(0o077)
    prepare()
