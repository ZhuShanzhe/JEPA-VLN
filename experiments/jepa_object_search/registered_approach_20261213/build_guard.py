"""Versioned, standalone overlay for the registered-target movement controller."""
import ast
import json
import os
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'sol_dev05_painting_20261212'
STAMPS = {
    'observed_report.py': '015d8af5b7c9784ed4e31a1839f88e8594bb738cc138a7d351c2eb468b85fcf0',
    'instance_priority.py': '0baa7d4eb280445f96daceb7135e9719a595afd8684324416c8fc6f097504eef'
}

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def once(src, a, b):
    if src.count(a) != 1:
        raise ValueError(a)
    return src.replace(a,b)

def patch(name, src):
    if name == 'observed_report.py':
        src = once(src, 'FORWARD_M = .25\n', 'FORWARD_M = .25\nREVIEW_DEPTH_M = 2.15\n')
        return once(src,'ray[2] <= 2.15','ray[2] <= REVIEW_DEPTH_M')
    if name != 'instance_priority.py':
        raise ValueError(name)
    src = once(src,'from observed_report import current_evidence\n',
               'from observed_report import current_evidence\nfrom oblique_approach import advance_before_review\n')
    marker = '            action=self._review_observed_instance(obs,dict(iid=iid,cid=cid))'
    return once(src,marker,'            if advance_before_review(self, obs, task, cid, view):\n'
                '                return 1\n'+marker)

def install():
    os.umask(0o077)
    parent=json.loads((BASE/'release_live.json').read_bytes())
    out={}
    for name,want in parent['sha256'].items():
        source = BASE/name
        assert source.resolve().is_relative_to(BASE) and digest(source)==want, name
        dest = HERE/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        body = source.read_bytes()
        if name in STAMPS:
            assert STAMPS[name]==want
            body = patch(name,body.decode('utf8')).encode('utf8')
            ast.parse(body)
        if not dest.exists():
            with dest.open('xb') as stream:
                stream.write(body)
        assert dest.read_bytes() == body
        out[name]=digest(dest)
    out['oblique_approach.py']=digest(HERE/'oblique_approach.py')
    changed = sorted(k for k in parent['sha256'] if out[k]!=parent['sha256'][k])
    assert changed==sorted(STAMPS)
    info=dict(source=BASE.name,source_hash=digest(BASE/'release_live.json'),
              policy_files=changed+['oblique_approach.py'],sha256=out,
              policy_only=True, launched=False, model=parent['model'], action_budget=parent['action_budget'])
    manifest=HERE/'approach_release.json'
    if manifest.exists():
        assert json.loads(manifest.read_bytes())==info
    else:
        with manifest.open('x') as f:
            json.dump(info,f,indent=2)
    print(len(out),'verified, modified controllers:',changed)

if __name__ == '__main__':
    install()
