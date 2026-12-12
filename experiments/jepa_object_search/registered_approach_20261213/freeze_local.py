"""Create a separate run directory. Never modify the official environment."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
from build_guard import HERE,BASE,digest,once
from build_dispatch import location

def assemble(tag,mode):
    assert tag.isalnum() and mode in ('motion','resume')
    src=location(tag)
    release=src/'approach_release.json'
    manifest=json.loads(release.read_bytes())
    assert int(manifest['action_budget'])==300
    base=json.loads((BASE/'release_live.json').read_bytes())
    assert base['model']==manifest['model']
    files={};stamp={}
    for name,want in manifest['sha256'].items():
        p=src/name
        assert p.resolve().is_relative_to(src) and digest(p)==want
        files[name]=p.read_bytes()
    if mode=='resume':
        for name in ('floor_resume.py','test_floor_resume.py'):
            files[name]=(HERE/name).read_bytes()
        files['run_case.py']=once(files['run_case.py'].decode(),'            action = int(type(agent).act(agent,obs))',
            '''            import floor_resume
            floor_resume.install(agent)
            floor_resume.before(agent,obs)
            action = int(type(agent).act(agent,obs))''').encode()
    # Bind the runtime to the verified module snapshot before it loads anything.
    files['start.sh']=once(files['start.sh'].decode(),'mkdir "$out"','''(cd "$stage" && sha256sum --status -c policy.sha256)
mkdir "$out"''').encode()
    for name,raw in files.items():
        if name.endswith('.py'):ast.parse(raw)
        stamp[name]=hashlib.sha256(raw).hexdigest()
    sha=''.join(h+'  '+k+'\n' for k,h in sorted(stamp.items())).encode()
    ident=hashlib.sha256(sha).hexdigest()
    dest=HERE.parent/f'sol_registered_{mode}_{tag}_{ident[:10]}'
    dest.mkdir(mode=0o700,exist_ok=True)
    info=dict(base,sha256=stamp,source=src.name,source_hash=digest(release),policy_bundle=ident,
              approach_variant=tag,resume_enabled=(mode=='resume'),scheduler_sha256=stamp['run_case.py'],
              launcher_sha256=stamp['start.sh'])
    files.update({'policy.sha256':sha,'release_live.json':json.dumps(info,indent=2).encode()})
    for name,raw in files.items():
        p=dest/name
        assert p.resolve().is_relative_to(dest)
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            with p.open('xb')as f:f.write(raw)
        assert p.read_bytes()==raw,name
    print(dest.name,ident,len(stamp))

if __name__=='__main__':
    os.umask(0o077)
    cli=argparse.ArgumentParser()
    cli.add_argument('tag')
    cli.add_argument('mode',choices=('motion','resume'))
    args=cli.parse_args()
    assemble(args.tag,args.mode)
