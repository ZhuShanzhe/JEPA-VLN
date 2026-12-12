"""Immutable child of the accepted approach controller."""
import json,os,ast
from build_dispatch import location
from build_guard import HERE,once,digest

def build(tag):
    os.umask(0o077)
    src=location('b')
    dst=location(tag)
    dst.mkdir(mode=0o700,exist_ok=True)
    info=json.loads((src/'approach_release.json').read_bytes())
    stamps={}
    def put(name,data):
        target=dst/name
        assert target.resolve().is_relative_to(dst)
        target.parent.mkdir(parents=True,exist_ok=True)
        if name.endswith('.py'):ast.parse(data)
        if not target.exists():
            with target.open('xb') as f:f.write(data)
        assert target.read_bytes()==data
        stamps[name]=digest(target)
    for name,sha in info['sha256'].items():
        file=src/name
        assert file.resolve().is_relative_to(src) and digest(file)==sha
        data=file.read_bytes()
        if name=='oblique_approach.py':
            text=once(data.decode(),'def advance_before_review(', 'def oblique_only(')
            text+="""

def advance_before_review(agent,obs,task,cid,view):
    from view_margin import choose
    if oblique_only(agent,obs,task,cid,view):
        return True
    return choose(agent,obs,task,cid,view)
"""
            data=text.encode()
        put(name,data)
    for name in ('view_margin.py','test_margin.py'):
        put(name,(HERE/name).read_bytes())
    updated=dict(info,source=src.name,source_hash=digest(src/'approach_release.json'),
                 sha256=stamps,policy_files=list(dict.fromkeys(info['policy_files']+['view_margin.py'])))
    out=dst/'approach_release.json'
    if not out.exists():
        with out.open('x') as f:json.dump(updated,f,indent=2)
    assert json.loads(out.read_bytes())==updated
    print('verified',len(stamps),dst.name)
if __name__=='__main__':
    import sys
    build(sys.argv[1])
