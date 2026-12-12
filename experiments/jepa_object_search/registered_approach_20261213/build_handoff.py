"""Preserve the first controller as a control. Build in a sibling directory."""
import ast
import json
import os
from pathlib import Path
from build_guard import digest, once, HERE

DEST = HERE.parent / 'sol_registered_handoff_20261212'
def integrate(src):
    src=once(src,'from oblique_approach import advance_before_review',
             'from oblique_approach import advance_before_review\nfrom edge_handoff import LOCAL_RANGE_M, can_enter_local_range')
    src=once(src,'            if not ready and (slot[\'attempts\']>=2 or step-source>20 or view[2]>4.0):continue',
             """            if not ready and (slot['attempts']>=2 or step-source>20):continue
            cross_boundary=not ready and view[2]>LOCAL_RANGE_M
            if cross_boundary and not can_enter_local_range(self,obs,info):continue""")
    # Preserve native success order for every normal approach, before boundary cases.
    src=once(src,"            options.append((not ready,slot['at'],view[2],iid,info))",
             "            options.append((2 if cross_boundary else int(not ready),slot['at'],view[2],iid,info))")
    src=once(src,'        self._pause_review(obs)\n        self._pause_branch',
             """        if not info[0] and info[3][2]>LOCAL_RANGE_M:
            self._route_log(obs,'local_range_handoff',instance=iid,candidate=info[2],horizontal=info[3][2])
        self._pause_review(obs)
        self._pause_branch""")
    return src

def build():
    os.umask(0o077)
    DEST.mkdir(exist_ok=True)
    parent=json.loads((HERE/'approach_release.json').read_bytes())
    stamps={}
    for name,want in parent['sha256'].items():
        file=HERE/name
        assert file.resolve().is_relative_to(HERE) and digest(file)==want
        code=file.read_bytes()
        if name=='instance_priority.py':
            code=integrate(code.decode('utf8')).encode()
            ast.parse(code)
        path=DEST/name
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            with path.open('xb') as stream:stream.write(code)
        assert path.read_bytes()==code
        stamps[name]=digest(path)
    for name in ['edge_handoff.py','replay_physical.py','test_oblique.py','test_handoff.py','replay_entry.py']:
        code=(HERE/name).read_bytes()
        ast.parse(code)
        path=DEST/name
        if not path.exists():
            with path.open('xb') as stream:stream.write(code)
        assert path.read_bytes()==code
        if name=='edge_handoff.py':stamps[name]=digest(path)
    data=dict(parent,source=HERE.name,source_hash=digest(HERE/'approach_release.json'),
              sha256=stamps,policy_files=parent['policy_files']+['edge_handoff.py'])
    out=DEST/'approach_release.json'
    if not out.exists():
        with out.open('x') as f:json.dump(data,f,indent=2)
    assert json.loads(out.read_bytes())==data
    print('verified',len(stamps), 'policy files in',DEST.name)
if __name__=='__main__':
    build()
