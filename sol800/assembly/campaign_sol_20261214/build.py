import os,sys,subprocess,time,json,shutil,fcntl,socket
from pathlib import Path
C=Path(__file__).resolve().parent
R=C.parent
sys.path.insert(0,str(R/'paper_20261213/evaluation'))
import inventory as iv,prepare as prep,protocol800 as pp
from inventory import encoded,read,sha,digest,publish
os.umask(0o077)
def folder(n):return R/f'manyon800_{n:03d}_{iv.BUNDLE[:12]}'
def trial(n):return folder(n)/f'trial{n}'
def atomic(p,value):
    t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_bytes(encoded(value));t.replace(p)
def rows():return read(C/'panel.json')['rows']
def initialize():
    report,items,_,_=iv.plan(R)
    assert {r['ordinal'] for r in items if r['system']['status']=='skip_development'}==set(iv.DEVELOPMENT)
    assert all(r['system']['status'] in ('ready','skip_development','await_native') or
        (r['ordinal'] in (2,3) and (iv.directory(R,r['ordinal'])/'retired_300.json').exists()
        and not (iv.directory(R,r['ordinal'])/('trial%d'%r['ordinal'])/'official_episode_private.json').exists()) for r in items)
    assert len(items)==300
    args=prep.config(R,items[31])
    cfg={k:args[k] for k in prep.COMMON}
    assert cfg['threshold']==.25 and cfg['seed']==0 and cfg['instruction_policy']=='first' and cfg['action_protocol']=='goat'
    # Only common environment settings are used. No other episode's ID or result enters the process.
    publish(C/'protocol.json',encoded({'manifest':{'arguments':dict(cfg,max_steps=800)}}))
    publish(C/'panel.json',encoded(dict(rows=items,source=report)))
    print('verified panel, historical',len(iv.DEVELOPMENT),'new',300-len(iv.DEVELOPMENT))


def detour_manifest():
    p=C/'detour_v2.json'
    assert digest(p)=='3306401ff5af775239b48bff93ef86220072bdcf7351a7ec1d421a5de9ed6b21'
    doc=read(p)
    assert digest(C/'obstacle_detour_v2.py')==doc['patch']
    return doc

def detour_code():
    return (C/'obstacle_detour_v2.py').read_bytes()

def link_manifest():
    p=C/'links_v1.json'
    assert digest(p)=='d828bbcbb118c7c324c4aa8d869b97c873d6e3c64dc44a88335d7312066f60dc'
    doc=read(p)
    assert digest(C/'prepared_hashes.json')==doc['original']
    assert digest(C/'patch_links.py')==doc['patch']
    v2=detour_manifest()
    doc['queue_repair']=doc['queue_repair']+v2['recovery']
    doc['cases']=doc['cases']+v2['extra']
    return doc
def approved_bundles():
    t=read(C/'prepared_hashes.json')
    t.update(link_manifest()['table'])
    t.update(detour_manifest()['table'])
    return t

def make(n,base=None):
    cp,lock,release,meta=base or iv.frozen(R)
    assert n not in iv.DEVELOPMENT and 1<=n<=300
    row=lock['episodes'][n-1]
    assert row['episode_id']==rows()[n-1]['episode_id']
    files=prep.render({k:(release/k).read_bytes() for k in meta['sha256']},n)
    ref=read(C/'protocol.json')['manifest']['arguments']
    path=Path(ref['dataset_dir'])/row['episode_id'].split('_ep')[0]
    data={k:digest(path/(k+'.json')) for k in ('episodes','queries','goals')}
    change=pp.change
    s=files['frozen_source.py'].decode()
    files['frozen_source.py']=(s[:s.index("    ref = CP/")]+"    return dict(item, ordinal=ordinal)\n").encode()
    s=files['run_case.py'].decode()
    a=s.index('    _, archive, baseline =');b=s.index('    source = Path(cfg',a)
    s=s[:a]+'''    cfg = read(STAGE/"protocol800.json")["manifest"]["arguments"]
    assert cfg["max_steps"]==800 and cfg["threshold"]==.25
'''+s[b:]
    a=s.index('    assert item.target_mode');b=s.index('    assert episode_step_budget',a)
    s=s[:a]+'''    from evaluation.main.evaluator import required_target_count
    assert item.target_mode=="many" and required_target_count("many",item.target_object_ids,target_count=item.target_count)==row["quota"]
    assert all(len(item.view_points[int(i)]) for i in item.target_object_ids)
'''+s[b:]
    s=change(s,'native_baseline_completed=baseline["steps_taken"]','protocol_version="paper_B2_B3_800"')
    s=change(s,'native_baseline_found=baseline["found_count"], ','')
    assert s.count("== 300")==2 and s.count("budget=300")==2
    s=s.replace('== 300','== 800').replace('budget=300','budget=800')
    s=change(s,'    from evaluation.main.evaluator import episode_step_budget, evaluate','    import protocol800\n    protocol800.install()\n    from evaluation.main.evaluator import episode_step_budget, evaluate')
    s=change(s,'    receipts69.install(transport.original)','    receipts69.install(transport.original)\n    import protocol800\n    protocol800.guard(transport,OUT)')
    s=change(s,'            action = int(type(agent).act(agent,obs))','''            protocol800.replay_check(OUT,actions,notes,obs,rgb_sha)
            action = int(type(agent).act(agent,obs))
            protocol800.replay_check(OUT,actions,notes,obs,rgb_sha,action)''')
    files['run_case.py']=s.encode()
    files['protocol800.py']=(C/'protocol800.py').read_bytes()
    files['protocol800.json']=(C/'protocol.json').read_bytes()
    for k in ['run_case.py','protocol800.py','frozen_source.py']:compile(files[k],k,'exec')
    links=link_manifest()
    if n in links['cases'] or n in links['queue_repair']:
        import patch_links
        assert Path(patch_links.__file__).resolve()==C/'patch_links.py'
        old=files.copy()
        patch_links.patch(files)
        if n in links['queue_repair']:
            old['exit_memory.py']=files['exit_memory.py']
            files=old
    v2=detour_manifest()
    if n in v2['cases']:
        assert sha(files['obstacle_detour.py'])==v2['parent']
        files['obstacle_detour.py']=detour_code()
        assert sha(files['obstacle_detour.py'])==v2['patch']
    hashes={k:sha(v) for k,v in files.items()}
    manifest=iv.sha_list(hashes)
    info=dict(meta,case=n,order=n,action_budget=800,scheduler_sha256=hashes['run_case.py'],launcher_sha256=hashes['start.sh'],source=release.name,source_hash=iv.METADATA,preparation='fresh paper 800',independent_development_check=False,ordinal=n,episode=row['episode_id'],quota=row['quota'],mapper_port=22100+n,model=iv.MODEL,
        provider='apiyi',policy_start=0,source_bundle=iv.BUNDLE,panel=iv.PANEL,sha256=hashes,policy_bundle=sha(manifest),
        dataset_sha256=data,evaluator=pp.EVAL,protocol='MostBench-paper-800-v1')
    return files,manifest,info
def verify(n):
    d=folder(n);files,m,i=make(n)
    assert d.resolve()==d and (d/'policy.sha256').read_bytes()==m and read(d/'release_live.json')==i
    iv.verify_files(d,i['sha256'])
    return i
def stage(n):
    d=folder(n)
    if d.exists():return verify(n)
    files,m,i=make(n)
    assert d.resolve()==d and d.parent==R
    d.mkdir(mode=0o700)
    for k,v in files.items():
        path=d/k
        assert path.resolve().is_relative_to(d)
        path.parent.mkdir(exist_ok=True,parents=True);publish(path,v)
    publish(d/'policy.sha256',m);publish(d/'release_live.json',encoded(i))
    return verify(n)
if __name__=='__main__':
    prep.check_dependencies(R)
    initialize()
    print('evaluator',len(pp.install()))
    for n in [2,3,62,300]:
        print(n,stage(n)['policy_bundle'][:12])

