"""Read-only shadow evaluation of the live episode. No simulator feedback to the policy."""
import os,sys,json,time,signal
from pathlib import Path
from collections import Counter
import numpy as np
from test_metric_camera_map import _env_action,_reset_environment,case,environment,evidence,render
from evaluation.main.evaluator import _near_target_ids,_target_approach_distance,_update_claim_quotas,_classify_target_claims
from audit_paid_lamp import digest
from watch_same_snapshot import child_policy,active_failover
from compare_queue_run import doorways,possible_crossings
root=Path(os.environ['NAV_ROOT'])
stage=Path(__file__).resolve().parent
trial=stage/'trial19'
adir=trial/'output/case19_policy/agent'
folder=stage/'supervision'
folder.mkdir(exist_ok=True,mode=0o700)
def read(path,default=None):
    try:return json.loads(path.read_bytes())
    except (OSError,ValueError):return default
def save(file,body):
    q=folder/file
    tmp=q.with_suffix('.tmp')
    tmp.write_text(json.dumps(body,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
    tmp.replace(q)
def events():
    path=adir/'native_route_private.jsonl'
    if not path.exists():return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.endswith('}')]
driver=int((stage/'full_sweep.pid').read_text())
while not (trial/'start_live.json').exists():
    if (trial/'finished.json').exists() or not Path(f"/proc/{driver}").exists():sys.exit(2)
    time.sleep(2)
_,manifest,base=evidence('native',case(14))
cfg=read(Path(manifest))['manifest']['arguments']
assert read(trial/'protocol_private.json')['action_budget']==300 and not read(trial/'start_live.json')['archived_actions']
env,ds,ep=environment(manifest,base)
observed=[];poses=[];matched=[];marks={};claims={};quota={};reports=[];retired=[]
def stop(reason):
    pid=child_policy(driver)
    if not pid or (trial/'finished.json').exists() or os.getpgid(pid)!=driver:return False
    args=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\x00')
    assert os.fsencode(stage/'run_case.py') in args and b'policy' in args
    save('halt.json',dict(reason=reason,verified=len(observed),issued=len(read(trial/'executed_actions_private.json',[])),pid=pid))
    os.kill(pid,signal.SIGTERM)
    print('INTERRUPTED',reason,flush=True)
    return True
def evaluate_step(n,act,feedback):
    raw=env.sim.get_sensor_observations()
    sem=raw['semantic'].squeeze()
    targets={int(o):int((sem==int(o)).sum()) for o in ep.target_object_ids}
    pos=env.sim.get_agent_state().position.copy()
    if not poses:poses.append(pos)
    near=list(map(int,_near_target_ids(pos,ep.target_object_ids,ep.target_positions,threshold=cfg['threshold'],
                      pathfinder=env.sim.pathfinder,target_view_points=ep.view_points)))
    entry=dict(step=n,action=int(act),near=near,px=targets,rgb=digest(raw['rgb']))
    if act==6:
        _update_claim_quotas(quota,near)
        new,within,over=_classify_target_claims(near,claims,quota)
        reports.append(dict(step=n,action_number=n+1,near=near,new=new,within=within,over=over,
                            false_positive=len(over) if near else 1))
    elif act in (1,2,3,4,5):env.step(_env_action(act))
    newpose=env.sim.get_agent_state().position.copy()
    assert digest(env.sim.get_sensor_observations()['rgb'])==feedback['post_rgb'],('replay mismatch',n)
    assert np.allclose(newpose,feedback['post_pose'][0],atol=1.e-4),('pose mismatch',n)
    entry['moved']=round(float(np.linalg.norm(newpose-pos)),3)
    observed.append(entry);poses.append(newpose)
def summary(route):
    n=len(observed)
    valid=[j for j in route if j['step']<n]
    review={e['step'] for e in valid if e['event']=='relook_budget_action'}
    recent=observed[-20:];m=Counter(a['action'] for a in observed)
    crossing=possible_crossings(np.asarray(poses),doors) if len(poses)>1 else []
    ids=sorted({int(t) for e in reports for t in e['new']})
    total=Counter(e['event'] for e in valid)
    swept=[dict(step=e['step'],frame=e['frame'],basis=e['basis'],claim=e['claim'],mask_id=e.get('mask_id')) for e in valid if e['event']=='relook_retired']
    return dict(verified=n,forward=m[1],turn=m[2]+m[3],tilt=m[4]+m[5],reports=reports,correct_distinct=ids,
        review_actions=len(review),review_starts=total['queued_relook_started'],retired=swept,
        distance_m=round(sum(e['moved'] for e in observed),3),recent20_m=round(sum(e['moved'] for e in recent),3),
        max_radius_m=round(max((float(np.linalg.norm(x-poses[0])) for x in poses),default=0),3),
        repeated_rgb20=len(recent)-len({e['rgb'] for e in recent}),
        exits_selected=total['room_exit_selected'],resumed=total['exploration_branch_resumed'],
        doors_crossed=[e['action'] for e in crossing],useful_events={k:total[k] for k in ('intent_queued','intent_active','observed_report_review','queued_relook_yield_to_exploration','room_exit_approach_selected','room_exit_approach_reached')})
try:
    _reset_environment(env,ep,ds)
    doors=list(doorways(env.sim.semantic_annotations()))
    last=-1
    pulse=time.monotonic()
    last_ok=0
    while True:
        feedback=read(trial/'actual_feedback_private.json',[])
        tape=read(trial/'executed_actions_private.json',[])
        ended=read(trial/'finished.json')
        now=time.monotonic()
        if len(feedback)>last:
            pulse=now
            for i in range(len(observed),len(feedback)):
                assert feedback[i]['action_number']==i+1
                evaluate_step(i,tape[i],feedback[i])
            route=events()
            v=summary(route)
            save('matched_steps_private.json',observed)
            save('status.json',v)
            last=len(observed)
            print(last,'distance',v['distance_m'],'review',v['review_actions'],'retired',len(v['retired']),'reported',v['correct_distinct'],'door',v['doors_crossed'],flush=True)
            if not ended:
                reason=None
                if len(observed)>=20 and v['recent20_m']<.15 and v['repeated_rgb20']>=10 and not any(
                    e['event'] in ('intent_queued','observed_report_review','intent_active') and last-20<=e['step']<last for e in route):
                    reason='20_actions_without_translation_or_instance_progress_and_repeated_views'
                # Detect repeated local loops even if there is some translation.
                recent=observed[-36:]
                if len(recent)==36 and len({row['rgb'] for row in recent})<=17 and not any(
                    e['event'] in ('intent_active','observed_report_review','room_exit_approach_reached','intent_queued')
                    and last-36<=e['step']<last for e in route) and not any(last-36<=k for k in v['doors_crossed']):
                    q=np.asarray(poses[-37:])
                    if np.linalg.norm(np.ptp(q,axis=0))<1.0:reason='repetitive_local_loop_36_actions'
                if last>=48:
                    # Ignore redundant camera turns and repeated decisions about an unchanged instance.
                    window=last-48
                    cells={tuple(np.rint(pos[[0,2]]/.32).astype(int)) for pos in poses[:window+1]}
                    extra={tuple(np.rint(pos[[0,2]]/.32).astype(int)) for pos in poses[window+1:]}-cells
                    fresh=any(z['event'] in ('intent_queued','room_exit_approach_reached','area_transition',
                              'sol_identity_resolved') and window<=z['step']<last for z in route)
                    movement=np.linalg.norm(poses[last]-poses[window])
                    if not fresh and not extra and movement<.65 and not any(z['step']>=window for z in reports):
                        reason='48_actions_no_new_position_or_evidence_and_no_net_route_progress'
                if len(tape)>=300 or tape[-1:]==[0]:reason=None
                if reason and stop(reason):break
        if (trial/'breakpoint_end.json').exists() and not (trial/'accepted_live_continuation.json').exists():
            pulse=now
        if now-pulse>90 and len(tape)<300 and tape[-1:]!=[0]:
            ok=max((p.stat().st_mtime for kind in ('astra_upper_private','astra_caption_private')
                    for p in (trial/kind).glob('*/accepted.json')),default=0.)
            if ok>last_ok:last_ok=ok
            if now-pulse>480 and time.time()-last_ok>480 and not active_failover():
                if stop('eight_minutes_without_action_or_accepted_response'):break
        if ended and len(observed) >= ended.get('actions', 0):break
        if child_policy(driver) is None:
            actual = read(trial/'actual_feedback_private.json', [])
            if len(actual) <= len(observed):break
        time.sleep(2)
finally:env.close()
