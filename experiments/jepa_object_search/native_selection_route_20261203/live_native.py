"""Restore the original native observations, reports and camera before the 28-action branch."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREVIOUS = ROOT/'door_cue_schedule_20261202'
sys.path.insert(0, str(PREVIOUS))
import live_branch as history
from agents.nav_agent import NavAgent
from agents.instance_store import InstanceNode, ObservationRecord, ReportClaim

sys.path.insert(0, str(HERE))
from native_route_agent import NativeRouteAgent

b = history.b


def native_restore(policy, snap, saved, captures):
    store = policy.instance_store
    assert not store.nodes and not store.report_claims
    observations = []
    for oid, row in saved.items():
        frame = captures[row['frame_id']][0]
        answer = policy.client.instantiate_pixels(frame, [row['pixel']], normalized=True)
        hit = next(v for v in answer['results'] if v.get('found') and v.get('point') is not None)
        record = ObservationRecord(oid, hit['point'], frame_id=frame, step=row['step'], text=row['text'],
            candidate_id=hit.get('candidate_id'), pixel=row['pixel'], bbox=row['bbox'])
        store.observations[oid] = record
        observations.append(record)
        if record.candidate_id is not None:
            store._candidate_to_observation[record.candidate_id] = oid
    claims = {c['instance_id']: c for c in snap['report_claims']}
    assert len(claims) == 2
    for previous in snap['instances']:
        iid = previous['instance_id']
        oids = previous['observation_ids']
        latest = max((store.observations[o] for o in oids), key=lambda r:r.step)
        node = InstanceNode(iid, latest.point, text=latest.text, frame_id=latest.frame_id,
            step=latest.step, candidate_id=latest.candidate_id, reported=True, observation_ids=oids)
        node.report_claim_id = claims[iid]['claim_id']
        store.nodes.append(node)
        for oid in oids:
            store._observation_to_instance[oid] = iid
    for claim in snap['report_claims']:
        store.report_claims.append(ReportClaim(claim['claim_id'], claim['instance_id'],
            claim['step'], list(claim['observation_ids'])))
    store._next_id = max(claims) + 1
    store._next_observation_id = max(saved) + 1
    store._next_claim_id = max(c['claim_id'] for c in claims.values()) + 1
    policy._reported_count = len(claims)
    return dict(history_claims=len(claims), saved=len(saved), rgb_aligned=len(captures),
        mapped_observations=len(observations), mapped_instances=len(store.nodes), instance_ids=sorted(claims))


def run(out):
    freeze = json.loads((HERE/'live_freeze.json').read_bytes())
    assert NativeRouteAgent.__bases__ == (NavAgent,)
    for file, expected in freeze['files'].items():
        digest=hashlib.sha256()
        with (ROOT/file).open('rb') as stream:
            for chunk in iter(lambda:stream.read(4<<20),b''):
                digest.update(chunk)
        assert digest.hexdigest() == expected, file
    b.put(out/'protocol.json', freeze)
    previous = history.read(ROOT/'instance_view_prediction_20261202/live_instance_mask_handoff_result.json')
    actions, agent, mapper = history.source()
    original = history.rows(agent/'action_trace.jsonl')
    data = history.read(PREVIOUS/'inputs_private.json')
    snap = data['snapshot']
    saved = {r['observation_id']:r for r in data['observations']}
    small = {r['frame_id']:b.camera(history.key_rgb(mapper,r['frame_id'])) for r in saved.values()}
    _, path, episode = b.evidence('fixed_jepa',b.case(32))
    assert original[0]['episode'] == episode['episode_id']
    env, ds, item = b.load_scene(path, episode)
    policy = NativeRouteAgent()
    policy.reset()
    try:
        current = b._reset_environment(env, item, ds)
        prompt = b._episode_prompt(item,300,instruction_policy='first',rng=np.random.default_rng(0))
        captures = {}
        prev = None
        for t in range(history.CUT):
            obs = b._build_agent_observation(current, env, item, prompt, t, 300, prev, goal_images=[])
            if t == 0:
                policy._capture_pool_world_anchor(obs)
            policy._feed_frame(obs)
            policy._last_observation = obs
            policy._target_mode = 'many'
            policy._target_count = obs.target_count
            info = policy._last_feed_info
            image = b.camera(obs.rgb)
            matching = [fid for fid,rgb in small.items() if fid not in captures and b.distance(rgb,image)<=2]
            if matching:
                fid = info.get('frame_id') if info.get('is_keyframe') else policy._tool_capture_frame().get('frame_id')
                if fid is not None:
                    for source in matching:
                        captures[source] = (fid, b.distance(small[source],image),t)
            prev = b.finish_action(policy,obs,actions[t])
            if prev in (1,2,3,4,5):
                current = env.step(b._env_action(prev))
            else:
                assert prev == 6
        assert set(captures) == set(small)
        obs = b._build_agent_observation(current,env,item,prompt,history.CUT,300,prev,goal_images=[])
        cut_rgb = b.camera(history.key_rgb(mapper,original[history.CUT]['mapping_frame_id']))
        policy.client.flush_map()
        if not policy.client.wait_idle(timeout=120):
            raise TimeoutError('mapper pre-cut restoration')
        policy._ensure_decision_map_snapshot(obs,force=True)
        state = native_restore(policy, snap, saved, captures)
        state.update(frontier_bucket_restored=bool(history.recover_geometry(policy,obs,snap,data['frontier_key'])),
            report_ledger_restored=len(policy.instance_store.report_claims),
            cut_rgb_mae=b.distance(cut_rgb,b.camera(obs.rgb)),
            cut_rgb_sha=hashlib.sha256(np.ascontiguousarray(obs.rgb).tobytes()).hexdigest(),
            prefix_sha=hashlib.sha256(bytes(actions[:history.CUT])).hexdigest(),
            source_max_rgb_mae=max(v[1] for v in captures.values()))
        b.put(out/'restored_private.json',state)
        assert state == previous['state'], ('start mismatch',[k for k,v in state.items() if previous['state'].get(k)!=v])
        if not state['frontier_bucket_restored']:
            policy.mode='explore'
        before=len(policy._paper_decisions)
        events=[]
        for step in range(history.CUT, history.CUT+history.BUDGET):
            obs=b._build_agent_observation(current,env,item,prompt,step,300,prev,goal_images=[])
            action=int(policy.act(obs))
            assert action in (0,1,2,3,4,5,6,9), action
            events.append(dict(step=step,action=action))
            if action in (0,9):
                break
            if action!=6:
                current=env.step(b._env_action(action))
            prev=action
        decision_rows = [dict(step=d['step'], output=d.get('output'), decision_origin=d['decision_origin'],
                              validation=d.get('validation'),
                              tools=d.get('tools',[])) for d in policy._paper_decisions[before:]]
        store = policy.instance_store
        b.put(out/'decision_evidence_private.json', dict(decisions=decision_rows, proposals=[
            dict((k,node.get(k)) for k in ('candidate_id','step','frame_id','pixel_norm','bbox','status'))
            for node in policy._proposal_queue.values()],
            observations=[dict(oid=r.oid,step=r.step,frame_id=r.frame_id,pixel=r.pixel,bbox=r.bbox,
                candidate_id=r.candidate_id) for r in store.observations.values()],
            nodes=[dict(iid=n.iid,reported=n.reported,observation_ids=n.observation_ids) for n in store.nodes],
            claims=[dict(claim_id=c.claim_id,instance_id=c.instance_id,step=c.step)
                    for c in store.report_claims]))
        b.put(out/'executed_actions_private.json',actions[:history.CUT]+[v['action'] for v in events])
        b.put(out/'branch.json',dict(accepted=True,arm='native_route',cut=history.CUT,budget=history.BUDGET,
            state=state,events=events,gpt_decisions=sum(v['decision_origin']=='vlm' for v in policy._paper_decisions[before:])))
    finally:
        b.run_eval._close_policy(policy)
        env.close()


if __name__ == '__main__':
    run(Path(sys.argv[1]))
