"""A controller-level Habitat replay. No model requests. Stop at fresh review."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
from collections import Counter

import cv2
import numpy as np

from capture_geometry import capture_bundle
from metric_instance_geometry import MetricCameraMap
from test_metric_camera_map import _env_action, _reset_environment, case, environment, evidence, vggt_rgb
from audit_paid_lamp import digest
from local_parallax import LocalParallax
from obstacle_detour import ObstacleDetour
from observed_report import current_evidence
from instance_priority import InstancePriority
from native_metric_anchor import make_instance_visual_reference
from evaluation.main.evaluator import (_target_approach_distance, _near_target_ids,
                                       _update_claim_quotas, _classify_target_claims)

STAGE = Path(__file__).resolve().parent
REF = STAGE.parent / "sol_dev05_painting_20261212"
TRIAL = REF / "trial14"
LOG = TRIAL / "output/case14_policy/agent/native_route_private.jsonl"

class ReachedReview(Exception):
    pass

class Controller(InstancePriority, LocalParallax, ObstacleDetour):
    """Restore a registered local intent, using active RGB-D, never a label."""
    def __init__(self, mapper, rows, task, spent, obs, heading):
        self.observations = []
        self._metric_instance_camera = mapper
        self._metric_instance_anchors = {}
        self._metric_instance_visual_refs = {}
        for cid, r in rows.items():
            t = r["source_step"]
            anchor = mapper.anchor(t, r["pixel"], r["observed_bbox"])
            assert anchor is not None
            self._metric_instance_anchors[cid] = anchor
            self._metric_instance_visual_refs[cid] = make_instance_visual_reference(mapper.frames[t], r["observed_bbox"])
            self.observations.append(SimpleNamespace(candidate_id=cid))
        self.target_instance_id = task
        self._approach=dict(iid=task,owned=True,used=spent,stale=0,best=None)
        self.instance_store = {task:SimpleNamespace(iid=task, reported=False)}
        self._last_motion_failed = self._adjusting = False
        self._leg_ready = self._probe_ready = lambda:False
        self._obstacle_heading = heading
        self._obstacle_camera_height = self._obstacle_body_height = 1.5
        self._room_camera_hfov = 120.
        self._obstacle_body_radius = .1
        self._obstacle_previous = self._low_pose = None
        self._blocked_headings = {}
        self._done_tick = -1
        self.logs = []

    def _route_log(self, obs, event, **kw):
        self.logs.append(dict(step=obs.step_count, event=event, **kw))

    def _metric_node_observations(self,node):
        return self.observations

    def _bind_instance_anchor(self,cid):
        return self._metric_instance_anchors[cid]

    def _review_observed_instance(self,obs,plan):
        evidence,reason=current_evidence(self,obs,plan["cid"],self.instance_store[plan["iid"]])
        assert reason=="evidence_ready"
        self._route_log(obs,"fresh_review_requested",support=evidence["support"],
                        range_m=evidence["range_m"],candidate=plan["cid"])
        raise ReachedReview

    def drive(self,obs,pitch):
        self._obstacle_depth = obs.depth*10.
        self._obstacle_down = -pitch
        try:
            return self._priority_action(obs)
        except ReachedReview:
            return 'review'

def load(name):
    return json.loads(name.read_bytes())

def audit(sim,ep,cfg):
    # Independent post-decision check. No result returned to the controller.
    here=sim.get_agent(0).get_state().position
    p=sim.pathfinder
    ids=ep.target_object_ids
    elig=_near_target_ids(here,ids,ep.target_positions,threshold=cfg["threshold"],
                          pathfinder=p,target_view_points=ep.view_points)
    quota={}
    _update_claim_quotas(quota,elig)
    new,within,over=_classify_target_claims(elig,{},quota)
    sem=sim.get_sensor_observations()['semantic'].squeeze()
    return dict(new_if_reported=new,within=within,over=over,threshold=cfg['threshold'],
                measures={int(k):dict(visible_px=int((sem==int(k)).sum()),
                    distance=float(_target_approach_distance(p,here,int(k),ep.target_positions,ep.view_points)))
                    for k in ids})

def run():
    actions=load(TRIAL/"executed_actions_private.json")
    truth=load(REF/"supervision/matched_steps_private.json")
    routes=[json.loads(x) for x in LOG.read_text().splitlines() if x.endswith('}')]
    cut=actions.index(6)
    assert not any(x==6 for x in actions[:cut])
    original=next(r for r in routes if r['step']==cut and r['event']=='intent_check')
    task=original['instance']
    started=next(r for r in routes if r['event']=='intent_active' and r['instance']==task)
    cids={r['candidate']for r in routes if r['event']=='intent_check' and
          r.get('instance')==task and r['step']<cut}
    rows={r['cid']:r for r in routes if r['event']=='native_proposal' and r['step']<cut
          and r['cid'] in cids and r.get('observed_bbox')}
    assert len(rows)==len(cids)
    _,man,b=evidence('native',case(14))
    cfg=load(Path(man))['manifest']['arguments']
    env,ds,ep=environment(man,b)
    camera=MetricCameraMap()
    pitch=-15.
    heading=0
    last=None
    steps=[]
    try:
        _reset_environment(env,ep,ds)
        for step in range(cut+2):
            obs_images=env.sim.get_sensor_observations()
            if step<=cut:
                assert truth[step]['rgb']==digest(obs_images['rgb'])
            pitch+=30*((last==4)-(last==5))
            heading=(heading+(last==2)-(last==3))%12
            obs=SimpleNamespace(episode_id="replay",max_steps=300,step_count=step,previous_action=last,
               rgb=np.ascontiguousarray(obs_images['rgb'][...,:3]),depth=obs_images['depth'].squeeze()/10.)
            bundle=capture_bundle(obs,120.,10.,0.,1.5,vggt_rgb)
            if bundle:
                assert bundle.measured_pose is None
                camera.add(bundle,last,pitch)
            if step<cut:
                act=actions[step]
            else:
                if step==cut:
                    control=Controller(camera,rows,task,cut-started['step'],obs,heading)
                act=control.drive(obs,pitch)
                steps.append(dict(step=step,action=act,score=audit(env.sim,ep,cfg)))
                if step==cut:
                    check=control.logs[0]
                    assert check["candidate"]==original["candidate"] and check['gate']==original['gate']
                    assert abs(check["horizontal"]-original["horizontal"])<.03
                    assert abs(check["yaw"]-original["yaw"])<1.0
                    assert act==1,control.logs
                else:
                    assert act=='review',control.logs
                    break
            if act in (1,2,3,4,5):
                env.step(_env_action(act))
            last=act
        result=dict(matched_frames_including_decision=cut+1,logs=control.logs,steps=steps,
            archived_intent_start=started['step'],live_requests=0,emitted_reports=0)
        print(json.dumps(result))
        assert not steps[0]['score']['new_if_reported']
        assert len(steps[1]['score']['new_if_reported'])==1
        (STAGE/"physical_result.json").write_text(json.dumps(result,indent=2))
    finally:
        env.close()

if __name__=='__main__':
    run()
