"""Check the white-door registration against the scene after the run, never in policy."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from habitat.sims.habitat_simulator.actions import HabitatSimActions

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/name) for name in ("revisit_breakpoints_20261201","registered_instance_audit_20261201")]
from branch import PANEL,selected_state
from sources import RT,case,evidence,environment,inspect_mask,lines,locate_sources,view_signature,_env_action,_reset_environment
sys.path.insert(0,str(HERE.parent/"jepa_reid_v21/detector"))
from proposal_worker import ProposalWorker


def audit():
    ordinal=32
    receipt,path,episode=evidence("fixed_jepa",case(ordinal))
    cut=PANEL[ordinal][0]
    _,nodes,saved,_,_=selected_state(episode,cut)
    motion=lines(path.parent/"agent/action_trace.jsonl")
    times=locate_sources(episode["paper"]["agent_trace"],motion)
    folder=RT/"runs"/receipt["evidence"]["server_run"]/"mapping/diagnostics"/(episode["episode_id"]+"_frames")
    records=[saved[i] for i in nodes[3]["observation_ids"] if i in saved]
    env,ds,item=environment(path,episode)
    observations=[]
    live=[]
    try:
        _reset_environment(env,item,ds)
        agent=env.sim.get_agent(0)
        objects=env.sim.semantic_annotations().objects
        eligible=set(map(int,item.target_object_ids))
        categories={objects[i].category.name().casefold() for i in eligible}
        siblings={i for i,o in enumerate(objects) if o and o.category and o.category.name().casefold() in categories}
        for step,event in enumerate(episode["paper"]["steps"][:cut+1]):
            assert np.linalg.norm(agent.get_state().position-event["position_before"])<=.002
            matches=[(rec,folder/f"rgb_{sourceid:06d}.jpg") for rec in records
                     for t,sourceid,_ in times.get(rec["frame_id"],[]) if t==step]
            if matches:
                sensors=env.sim.get_sensor_observations()
                current=view_signature(sensors["rgb"])
                mask=np.squeeze(sensors["semantic"])
                for record,picture in matches:
                    if not picture.is_file():
                        continue
                    with Image.open(picture) as file:
                        error=float(np.abs(current-view_signature(np.asarray(file.convert("RGB")))).mean())
                    if error<=3.:
                        hit=inspect_mask(mask,record.get("bbox"),record.get("pixel"),eligible,siblings)
                        if hit["status"]=="valid":
                            observations.append(dict(source_step=step+1,box_has_task_instance=bool(hit["eligible_pixel_fractions"]),
                                peak_task_instance_fraction=max(hit["eligible_pixel_fractions"].values(),default=0.),
                                pick_is_task_instance=hit["anchor_id"] in eligible,
                                same_category_count=len(hit["same_category_ids_in_box"])))
            if step==cut:
                frames=env.sim.get_sensor_observations()
                image=cv2.resize(frames["rgb"][...,:3],(518,518),interpolation=cv2.INTER_AREA)
                detector=ProposalWorker(HERE.parent/"b_verification/env/bin/python",HERE.parent,"cpu","base")
                try:
                    detections=detector.detect(image,"door")
                finally:
                    detector.close()
                mask=np.squeeze(frames["semantic"])
                for det in sorted(detections,key=lambda row:-row["score"])[:2]:
                    if det["score"]<.52:
                        continue
                    hit=inspect_mask(mask,det["xyxy"],None,eligible,siblings)
                    if hit["status"]=="valid":
                        live.append(dict(confidence=round(float(det["score"]),3),
                            box_has_task_instance=bool(hit["eligible_pixel_fractions"]),
                            peak_task_instance_fraction=max(hit["eligible_pixel_fractions"].values(),default=0.),
                            same_category_count=len(hit["same_category_ids_in_box"])))
            action=event["action"]
            if action in (1,2,3):agent.act(getattr(HabitatSimActions,_env_action(action)))
            elif action in (4,5):env.task.actions[_env_action(action)].step(task=env.task)
            else:assert action in (0,6)
    finally:
        env.close()
    return dict(registered_sources=len(records),rgb_verified_source_views=observations,
                independent_detector_at_breakpoint=live)


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
