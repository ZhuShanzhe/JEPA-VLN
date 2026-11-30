"""Independent scoring of RGB proposals using Habitat annotations after inference; no truth is passed to route code."""
import os,sys,json,csv
from pathlib import Path
from collections import Counter
import cv2,numpy as np
from PIL import Image
from habitat.config import read_write
from omegaconf import OmegaConf
from habitat.config.default_structured_configs import HabitatSimSemanticSensorConfig
from evaluation.main import run_eval
from evaluation.main.evaluator import _reset_environment,_env_action
H=Path(__file__).resolve().parent;R=H.parent;RT=R/'mapping_runtime'
from opening_memory import OpeningMemory
def read(p):return json.loads(p.read_bytes())
def scenario(r,doc):
    args=doc['manifest']['arguments'];g=Path(args['dataset_dir'])/r['scene']
    data=run_eval.load_custom_dataset(*(str(g/(k+'.json')) for k in ('episodes','queries','goals')),goal_type=args['goal_type'])
    item,=[e for e in data if e.episode_id==r['episode_id']];data.episodes=[item]
    cfg=run_eval.load_habitat_config(args['config']);sr=Path(args['scene_root'])
    run_eval.configure_hm3d_scene_root(cfg,sr);run_eval.attach_resolved_scene_paths(data,sr)
    sim=cfg.habitat.simulator;layers=sim.agents.main_agent.sim_sensors;rgb=layers.rgb
    sm=OmegaConf.structured(HabitatSimSemanticSensorConfig)
    for k in ('hfov','position','orientation'):sm[k]=rgb[k]
    sm.width=sm.height=320
    with read_write(sim):
        for k in list(layers):
            if k!='rgb':del layers[k]
        rgb.height=rgb.width=320;layers['semantic']=sm;sim.scene=item.scene_id;sim.habitat_sim_v0.gpu_device_id=-1
    labels={int(row[0]):(row[2].strip().lower(),int(row[3])) for row in csv.reader(next(sr.glob('*'+r['scene']+'*/*.semantic.txt')).open()) if len(row)==4 and row[0].isdigit()}
    env=run_eval.Env(cfg);obs=_reset_environment(env,item,data);return env,item,labels,obs
def run():
    summary={};early='--early' in sys.argv
    for row in read(RT/'pilots/jepa_round1_five_20261120/panel.json')['rows']:
        n=row['ordinal']
        if n not in (1,14,21,32):continue
        pred=read(H/'private'/(f'early_rgb_{n}.json' if early else f'rgb_{n}.json'))
        if not pred:summary[n]=dict(frames=0);continue
        ref=read(RT/'pilots/most_live_revisit_20261129/comparison/accepted/second'/(row['episode_id']+'.json'))
        result=Path(ref['result']);doc=read(result);ep=doc['episodes'][0]
        actions={q['step']:q for q in (json.loads(s) for s in (result.parent/'agent/action_trace.jsonl').read_text().splitlines())}
        images=RT/'runs'/ref['evidence']['server_run']/'mapping/diagnostics'/(row['episode_id']+'_frames')
        env,item,labels,obs=scenario(row,doc)
        counts=Counter();diffs=[];mirror_window=[];grades=[]
        try:
            doors=[i for i,(cat,reg) in labels.items() if cat in ('door','doorway','door frame','archway','doorframe','double door','open door')]
            lost=set(item.target_object_ids)-set(ep['reached_targets'])
            audit_door=[i for i in doors if n==21 and labels[i][1]==labels[next(iter(lost))][1]]
            for step in ep['paper']['steps']:
                t=step['step']
                if t>(28 if early else 150):break
                assert np.linalg.norm(env.sim.get_agent_state().position-step['position_before'])<.002
                if pred.get(str(t)) is not None:
                    sem=obs['semantic'].squeeze()
                    rgb=obs['rgb'][...,:3]
                    source=np.array(Image.open(images/('rgb_%06d.jpg'%actions[t]['mapping_frame_id'])).convert('RGB').resize((320,320)))
                    diffs.append(np.median(np.abs(rgb.astype(float)-source.astype(float))))
                    masks=[sem==i for i in doors if (sem==i).sum()>=9]
                    anydoor=bool(masks)
                    counts['frames']+=1;counts['frames_with_door_annotation']+=anydoor
                    mem=OpeningMemory();mem.update(t,None);mem.ingest(pred[str(t)])
                    # Exclude full-image and tiny boxes by the same code used online.
                    hit=False
                    for ray in mem.rays:
                        x,y,u,v=np.rint(np.array(ray['box'])*320).astype(int)
                        best=max([int(m[y:v,x:u].sum())/int(m.sum()) for m in masks]+[0])
                        fill=max([int(m[y:v,x:u].sum())/max(1,(v-y)*(u-x)) for m in masks]+[0])
                        counts['accepted_rgb_boxes']+=1
                        matched=bool(best>=.5 and fill>=.03);counts['boxes_matching_door_mask']+=matched;hit|=matched
                        target_max=max([float((sem[y:v,x:u]==i).sum())/max(1,int((sem==i).sum())) for i in audit_door]+[0])
                        if n==21 and t in (142,144,146,150):mirror_window.append(dict(step=t,score=round(ray['score'],3),visible_target_room_door_fraction_captured=round(target_max,3)))
                    counts['frames_with_matched_box']+=hit
                    if mem.rays and not anydoor:counts['no_annotated_door_with_memory_box']+=1
                    grades.append(dict(t=t,doors_visible=anydoor,accepted=len(mem.rays),match=hit))
                if 1<=step['action']<=5:obs=env.step(_env_action(step['action']))
        finally:env.close()
        summary[n]=dict(counts,median_rgb_absolute_channel_difference_vs_archived=round(float(np.median(diffs)),2),max_per_frame_median_difference=round(float(max(diffs)),2))
        if mirror_window:summary[n]['window']=mirror_window
        (H/'private'/(f'early_grade_{n}.json' if early else f'grade_{n}.json')).write_text(json.dumps(grades))
    (H/('early_controls.json' if early else 'detector_controls.json')).write_text(json.dumps(summary,indent=2)+'\n');print(summary)
if __name__=='__main__':run()
