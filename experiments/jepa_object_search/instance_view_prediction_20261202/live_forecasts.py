"""Independent semantic scoring of actual view forecasts. Never imported by the policy."""
from collections import Counter
import math

import cv2
import numpy as np


def bbox(mask):
    y,x=np.where(mask)
    if not len(x):
        return None
    h,w=mask.shape
    return [x.min()/w,y.min()/h,(x.max()+1)/w,(y.max()+1)/h]


def metric(pred,actual):
    p=np.asarray(pred,dtype=float)
    q=np.asarray(actual,dtype=float)
    if p.shape!=(4,) or not np.isfinite(p).all() or (p[2:]<=p[:2]).any():
        return None
    p=np.clip(p,0,1)
    intersection=np.maximum(0,np.minimum(p[2:],q[2:])-np.maximum(p[:2],q[:2])).prod()
    union=(p[2:]-p[:2]).prod()+(q[2:]-q[:2]).prod()-intersection
    center=np.linalg.norm((p[:2]+p[2:]-q[:2]-q[2:])/2)/math.sqrt(2)
    return dict(iou=round(float(intersection/union),4),center_error_diagonal=round(float(center),4))


def gate_sources(events):
    found={}
    depth=None
    index=0
    for event in events:
        if event['event']=='door_mask_depth':
            depth=event
            index=0
        if event['event']!='instance_initial_support' or depth is None or depth['step']!=event['step']:
            continue
        if index<len(depth['regions']):
            cid=event['candidate_id']
            found.setdefault(cid,dict(source_action=depth['source_step']+1,source_frame=event['source_frame'],
                        box=depth['regions'][index],admitted=bool(event['admitted'])))
            index+=1
    return list(found.values())


class ForecastAudit:
    def __init__(self,forecasts,targets,actions,cut,budget,events=(),source_images=None,source_masks=None):
        self.forecasts=forecasts
        self.targets=list(map(int,targets))
        self.actions=actions
        self.first=cut+1
        self.last=cut+budget
        self.references={}
        self.events=events
        self.anchor_records=[v for v in events if v['event']=='instance_reference_anchored']
        self.anchor_truth={}
        self.gates=gate_sources(events)
        self.gate_stats=[]
        self.source_images=source_images or {}
        self.source_masks=source_masks or {}
        self.source_mae={}
        self.anchor_target_fractions={}
        self.anchor_mask_fractions={}
        self.reference_basis={}
        self.physical_labels={}
        self.poses={}
        self.regions={}
        self.forward_m=None
        self.frames=set(range(self.first,self.last+2))
        self.frames.update(int(f['reference_action']) for f in forecasts)
        self.frames.update(int(f['source_action']) for f in self.anchor_records)

    def observe(self,env,step):
        action_num=step+1
        if action_num not in self.frames:
            return
        from habitat.utils.geometry_utils import quaternion_rotate_vector
        st=env.sim.get_agent_state()
        self.poses[action_num]=(np.asarray(st.position,dtype=float).copy(),
              quaternion_rotate_vector(st.rotation,np.array([0.,0.,-1.])))
        if self.forward_m is None:
            space=env.sim.get_agent(0).agent_config.action_space
            self.forward_m=next(float(v.actuation.amount) for v in space.values() if v.name=='move_forward')
        sensors=env.sim.get_sensor_observations()
        labels=np.squeeze(sensors['semantic'])
        if action_num in self.source_images:
            sm=lambda im:cv2.resize(im[...,:3],(48,48),interpolation=cv2.INTER_AREA).astype(np.float32)
            self.source_mae[action_num]=round(float(np.abs(sm(sensors['rgb'])-sm(self.source_images[action_num])).mean()),4)
        self.regions[action_num]={tid:dict(box=bbox(labels==tid),pixels=int(np.count_nonzero(labels==tid)))
                                  for tid in set(self.targets)|set(self.physical_labels)}
        h,w=labels.shape
        for gate in self.gates:
            if gate['source_action']!=action_num:continue
            key='_'.join(map(str,[action_num,*np.rint(gate['box']).astype(int)]))
            support=self.source_masks.get(key)
            if support is None:continue
            pixels=labels[cv2.resize(support,(w,h),interpolation=cv2.INTER_NEAREST)>0]
            if len(pixels):
                fraction=[round(np.count_nonzero(pixels==tid)/len(pixels),4) for tid in self.targets]
                self.gate_stats.append(dict(source_action=action_num,admitted=gate['admitted'],
                                            mask_target_fractions=fraction))
        origin_boxes=[(i,f['reference_action'],f['reference_box'],self.references) for i,f in enumerate(self.forecasts)]
        origin_boxes.extend((i,a['source_action'],a['region'],self.anchor_truth) for i,a in enumerate(self.anchor_records))
        for i,source,box,out in origin_boxes:
            if int(source)!=action_num:
                continue
            xy=np.asarray(box,dtype=float)*np.array([w,h,w,h])/518.
            x,y,r,b=np.rint(xy).astype(int)
            patch=labels[max(y,0):min(b,h),max(x,0):min(r,w)]
            if patch.size:
                key='_'.join(map(str,[int(source),*np.rint(box).astype(int)]))
                support=patch
                if key in self.source_masks:
                    native=cv2.resize(self.source_masks[key],(w,h),interpolation=cv2.INTER_NEAREST)>0
                    support=labels[native]
                if support.size==0:continue
                ids,counts=np.unique(support,return_counts=True)
                k=int(np.argmax(counts))
                out[i]=(int(ids[k]),float(counts[k])/support.size)
                if key in self.source_masks and counts[k]>support.size*.5:
                    tid=int(ids[k])
                    if tid not in self.physical_labels:
                        category=None
                        if tid>=0:
                            for obj in env.sim.semantic_scene.objects:
                                if obj is not None and str(obj.id).rsplit('_',1)[-1]==str(tid):
                                    category=obj.category.name() if obj.category else None
                                    break
                        self.physical_labels[tid]=category
                if out is self.anchor_truth:
                    self.anchor_target_fractions[i]=[round(np.count_nonzero(patch==target)/patch.size,4) for target in self.targets]
                    if key in self.source_masks:
                        self.anchor_mask_fractions[i]=[round(np.count_nonzero(support==target)/support.size,4) for target in self.targets]
                else:
                    self.reference_basis[i]='verified_native_mask' if key in self.source_masks else 'bounding_box'

    def final(self):
        detail=[]
        for i,f in enumerate(self.forecasts):
            origin=int(f['issued_action'])
            source=int(f['reference_action'])
            steps=[int(a) for a in f['action_sequence']]
            assert self.first<=origin<=self.last and source<=origin and steps
            ref=self.references.get(i)
            aligned=self.source_mae.get(source,float('inf'))<=3
            anchored=bool(aligned and ref and ref[0] in self.targets and ref[1]>.5)
            record=dict(issued_action=origin,reference_action=source,planned_steps=len(steps),valid_reference=anchored,
                        reference_is_B=bool(anchored and ref[0]==self.targets[4]),
                        reference_basis=self.reference_basis.get(i),
                        dominant_fraction=None if ref is None else round(ref[1],3))
            for key,box_name,dist in (('next','next_box',1),('terminal','terminal_box',len(steps))):
                until=origin+dist
                target=record[key]={}
                if until>self.last+1 or until not in self.poses:
                    target['status']='outside_window'
                    continue
                if self.actions[origin-1:until-1]!=steps[:dist]:
                    target['status']='actions_changed'
                    continue
                misses=[]
                for j in range(origin,until):
                    if self.actions[j-1]!=1:
                        continue
                    pos,forward=self.poses[j]
                    delta=(self.poses[j+1][0]-pos)[[0,2]]
                    ideal=np.asarray(forward)[[0,2]]*self.forward_m
                    misses.append(float(np.linalg.norm(delta-ideal)))
                target['max_forward_error_m']=round(max(misses,default=0),3)
                if max(misses,default=0)>.05:
                    target['status']='motion_obstructed'
                elif not aligned:
                    target['status']='unaligned_source'
                elif not anchored:
                    target['status']='ambiguous_reference'
                elif self.regions[until][ref[0]]['pixels']<103:
                    target['status']='target_not_visible'
                elif f.get(box_name) is None:
                    target['status']='no_box_predicted'
                else:
                    m=metric(f[box_name],self.regions[until][ref[0]]['box'])
                    target['status']='scored' if m else 'invalid_box'
                    if m:target.update(m)
            detail.append(record)
        stats={}
        for key in ('next','terminal'):
            scored=[v[key] for v in detail if v[key]['status']=='scored']
            stats[key]=dict(status=dict(Counter(v[key]['status'] for v in detail)),scored=len(scored),
                median_iou=round(float(np.median([v['iou'] for v in scored])),4) if scored else None,
                median_center_error_diagonal=round(float(np.median([v['center_error_diagonal'] for v in scored])),4) if scored else None)
        hints=[]
        for e in self.events:
            if e['event']!='instance_region_hint':
                continue
            indices=[i for i,a in enumerate(self.anchor_records) if a['step']<=e['step']]
            ref=self.anchor_truth.get(indices[-1]) if indices else None
            number=int(e['source_action'])
            target=None if ref is None else self.regions.get(number,{}).get(ref[0])
            hs=dict(action=int(e['step'])+1,source_action=number,method=e['method'],
                    reference_is_B=bool(ref and ref[0]==self.targets[4] and ref[1]>.5))
            if ref and ref[0] in self.targets and ref[1]>.5 and target and target['pixels']>=103:
                hs.update(metric(e['region'],target['box']) or {})
            hints.append(hs)
        anchors=[dict(source_action=a['source_action'],action=a['step']+1,source_image_mae=self.source_mae.get(a['source_action']),
                 annotated_target_fractions=self.anchor_target_fractions.get(i),
                 annotated_target_mask_fractions=self.anchor_mask_fractions.get(i),
                 dominant_target_ordinal=self.targets.index(self.anchor_truth[i][0])+1
                   if i in self.anchor_truth and self.anchor_truth[i][0] in self.targets and self.anchor_truth[i][1]>.5 else None,
                 dominant_fraction=round(self.anchor_truth[i][1],3) if i in self.anchor_truth else None) for i,a in enumerate(self.anchor_records)]
        multi=[f for f in detail if f['planned_steps']>1]
        return dict(issued=len(detail),multi_step_plans=len(multi),
                    multi_step_terminal_status=dict(Counter(f['terminal']['status'] for f in multi)),
                    source_is_B=sum(v['reference_is_B'] for v in detail),anchors=anchors,region_hints=hints,
                    reference_majority_threshold=.5,visibility_pixels=103,forward_endpoint_tolerance_m=.05,
                    summary=stats,forecasts=detail)

    def physical_tracking(self,verification):
        measured={'next':[],'terminal':[]}
        for i,f in enumerate(self.forecasts):
            ref=self.references.get(i)
            if not ref or self.reference_basis.get(i)!='verified_native_mask' or ref[1]<=.5:
                continue
            source=int(f['reference_action'])
            if self.source_mae.get(source,float('inf'))>3:continue
            for name,box,horizon in (('next','next_box',1),('terminal','terminal_box',len(f['action_sequence']))):
                status=verification['forecasts'][i][name]['status']
                if status in ('outside_window','actions_changed','motion_obstructed'):continue
                dst=self.regions[int(f['issued_action'])+horizon].get(ref[0])
                if not dst or dst['pixels']<103:continue
                v=metric(f[box],dst['box'])
                if v:measured[name].append(v)
        scopes=[]
        for tid,category in self.physical_labels.items():
            scopes.append(dict(semantic_category=category,annotated_target=tid in self.targets))
        stats={name:dict(count=len(data),median_iou=round(float(np.median([v['iou'] for v in data])),4) if data else None,
                    median_center_error_diagonal=round(float(np.median([v['center_error_diagonal'] for v in data])),4) if data else None)
               for name,data in measured.items()}
        return dict(reference_objects=scopes,physical_object_tracking_including_non_targets=stats,
                    support_gate_total=len(self.gates),support_gate_verified=self.gate_stats)
