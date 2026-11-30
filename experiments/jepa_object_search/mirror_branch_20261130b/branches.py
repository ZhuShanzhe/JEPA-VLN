"""Recover bearings of archived frontier markers and compare with independent room geometry."""
import json, math, os
import cv2, quaternion
from PIL import Image
from geometry import *

def angle(v):
    return math.degrees(math.atan2(v[1],v[0]))

def delta(a,b):
    return (a-b+180)%360-180

def measure(png):
    a=np.asarray(Image.open(png).convert('RGB'))
    pose=np.all(a==[40,80,220],axis=2).astype('uint8')
    dist=cv2.distanceTransform(pose,cv2.DIST_L2,5)
    _,v,_,center=cv2.minMaxLoc(dist)
    assert v>=4, (png,v)
    pur=np.all(a==[150,60,200],axis=2).astype('uint8')
    _,labels,stats,cens=cv2.connectedComponentsWithStats(pur,8)
    centers=[c for c,(x,y,w,h,n) in zip(cens[1:],stats[1:]) if 13<=w<=19 and 13<=h<=19 and n>=85]
    return np.array(center),centers

def main():
    env,item,ep,meta,regions,path=load()
    try:
        rows=read(ROOT/'most_remaining_20261130/private/21/details.json')['frames']
        cues=read(HERE/'private/room_cues.json')
        pdir=path.parent/'agent'
        decisions=[json.loads(l) for l in (pdir/'decision_trace.jsonl').read_text().splitlines()]
        actions=[json.loads(l) for l in (pdir/'action_trace.jsonl').read_text().splitlines()]
        lost=set(item.target_object_ids)-set(ep['reached_targets'])
        region=regions[next(iter(lost))][1]
        door,=[i for i,(name,r) in regions.items() if name=='door' and r==region]
        sem_obj=next(o for o in env.sim.semantic_scene.objects if o is not None and int(o.id.split('_')[-1])==door)
        door_xyz=np.array(sem_obj.aabb.center() if callable(sem_obj.aabb.center) else sem_obj.aabb.center)
        out={}; full={}; sim=env.sim
        vp=np.load(HERE/'private/viewpoints.npz')
        def fwd(rot):
            return angle(quaternion.rotate_vectors(quaternion.from_float_array(rot),[0,0,-1])[[0,2]])
        for rec in decisions:
            t=rec['step'];w=rec['world_state'];f=w['frontiers'];nav=w['navigation']
            if not nav.get('current_pose') or t>150 or not f:continue
            pose=nav['current_pose'];s=rec['agent_snapshot']
            if not s.get('world_anchor') or not s.get('slam_anchor') or not s['metric_transform'].get('scale'):continue
            world0,compass=s['world_anchor'];ax,ay,az,yaw0=s['slam_anchor']
            alpha=math.atan2(-math.cos(compass),-math.sin(compass))+yaw0
            def project(xy):
                x,y=xy
                return np.array([world0[0],world0[2]])+np.array([math.cos(alpha)*x+math.sin(alpha)*y,math.sin(alpha)*x-math.cos(alpha)*y])
            x,y=pose['x_m'],pose['y_m'];xy=project([x-ax*s['metric_transform']['scale'],y-ay*s['metric_transform']['scale']])
            yaw=math.degrees(alpha)-pose['yaw_deg']
            p=np.asarray(rows[t]['p']); actual_heading=fwd(rows[t]['rot'])
            anchor_step=next((a['step'] for a in reversed(actions[:t+1]) if a['mapping_frame_id']==nav['current_frame_id']),None)
            ref={'physical_current':(p,actual_heading)}
            if anchor_step is not None:ref['current_keyframe']=(np.asarray(rows[anchor_step]['p']),fwd(rows[anchor_step]['rot']))
            imgs=sorted((pdir/'vlm_inputs').glob(f'*step-{t}_call-*_01-topdown_map.png'))
            disp=[]
            for img in imgs:
                c,fs=measure(img)
                ang=[angle([(z-c)[0],-(z-c)[1]]) for z in fs]
                if len(ang)!=len(f):
                    disp.append({'marker_count':len(ang)});continue
                disp.append(dict(map_directions=[round(i,1) for i in ang],marker_count=len(ang)))
            if not imgs:continue
            d={'selectable':len(f),'state_pose_frame_lag_steps':t-anchor_step if anchor_step is not None else None,
               'yaw_registration_error_deg':round(abs(delta(yaw,actual_heading)),1),
               'position_registration_error_m':round(float(np.linalg.norm(xy-p[[0,2]])),2),'archived_map_calls':len(imgs)}
            if 'map_directions' not in disp[-1]:out[t]=d;continue
            dirs=disp[-1]['map_directions']
            all_end=vp['pos'][np.max(vp['pixels'],axis=1)>=103]
            navpath=habitat_sim.MultiGoalShortestPath();navpath.requested_start=p.astype('float32');navpath.requested_ends=np.asarray(all_end,dtype='float32')
            assert sim.pathfinder.find_path(navpath)
            pts=np.asarray(navpath.points)
            def divergence(h):
                c=pts[np.argmax(np.linalg.norm(pts[:,[0,2]]-p[[0,2]],axis=1)>.05)]
                return round(abs(delta(h,angle((c-p)[[0,2]]))),1)
            true_door_heading=angle(door_xyz[[0,2]]-p[[0,2]])
            # One transform uses the native world anchor, a second enforces same-state actual yaw, to bound heading sensitivity.
            h_native=[math.degrees(alpha)-a for a in dirs]
            h_local=[actual_heading-delta(a,pose['yaw_deg']) for a in dirs]
            d.update(dict(extracted=len(dirs),map_calls_consistent_bearings=all(v==disp[-1] for v in disp),
                frontier_distance_angle_to_door_deg_native=sorted(round(abs(delta(h,true_door_heading)),1) for h in h_native),
                frontier_distance_angle_to_door_deg_yaw_reanchored=sorted(round(abs(delta(h,true_door_heading)),1) for h in h_local),
                frontier_distance_angle_to_shortest_visible_path_deg_native=sorted(divergence(h) for h in h_native),
                frontier_distance_angle_to_shortest_visible_path_deg_yaw_reanchored=sorted(divergence(h) for h in h_local)))
            if t==150:
                err=[]
                for k in range(142,147):
                    q=quaternion.from_float_array(rows[k]['rot'])
                    cam=np.asarray(rows[k]['p'])+np.array([0,1.5,0])
                    xcam,ycam,zcam=quaternion.rotate_vectors(q.conj(),door_xyz-cam)
                    predicted=.5+xcam/(-zcam*2*math.tan(math.pi/3))
                    err.append(abs(predicted-cues[k]['door']['col_fraction']))
                d['max_door_projection_vs_mask_centroid_image_width_142_146']=round(max(err),3)
            full[t]=dict(reference=str(ref),display=disp,estimated_xy=xy.tolist(),true_xyz=p.tolist(),true_door=door_xyz.tolist())
            out[t]=d
        save(HERE/'private/branch_maps.json',full);save(HERE/'frontier_heading.json',out)
        window=[]
        for t in range(142,151):
            a=actions[t];r=rows[t]
            window.append(dict(step=t,action=r['a'],mode=a['agent_mode'],high_level=any(q['step']==t for q in decisions),
               door_px=cues[t]['door']['px'],door_horizontal_fraction=cues[t]['door']['col_fraction'],
               room_floor_px=cues[t]['floor']['px'],distance_to_moderate_visible_sample_m=round(read(HERE/'private/history_d103.json')[t],3)))
        save(HERE/'decision_window.json',window)
        print('candidates',out.get(150),flush=True);print('window',window,flush=True)
    finally:env.close()
if __name__=='__main__':main()
