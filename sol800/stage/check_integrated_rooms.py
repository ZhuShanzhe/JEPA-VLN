"""Independent room attribution from semantic floor pixels directly under the executed trajectory."""
import json,os,time
from pathlib import Path
import numpy as np
import quaternion
from collections import Counter
from test_metric_camera_map import _reset_environment,case,environment,evidence
stage=Path(__file__).resolve().parent
t=stage/'trial19'
s=stage/'supervision'
def read(p,default=None):
    try:return json.loads(p.read_bytes())
    except (OSError,ValueError):return default
def write(p,obj):
    tmp=p.with_suffix('.roomtmp')
    tmp.write_text(json.dumps(obj))
    tmp.replace(p)
_,manifest,b=evidence('native',case(14))
env,ds,ep=environment(manifest,b)
try:
    _reset_environment(env,ep,ds)
    sim=env.sim
    agent=sim.get_agent(0)
    init=agent.get_state()
    initial=init.position.copy()
    index={}
    for n,obj in enumerate(sim.semantic_annotations().objects):
        if obj is None or obj.category is None:continue
        try:k=int(obj.id.split('_')[-1])
        except (AttributeError,ValueError):k=n
        index[str(k)]=dict(category=obj.category.name(),region=obj.region.id if obj.region else None)
    write(s/'scene_index_private.json',index)
    facing=quaternion.from_rotation_vector(np.array([-np.pi/2,0.,0.]))
    seen={}
    def floor(pos):
        key=tuple(np.rint(pos*1000).astype(int))
        if key in seen:return seen[key]
        state=agent.get_state()
        state.position=np.asarray(pos,dtype='float32')
        for k,cam in state.sensor_states.items():
            cam.position=state.position+np.array([0.,.75,0.])
            cam.rotation=facing
        agent.set_state(state,reset_sensors=False,infer_sensor_states=False)
        im=sim.get_sensor_observations()['semantic'].squeeze()
        h,w=im.shape
        # Radius ~0.14 m at the floor. Ignore furniture, doors and void pixels.
        yy,xx=np.ogrid[:h,:w]
        patch=im[(yy-h/2)**2+(xx-w/2)**2<(.055*w)**2]
        ids,counts=np.unique(patch,return_counts=True)
        votes=Counter()
        for i,c in zip(ids,counts):
            item=index.get(str(int(i)),{})
            if item.get('category') in ('floor','rug','carpet'):
                votes[item['region']]+=int(c)
        label=None
        if votes and votes.most_common()[0][1]>.6*patch.size:label=votes.most_common()[0][0]
        seen[key]=label
        return label
    print('initial',floor(initial),flush=True)
    prev=-1
    driver=int((stage/'full_sweep.pid').read_text())
    while True:
        feedback=read(t/'actual_feedback_private.json',[])
        n=min(len(feedback),read(s/'status.json',{}).get('verified',0))
        if n!=prev:
            positions=[initial]+[np.array(i['post_pose'][0]) for i in feedback[:n]]
            groups=[]
            for k,xyz in enumerate(positions):
                label=floor(xyz)
                if not groups or label!=groups[-1]['room']:groups.append(dict(start=k,room=label,end=k,max_interior_travel=0.,unique_positions=1))
                g=groups[-1];g['end']=k
                g['max_interior_travel']=max(g['max_interior_travel'],round(float(np.linalg.norm(xyz-positions[g['start']])),3))
                if g['start']<k and np.linalg.norm(xyz-positions[k-1])>.05:g['unique_positions']+=1
            write(s/'room_check.json',dict(verified=n,origin=floor(initial),segments=groups))
            if prev<0 or groups[-1]['start']>prev:print(n,groups[-1],flush=True)
            prev=n
        if not Path(f"/proc/{driver}").exists() and not Path('/proc/'+(s/'monitor.pid').read_text()).exists():break
        time.sleep(4)
finally:env.close()
