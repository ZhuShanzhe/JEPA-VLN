"""Render measured surface colors under varied Habitat light setups. All scenes are drawn from HSSD train."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import struct

import habitat_sim as hs
import magnum as mn
import numpy as np
from PIL import Image
import yaml
from habitat_sim.utils.common import quat_from_angle_axis


HERE=Path(__file__).resolve().parent
OUT=HERE/'color_training_private'
DATA=Path(os.environ.get('HSSD_SCENES',HERE.parents[1]/'jepa_vln_data_20261014/raw/hssd-hab-compat'))
SEMANTIC_ID=29477
SEED=41325
LIGHTS={'neutral':(1,1,1),'warm':(1.12,.92,.71),'cool':(.78,.94,1.16),
        'dim_neutral':(.67,.68,.69),'warm_soft':(.94,.84,.72),'bright_cool':(.95,1.05,1.15)}
FAMILIES=['white']*4+['off_white']*4+['beige']*3+['gray']*3+['chromatic']*2
PARTS=['train']*10+['calibration']*4+['test']*4


def scene_list():
    valid=yaml.safe_load((DATA/'scene_splits.yaml').read_text())['train']
    scenes=sorted(str(h) for h in valid if (DATA/'scenes'/f'{h}.scene_instance.json').is_file())
    return list(np.random.default_rng(SEED).permutation(scenes))[:len(PARTS)]


def material(family,rng):
    if family=='white':
        base=int(rng.integers(225,253)); rgb=base+rng.integers(-2,3,3)
    elif family=='off_white':
        base=int(rng.integers(231,251));rgb=np.array([base,base-rng.integers(4,9),base-rng.integers(12,21)])
    elif family=='beige':
        base=int(rng.integers(201,239));rgb=np.array([base,base-rng.integers(10,21),base-rng.integers(34,53)])
    elif family=='gray':
        base=int(rng.integers(124,206));rgb=base+rng.integers(-3,4,3)
    else:
        rgb=rng.integers(60,191,3);rgb[rng.integers(3)]=rng.integers(201,247)
        if np.ptp(rgb)<55:rgb[np.argmin(rgb)]=96
    return rgb.astype(int).tolist()


def palette():
    used=set();table={}
    for idx in range(len(PARTS)):
        for k,family in enumerate(FAMILIES):
            rng=np.random.default_rng(SEED+idx*9331+k*173)
            for attempt in range(1000):
                rgb=tuple(material(family,rng))
                if rgb not in used:break
            else:raise RuntimeError('Exhausted unique material formulas')
            used.add(rgb);table[idx,k]=list(rgb)
    return table


def glb(path,srgb,shape):
    # Closed vertical rectangular, hexagonal or rounded columns, with independent facet normals.
    n=[4,6,20][shape];angle=np.arange(n)*2*np.pi/n+(np.pi/4 if n==4 else 0.)
    ring=np.stack([.55*np.cos(angle),np.zeros(n),.28*np.sin(angle)],axis=1)
    lo=ring+[0,-.63,0];hi=ring+[0,.63,0]
    vertices=[];normals=[]
    for i in range(n):
        j=(i+1)%n
        for tri in [(lo[i],hi[i],hi[j]),(lo[i],hi[j],lo[j]),(hi[i],hi[0],hi[j]),(lo[i],lo[j],lo[0])]:
            tri=np.array(tri);normal=np.cross(tri[1]-tri[0],tri[2]-tri[0]);norm=np.linalg.norm(normal)
            if norm<1e-5:continue
            vertices.extend(tri);normals.extend([normal/norm]*3)
    v=np.asarray(vertices,dtype='<f4');normal=np.asarray(normals,dtype='<f4');blob=v.tobytes()+normal.tobytes()
    s=np.array(srgb)/255.;lin=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
    doc=dict(asset={'version':'2.0'},scene=0,scenes=[{'nodes':[0]}],nodes=[{'mesh':0}],
        meshes=[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1},'material':0}]}],
        materials=[{'doubleSided':True,'pbrMetallicRoughness':{'baseColorFactor':lin.tolist()+[1.],
            'metallicFactor':0.,'roughnessFactor':.95}}],
        buffers=[{'byteLength':len(blob)}],bufferViews=[{'buffer':0,'byteOffset':0,'byteLength':v.nbytes,'target':34962},
        {'buffer':0,'byteOffset':v.nbytes,'byteLength':normal.nbytes,'target':34962}],
        accessors=[{'bufferView':0,'componentType':5126,'count':len(v),'type':'VEC3','min':v.min(0).tolist(),'max':v.max(0).tolist()},
                   {'bufferView':1,'componentType':5126,'count':len(v),'type':'VEC3'}])
    js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*(-len(js)%4)
    path.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(js)+len(blob))+struct.pack('<I4s',len(js),b'JSON')+
                     js+struct.pack('<I4s',len(blob),b'BIN\0')+blob)


def simulator(house):
    c=hs.SimulatorConfiguration();c.scene_dataset_config_file=str(DATA/'hssd-hab.scene_dataset_config.json')
    c.scene_id=house;c.enable_physics=True;c.override_scene_light_defaults=True;c.scene_light_setup='research_color'
    if os.environ.get('COLOR_CPU_RENDER')=='1':c.gpu_device_id=-1
    specs=[]
    for name,typ in [('rgb',hs.SensorType.COLOR),('mask',hs.SensorType.SEMANTIC),('depth',hs.SensorType.DEPTH)]:
        s=hs.CameraSensorSpec();s.uuid=name;s.sensor_type=typ;s.resolution=[256,256];s.hfov=mn.Deg(75)
        s.position=mn.Vector3(0,1.06,0);specs.append(s)
    agent=hs.agent.AgentConfiguration();agent.sensor_specifications=specs
    sim=hs.Simulator(hs.Configuration(c,[agent]))
    nav=hs.NavMeshSettings();nav.set_defaults();nav.agent_radius=.18;nav.agent_height=1.4;nav.include_static_objects=True
    if not sim.recompute_navmesh(sim.pathfinder,nav) or not sim.pathfinder.is_loaded:
        sim.close();raise RuntimeError('HSSD navigation mesh unavailable')
    return sim


def illumination(sim,kind,scale):
    rgb=np.array(LIGHTS[kind])*scale
    lights=[hs.gfx.LightInfo(mn.Vector4(*direction,0),mn.Color3(*(rgb*weight)),hs.gfx.LightPositionModel.Camera)
            for direction,weight in [((-.25,-.3,-.92),.84),((.56,-.3,-.77),.48),
                                      ((.3,.45,.84),.5),((-.64,.39,.66),.35)]]
    sim.set_light_setup(lights,'research_color')


def poses(sim,rng):
    found=[];agent=sim.get_agent(0)
    for _ in range(500):
        origin=np.array(sim.pathfinder.get_random_navigable_point());yaw=rng.uniform(-math.pi,math.pi)
        if not np.isfinite(origin).all():continue
        state=hs.AgentState();state.position=origin;state.rotation=quat_from_angle_axis(yaw,np.array([0.,1.,0.]))
        agent.set_state(state)
        view=sim.get_sensor_observations();dist=float(rng.uniform(1.55,2.35))
        if np.quantile(view['depth'][80:174,92:164],.10)<dist+.18 or np.std(view['rgb'][...,:3])<9:continue
        target=origin+[-math.sin(yaw)*dist,.63,-math.cos(yaw)*dist]
        floor=sim.pathfinder.snap_point(target-[0,.63,0])
        if not np.isfinite(floor).all() or np.linalg.norm(floor-(target-[0,.63,0]))>.23:continue
        if any(np.linalg.norm(origin-v[0])<1.8 for v in found):continue
        found.append((origin,yaw,target))
        if len(found)>=4:break
    if len(found)<2:raise RuntimeError('Insufficient independent clear placements')
    return found


def render(idx,house,probe):
    split=PARTS[idx];root=OUT/('probe' if probe else 'houses')/house
    root.mkdir(parents=True,exist_ok=True); (root/'assets').mkdir(exist_ok=True)
    if (root/'complete.json').exists() and not probe:return
    sim=simulator(house)
    try:
        sim.seed(SEED+idx);sim.pathfinder.seed(SEED+idx)
        rng=np.random.default_rng(SEED+idx*131);illumination(sim,'neutral',1.)
        positions=poses(sim,rng);tm=sim.get_object_template_manager();rm=sim.get_rigid_object_manager()
        rows=[];changes=[];context_changes=[];materials=palette()
        for k,family in enumerate(FAMILIES if not probe else FAMILIES[:1]):
            srgb=materials[idx,k];mid=f'{split}_{idx:02d}_{k:02d}'
            asset=root/'assets'/f'{mid}.glb';glb(asset,srgb,k%3)
            cfg=asset.with_suffix('.object_config.json')
            cfg.write_text(json.dumps(dict(render_asset=asset.name,collision_asset=asset.name,
                requires_lighting=True,shader_type='phong',is_collidable=False,compute_COM_from_shape=False)))
            tpl=tm.load_configs(str(cfg))[0]
            actor=rm.add_object_by_template_id(tpl);actor.semantic_id=SEMANTIC_ID
            actor.motion_type=hs.physics.MotionType.KINEMATIC;actor.set_light_setup('research_color')
            for j in range(2):
                origin,yaw,target=positions[(k+j)%len(positions)]
                state=hs.AgentState();state.position=origin
                state.rotation=quat_from_angle_axis(yaw+rng.uniform(-.12,.12),np.array([0.,1.,0.]));sim.get_agent(0).set_state(state)
                actor.translation=mn.Vector3(*target);actor.rotation=mn.Quaternion.rotation(mn.Rad(yaw+rng.uniform(-.5,.5)),mn.Vector3.y_axis())
                compared=None
                for light in LIGHTS:
                    illumination(sim,light,1.);o=sim.get_sensor_observations()
                    rgb=np.ascontiguousarray(o['rgb'][...,:3]);mask=np.squeeze(o['mask'])==SEMANTIC_ID
                    if mask.sum()<550 or mask.mean()>.6:raise RuntimeError(f'bad object pixels {house} {k} {j}: {int(mask.sum())}')
                    if compared is None:compared=rgb.copy()
                    elif light=='warm':
                        delta=np.abs(rgb.astype(float)-compared.astype(float))
                        changes.append(float(delta[mask].mean()));context_changes.append(float(delta[~mask].mean()))
                    stem=f'{k:02d}_{j}_{light}';ip=root/(stem+'.jpg');mp=root/(stem+'_mask.png')
                    Image.fromarray(rgb).save(ip,quality=96,subsampling=0);Image.fromarray(mask.astype('uint8')*255).save(mp)
                    rows.append(dict(rgb=str(ip.relative_to(OUT)),mask=str(mp.relative_to(OUT)),split=split,house=house,
                        material=mid,family=family,label=int(family in ('white','off_white')),light=light,
                        intrinsic_srgb=srgb,fixture_shape=k%3,view=j,semantic_pixels=int(mask.sum())))
            rm.remove_object_by_id(actor.object_id)
        if np.median(changes)<2.:raise RuntimeError(f'lighting did not change measured target {changes}')
        (root/'records.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        (root/'complete.json').write_text(json.dumps(dict(house=house,rows=len(rows),
            target_warm_vs_neutral_mae=float(np.median(changes)),room_warm_vs_neutral_mae=float(np.median(context_changes)))))
        print('OK',idx,house,len(rows),np.median(changes),np.median(context_changes),flush=True)
    finally:sim.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--index',type=int,required=True);ap.add_argument('--probe',action='store_true')
    a=ap.parse_args();render(a.index,scene_list()[a.index],a.probe)
