"""A second, predeclared HSSD capture suite with class-balanced reflectance, light and view variations."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

import habitat_sim as hs
import magnum as mn
import numpy as np
from PIL import Image
import yaml
from habitat_sim.utils.common import quat_from_angle_axis

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'native_bound_review_20261203'))
import collect_hssd_color as first

OUT=HERE/'color_training_private'
PARTS=['train']*10+['calibration']*3+['test']*4
FAMILIES=['white']*4+['off_white']*6+['gray']*4+['beige']*4+['chromatic']*2
SEED=729118
# Nominal compatibility comes from material recipes; no observed image color determines a label.
TINTS=[('ivory',(255,255,240)),('linen',(250,240,230)),('oldlace',(253,245,230)),
       ('floralwhite',(255,250,240)),('whitesmoke',(245,245,245)),('seashell',(255,245,238))]
LIGHTS={'day':((1.,1.,1.),1.),'lamp':((1.16,.86,.64),.92),'overcast':((.80,.93,1.14),.99),
        'shade':((.83,.91,1.04),.62),'mixed':((1.12,.91,.78),.75),
        'oblique':((1.,.97,.92),.85),'amber_dim':((1.10,.89,.71),.59),'indirect':((.93,1.,1.04),.76)}


def houses():
    official=yaml.safe_load((first.DATA/'scene_splits.yaml').read_text())['train']
    seen=set(first.scene_list())
    pool=sorted(str(h) for h in official if str(h) not in seen and (first.DATA/'scenes'/f'{h}.scene_instance.json').is_file())
    return list(np.random.default_rng(SEED).permutation(pool))[:len(PARTS)]


def palettes():
    used={tuple(v) for v in first.palette().values()};out={}
    for i in range(len(PARTS)):
        for k,fam in enumerate(FAMILIES):
            rng=np.random.default_rng(SEED+i*1543+k*907)
            for tries in range(2000):
                if fam=='off_white':
                    name,base=TINTS[k-4];c=np.asarray(base)-rng.integers(0,10)+rng.integers(-3,4,3)
                elif fam=='white':
                    name='neutral_white';c=int(rng.integers(222,254))+rng.integers(-3,4,3)
                elif fam=='gray':
                    name='distinct_gray';c=int(rng.integers(95,196))+rng.integers(-6,7,3)
                elif fam=='beige':
                    name='beige_yellow';v=int(rng.integers(187,247));c=np.array([v,v-rng.integers(8,25),v-rng.integers(36,71)])
                else:
                    name='chromatic';c=rng.integers(45,169,3);c[rng.integers(3)]=rng.integers(211,252)
                code=tuple(np.clip(c,0,255).astype(int).tolist())
                if code not in used:break
            else:raise ValueError('palette exhausted')
            used.add(code);out[i,k]=[list(code),name]
    return out


def matte(path,rgb,k,rng):
    # Vertex-grained matte material and three facet geometries. Grain is achromatic and label independent.
    first.glb(path,rgb,k%3)
    src=path.read_bytes();n=struct.unpack_from('<I',src,12)[0]
    d=json.loads(src[20:20+n]);blob=src[28+n:]
    rough=float(rng.uniform(.75,.99));d['materials'][0]['pbrMetallicRoughness']['roughnessFactor']=rough
    count=d['accessors'][0]['count']
    vertices=np.frombuffer(blob[:12*count],dtype='<f4').reshape(-1,3)
    strength=float(rng.uniform(.005,.07))
    shade=(1.-strength*.5*(1+np.sin(8.5*vertices[:,0]+3.3*vertices[:,1]+rng.uniform(0,6))))
    values=np.ascontiguousarray(np.column_stack([shade,shade,shade,np.ones(count)]),dtype='<f4').tobytes()
    d['bufferViews'].append(dict(buffer=0,byteOffset=len(blob),byteLength=len(values),target=34962))
    d['accessors'].append(dict(bufferView=2,componentType=5126,count=count,type='VEC4'))
    d['meshes'][0]['primitives'][0]['attributes']['COLOR_0']=2
    blob+=values;d['buffers'][0]['byteLength']=len(blob)
    js=json.dumps(d,separators=(',',':')).encode();js+=b' '*(-len(js)%4)
    path.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(js)+len(blob))+struct.pack('<I4s',len(js),b'JSON')+
                     js+struct.pack('<I4s',len(blob),b'BIN\0')+blob)
    return rough,strength


def lights(sim,key,idx,setting):
    tint,intensity=LIGHTS[key];rng=np.random.default_rng(SEED+901*idx+setting*711+list(LIGHTS).index(key)*31)
    angle=rng.uniform(-1.15,1.15);h=rng.uniform(.24,.8)
    if key=='oblique':angle=np.sign(angle)*1.36
    keydir=[np.sin(angle)*np.sqrt(1-h*h),-h,-np.cos(angle)*np.sqrt(1-h*h)]
    fill=np.array([1.09,.96,.85]) if key in ('shade','overcast','indirect') else np.array([.86,.96,1.08])
    if key=='mixed':fill=np.array([.70,.95,1.25])
    defs=[(keydir,np.array(tint)*intensity*.92),((-.61,-.25,-.75),fill*intensity*.38),
          ((.52,.47,.71),fill*intensity*.44),((-.54,.12,.83),np.array(tint)*intensity*.28)]
    sim.set_light_setup([hs.gfx.LightInfo(mn.Vector4(*d,0),mn.Color3(*c),hs.gfx.LightPositionModel.Camera)
                         for d,c in defs],'research_color')


def render(idx):
    house=houses()[idx];split=PARTS[idx];root=OUT/'houses'/house
    root.mkdir(parents=True,exist_ok=True);(root/'assets').mkdir(exist_ok=True)
    if (root/'complete.json').is_file():return
    sim=first.simulator(house)
    try:
        rng=np.random.default_rng(SEED+idx*443);sim.seed(SEED+idx);sim.pathfinder.seed(SEED+idx)
        lights(sim,'day',idx,0);points=first.poses(sim,rng);materials=palettes()
        manager=sim.get_object_template_manager();objects=sim.get_rigid_object_manager()
        rows=[];deltas=[];bgdeltas=[];excluded=0
        for k,fam in enumerate(FAMILIES):
            intrinsic,base=materials[idx,k];mid=f'diversity_{idx:02d}_{k:02d}'
            asset=root/'assets'/f'{mid}.glb';rough,grain=matte(asset,intrinsic,k,rng)
            cfg=asset.with_suffix('.object_config.json');cfg.write_text(json.dumps(dict(render_asset=asset.name,
                collision_asset=asset.name,requires_lighting=True,shader_type='phong',is_collidable=False)))
            actor=objects.add_object_by_template_id(manager.load_configs(str(cfg))[0]);actor.semantic_id=first.SEMANTIC_ID
            actor.motion_type=hs.physics.MotionType.KINEMATIC;actor.set_light_setup('research_color')
            for view in range(3):
                origin,yaw,target=points[(k+view)%len(points)];origin=origin.copy();origin[1]+=rng.uniform(-.24,.28)
                st=hs.AgentState();st.position=origin
                st.rotation=(quat_from_angle_axis(yaw+rng.uniform(-.14,.14),np.array([0.,1.,0.]))*
                             quat_from_angle_axis(rng.uniform(-.14,.10),np.array([1.,0.,0.])))
                sim.get_agent(0).set_state(st);actor.translation=mn.Vector3(*target)
                actor.rotation=mn.Quaternion.rotation(mn.Rad(yaw+rng.uniform(-1.25,1.25)),mn.Vector3.y_axis())
                neutral=None
                for illum in LIGHTS:
                    lights(sim,illum,idx,view);o=sim.get_sensor_observations()
                    image=np.ascontiguousarray(o['rgb'][...,:3]);m=(np.squeeze(o['mask'])==first.SEMANTIC_ID)
                    if m.sum()<350 or m.mean()>.60 or (image[m].max(1)<12).mean()>.85 or (image[m].min(1)>248).mean()>.85:
                        excluded+=1;continue
                    if illum=='day':neutral=image.copy()
                    if neutral is not None and illum=='lamp':
                        ab=np.abs(image.astype(float)-neutral.astype(float));deltas.append(float(ab[m].mean()));bgdeltas.append(float(ab[~m].mean()))
                    stem=f'{k:02d}_{view}_{illum}';ip=root/(stem+'.jpg');mp=root/(stem+'_mask.png')
                    Image.fromarray(image).save(ip,quality=96,subsampling=0);Image.fromarray(m.astype('uint8')*255).save(mp)
                    rows.append(dict(rgb=str(ip.relative_to(OUT)),mask=str(mp.relative_to(OUT)),house=house,material=mid,
                        split=split,light=illum,family=fam,label=int(fam in ('white','off_white')),intrinsic_srgb=intrinsic,
                        nominal_finish=base,roughness=round(rough,4),grain_amplitude=round(grain,4),
                        view=view,semantic_pixels=int(m.sum())))
            objects.remove_object_by_id(actor.object_id)
        if len(rows)<420 or len(deltas)<25 or np.median(deltas)<3.:raise ValueError('quality gate')
        (root/'records.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in rows))
        r=dict(house=house,rows=len(rows),excluded=excluded,target_lighting_mae=float(np.median(deltas)),room_lighting_mae=float(np.median(bgdeltas)))
        (root/'complete.json').write_text(json.dumps(r));print(r,flush=True)
    finally:sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True)
    render(p.parse_args().index)
