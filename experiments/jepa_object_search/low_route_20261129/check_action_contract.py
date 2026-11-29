"""Deterministic metric RGB-D fixtures exercise the same action loop used in HSSD."""
from pathlib import Path
from types import SimpleNamespace
import json
import math
import sys
import tempfile
import numpy as np
from low_inspection import LowInspection, LowMap, PITCH_DEG, FORWARD, LEFT, RIGHT, LOOK_DOWN, LEVEL

HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/"pose_horizon_20261128"))


class Rig:
    def __init__(self,wall=False, invalid=False, cache=None):
        self.x=self.z=self.h=self.pitch=0.
        self.actions=[]
        self.wall,self.invalid,self.cache=wall,invalid,cache
        self.down_frames=0
        self.reads=0

    def frame(self):
        y,x=np.mgrid[:192,:192]
        p=np.deg2rad(self.pitch)
        height_ray=np.sin(p)+np.cos(p)*(96.-y-.5)/96.
        forward=np.cos(p)-np.sin(p)*(96.-y-.5)/96.
        side=(x+.5-96.)/96.
        dz=forward*math.cos(self.h)+side*math.sin(self.h)
        distance=np.where(height_ray < -.01,-1.31/np.minimum(-.001,height_ray),12.)
        if self.wall:
            depth=(.30-self.z)/np.maximum(.0001,dz)
            ht=1.31+depth*height_ray
            appears=(dz>0)&(ht>=0)&(ht<=.35)&(depth>.02)
            distance=np.where(appears,np.minimum(distance,depth),distance)
        if self.invalid and self.pitch:
            distance[:]=0
        d=distance.astype(np.float32)
        result=dict(x=self.x,z=self.z,yaw=self.h,depth=d,bump=False,
                    pitch_deg=self.pitch,rgb=np.full((192,192,3),13 if self.pitch else 0,np.uint8))
        if self.cache is not None:
            self.cache.observe(d,(self.x,self.z,self.h),pitch_deg=self.pitch)
            result["low_map"]=self.cache
        self.reads+=1
        return result

    def act(self,action):
        if action==LOOK_DOWN:
            assert self.pitch==0.
            self.pitch=PITCH_DEG;self.down_frames+=1
        elif action==LEVEL:
            assert self.pitch==PITCH_DEG
            self.pitch=0.
        elif action in (LEFT,RIGHT):
            assert self.pitch==0
            self.h+=(1 if action==LEFT else -1)*math.pi/6
        else:
            assert self.pitch==0. and action==FORWARD
            self.x-=.25*math.sin(self.h);self.z+=.25*math.cos(self.h)
        self.actions.append(action)
        return self.frame()


class Head:
    def __init__(self,*args):
        pass
    def observe(self,image,depth,pose):
        assert np.max(image)==0,"pitched frame entered horizontal verifier"
        return dict(accept=False)


class First:
    def __init__(self,actions):
        self.actions=actions
    def choose(self,*args):
        return dict(actions=self.actions)


class Retry:
    def choose(self,*args,external=None):
        return dict(actions=[1] if args[-1]>=1 else [])


def run(mode,rig,initial,budget):
    base=SimpleNamespace(initial=First(initial),encoder=SimpleNamespace(encode=lambda x:np.zeros((2,1024))),
                         reroute=Retry(),verifier=Head)
    actor=LowInspection(base,mode)
    with tempfile.TemporaryDirectory() as folder:
        result=actor.run(rig.frame(),[50,50,70,70],4,budget,rig.act,folder)
    assert result["actions_used"]==len(rig.actions)<=budget and rig.pitch==0
    return result["low_counts"]


def main():
    plan=[1]+[2]*6+[1]+[3]*6+[1]
    cache=LowMap()
    rig=Rig(cache=cache);memo=run("cached_pitch",rig,plan,19)
    assert memo["new_probe_pairs"]==1 and memo["cached_clear_forwards"]>=2, memo
    again=Rig(cache=cache);reuse=run("cached_pitch",again,[1],5)
    assert 4 not in again.actions and reuse["cached_clear_forwards"]>=1
    blind=Rig();raw=run("no_cache_pitch",blind,plan,21)
    assert raw["new_probe_pairs"]>=2 and raw["probes_on_known_clear"]>=1
    obstacle=Rig(wall=True);bad=run("cached_pitch",obstacle,[1],8)
    assert bad.get("probe_blocked",0)+bad.get("known_obstacle_vetoes",0)>0 and 1 not in obstacle.actions
    no_depth=Rig(invalid=True,cache=LowMap());uncertain=run("cached_pitch",no_depth,[1],9)
    assert uncertain["new_probe_pairs"]==1 and uncertain["probe_unknown"]==1 and 1 not in no_depth.actions
    again=Rig(invalid=True,cache=no_depth.cache);avoid=run("cached_pitch",again,[1],9)
    assert 4 not in again.actions and avoid["previous_inconclusive_probe_skipped"]>=1
    short=Rig();counts=run("cached_pitch",short,[1],4)
    assert counts["insufficient_probe_budget"]>0 and short.actions==[2,3]
    three=Rig();level=run("level_only",three,[1],7)
    assert all(a<=3 for a in three.actions) and level["level_surveys"]>0
    result=dict(verification="calibrated plane or low wall, no target truth in policy; real controller with deterministic proposals",
                first_visit=memo,same_episode_new_request=reuse,fresh_each_translation=raw,
                low_wall=bad,missing_depth=uncertain,revisit_missing=avoid,insufficient_budget=counts,
                original_actions=level)
    (HERE/"action_contract.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
if __name__=="__main__":
    main()
