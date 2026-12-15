"""A review request from registered RGB boxes and source-camera motion.

An accepted native REPORT is the only way an instance enters the reference
ledger. Decisions do not read evaluator feedback, depth or simulator poses.
"""
from collections import OrderedDict
from math import atan, degrees, tan, radians
from pathlib import Path
import json

import cv2
import numpy as np


def field(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def source(row):
    if row is None:
        return None
    fid, bounds = field(row, 'frame_id'), field(row, 'bbox')
    if fid is None or bounds is None or len(bounds) != 4:
        return None
    b = tuple(map(float, bounds))
    if not (0 <= b[0] < b[2] <= 518 and 0 <= b[1] < b[3] <= 518):
        return None
    return int(fid), b


def overlap(a, b):
    da, db = (a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1])
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    return intersection/(da+db-intersection), intersection/min(da, db)


def view_relation(box1, box2):
    iou, contained = overlap(box1, box2)
    if iou >= .88:
        return 'overlapping'
    if contained < .03 and min(min(q[2]-q[0], q[3]-q[1]) for q in (box1, box2)) >= 8:
        return 'separate'
    return 'unknown'


def in_box(points, bounds):
    return (points[:, 0] >= bounds[0]) & (points[:, 0] <= bounds[2]) & (points[:, 1] >= bounds[1]) & (points[:, 1] <= bounds[3])


def bearing(box):
    return degrees(atan(((box[0]+box[2])/518.-1.)*tan(radians(60))))


class CrossViewClaimGate:
    def __init__(self):
        self.sent = {}
        self.pending = {}
        self.cache = OrderedDict()
        self.matches = OrderedDict()
        self.detector = cv2.SIFT_create(nfeatures=1400)

    def _history(self, agent, t, episode_id=None):
        actions, times, aliases = {}, {}, {}
        folder = getattr(agent, 'output_dir', None)
        trace = getattr(agent, '_action_trace_path', None)
        path = Path(trace) if trace else (Path(folder)/'action_trace.jsonl' if folder else None)
        if path is None or not path.is_file():
            return actions, times, aliases
        blocked = set()
        with path.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if episode_id and row.get('episode') and row['episode'] != episode_id:
                    continue
                k = row.get('step')
                if not isinstance(k, int) or k >= t:
                    continue
                a = (row.get('actual_action') or {}).get('id')
                actions[k] = a
                if row.get('last_motion_failed'):
                    blocked.add(k-1)
                if row.get('mapping_frame_id') is not None:
                    times[int(row['mapping_frame_id'])] = k
        for step in blocked:
            if step in actions:
                actions[step] = None
        regular = {k:fid for fid,k in times.items()}
        for d in getattr(agent,'_paper_decisions',()):
            k = d.get('step')
            if k not in regular or k >= t:
                continue
            for item in d.get('tools',()):
                answer = item.get('response') or {}
                result = answer.get('result')
                if ((item.get('request') or {}).get('name') == 'capture_frame' and
                    answer.get('ok') and isinstance(result,dict) and result.get('frame_id') is not None):
                    fid = int(result['frame_id'])
                    if fid not in times or times[fid] == k:
                        times[fid] = k
                        aliases[fid] = regular[k]
        return actions, times, aliases

    def _features(self, agent, fid, aliases):
        ids = [fid]
        if aliases.get(fid) not in (None,fid):
            ids.append(aliases[fid])
        for f in ids:
            if f in self.cache:
                self.cache.move_to_end(f)
                return self.cache[f]
            try:
                meta, raw = agent.client.get_frame_image(f)
            except (OSError,RuntimeError,TimeoutError,ConnectionError):
                continue
            if raw is None or not meta or not meta.get('found',True):
                continue
            image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if image is None or image.shape[0]!=image.shape[1]:
                continue
            gray = cv2.cvtColor(cv2.resize(image,(518,518)),cv2.COLOR_BGR2GRAY)
            kp, des = self.detector.detectAndCompute(gray,None)
            features=(np.asarray([k.pt for k in kp],np.float32), des)
            self.cache[f]=features
            if len(self.cache)>64:
                self.cache.popitem(last=False)
            return features
        return None,None

    def _matched(self,agent,a,b,aliases):
        key=(a,b)
        if key in self.matches:
            return self.matches[key]
        pts1,d1=self._features(agent,a,aliases)
        pts2,d2=self._features(agent,b,aliases)
        if d1 is None or d2 is None or min(len(d1),len(d2))<8:
            return None
        bf=cv2.BFMatcher(cv2.NORM_L2)
        def pairs(x,y):
            return {(m.queryIdx,m.trainIdx) for m,n in bf.knnMatch(x,y,k=2) if m.distance<.77*n.distance}
        forward=pairs(d1,d2)
        reverse={(j,i) for i,j in pairs(d2,d1)}
        both=sorted(forward & reverse)
        if len(both)<8:
            return None
        p=pts1[[i for i,j in both]]
        q=pts2[[j for i,j in both]]
        H,mask=cv2.findHomography(p,q,cv2.RANSAC,3.)
        if H is None or mask is None or not np.isfinite(H).all():
            return None
        value=H,p[mask.ravel()>0],q[mask.ravel()>0]
        self.matches[key]=value
        if len(self.matches)>64:
            self.matches.popitem(last=False)
        return value

    def _compare(self, agent, x, y, history):
        f,a=x
        g,b=y
        actions,times,aliases=history
        if f==g or (times.get(f) is not None and times.get(f)==times.get(g)):
            return view_relation(a,b),dict(source='same_camera_exposure')
        if f not in times or g not in times:
            return 'unknown', {}
        begin,end=times[f],times[g]
        route=[actions.get(k) for k in range(min(begin,end),max(begin,end))]
        if not route or len(route)>4 or any(act not in (2,3,6) for act in route):
            return 'unknown', {}
        yaw=(route.count(2)-route.count(3))*30*(1 if end>begin else -1)
        if not 0 < abs(yaw) <= 90:
            return 'unknown', {}
        observed=bearing(b)-bearing(a)
        if abs(observed-yaw)>18:
            return 'unknown', {}
        matched=self._matched(agent,f,g,aliases)
        if matched is None:
            return 'unknown', {}
        H,p,q=matched
        inside=in_box(p,a) & in_box(q,b)
        if len(p)<12 or np.sum(inside)<7:
            return 'unknown', {}
        span=np.ptp(p[inside],axis=0)/[a[2]-a[0],a[3]-a[1]]
        span2=np.ptp(q[inside],axis=0)/[b[2]-b[0],b[3]-b[1]]
        if min(*span,*span2)<.22:
            return 'unknown', {}
        corners=np.float32([[a[0],a[1]],[a[2],a[1]],[a[2],a[3]],[a[0],a[3]]])
        target=cv2.perspectiveTransform(corners[None],H)[0]
        if not np.isfinite(target).all() or not cv2.isContourConvex(target):
            return 'unknown', {}
        lo=np.clip(target.min(axis=0),0,518)
        hi=np.clip(target.max(axis=0),0,518)
        if np.any(hi<=lo):
            return 'unknown', {}
        iou,_=overlap((*lo,*hi),b)
        info=dict(source='observed_rotation_and_registered_features',yaw=yaw,
                  bearing_shift=round(observed,2),inliers=len(p),box_inliers=int(inside.sum()),
                  projected_iou=round(float(iou),3))
        return ('overlapping' if iou>=.5 else 'unknown'), info

    def _sources(self,agent,step,oids):
        out=[]
        for i in oids:
            row=agent.instance_store.observations.get(i)
            if row is not None and field(row,'step',step+1)<=step:
                one=source(row)
                if one and one not in out:
                    out.append(one)
        return out

    def assess(self,agent,obs,node):
        t=int(obs.step_count)
        iid=node.iid
        goal=getattr(agent,'_instance_goal_index',{}).get(iid)
        key=(goal,iid)
        current=self._sources(agent,t,node.observation_ids)
        known={n.iid:n for n in agent.instance_store.nodes}
        d=next((d for d in reversed(getattr(agent,'_paper_decisions',())) if d.get('step')==t),{})
        ws=d.get('world_state') or {}
        live=next((n for n in ws.get('instances',()) if n['id']==iid),{})
        nearby={n['id'] for n in live.get('nearby',()) if n.get('reported') and n.get('dist_m',1e9)<=1.}
        history=self._history(agent,t,getattr(obs,'episode_id',None)) if self.sent else ({},{},{})
        def result(which,why,ref=None,info=None):
            return dict(decision=which,reason=why,reference=ref,evidence=info or {})
        distinct=set()
        for (g,prior),frozen in self.sent.items():
            if g!=goal:
                continue
            if prior==iid:
                return result('reobserve','native_id_already_reported',prior)
            compare=list(frozen)
            if prior in known:
                compare+=self._sources(agent,t,known[prior].observation_ids)
            pairs=[self._compare(agent,a,b,history) for a in dict.fromkeys(compare) for b in current]
            separate=any(kind=='separate' for kind,_ in pairs)
            match=next((info for kind,info in pairs if kind=='overlapping'),None)
            if separate and match is None:
                distinct.add(prior)
                continue
            if match is not None:
                why='contradictory_registered_views' if separate else 'registered_source_matches_sent_reference'
                self.pending[key]=result('reobserve',why,prior,match)
                return self.pending[key].copy()
            if prior not in nearby:
                continue
            for dispute in ws.get('duplicate_review_pending',()):
                linked=any(n.get('instance_id')==prior and n.get('reported') and n.get('dist_m',1e9)<=1.
                           for n in dispute.get('neighbors',()))
                oid=dispute.get('observation_id')
                if not linked or oid in node.observation_ids:
                    continue
                for a in self._sources(agent,t,[oid]):
                    for b in current:
                        kind,info=self._compare(agent,a,b,history)
                        if kind=='overlapping':
                            self.pending[key]=result('reobserve','registered_source_matches_unresolved_neighbor_of_sent_report',prior,info)
                            return self.pending[key].copy()
        held=self.pending.get(key)
        if held is not None:
            if held['reference'] not in distinct:
                return result('reobserve','awaiting_separate_registered_instance',held['reference'],held['evidence'])
            del self.pending[key]
        return result('allow','distinct_in_shared_exposure' if distinct else 'no_demonstrated_identity_conflict')

    def record_sent(self,agent,obs,node):
        key=(getattr(agent,'_instance_goal_index',{}).get(node.iid),node.iid)
        self.sent[key]=self._sources(agent,int(obs.step_count),node.observation_ids)
        self.pending.pop(key,None)

