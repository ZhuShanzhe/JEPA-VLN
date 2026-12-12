"""Metric grid primitives used by the level-branch selector."""
import heapq
import itertools
import math
import cv2
import numpy as np

STEP=.25

TURN=math.pi/6

def unit(yaw):
    return np.array([-math.sin(yaw),math.cos(yaw)])

def key(p):
    return (math.floor(10*p[0]+.500001),math.floor(10*p[1]+.500001))

def route(cells,pose,goal,radius,limit=32,deny=()):
    """A* in actual movement increments. No plans through unseen floor."""
    x,y,yaw=pose
    gx,gy=goal
    vectors=[(-math.sin(yaw+i*TURN),math.cos(yaw+i*TURN)) for i in range(12)]
    lane=radius+.055
    get=cells.get
    def state(x,y):return get((math.floor(x*10+.500001),math.floor(y*10+.500001)),0)
    def clear(x,y,u,v):
        for r in (.085,.17,.25,.34):
            a=x+r*u;b=y+r*v
            if state(a,b)!=3 or state(a+lane*v,b-lane*u)>=4 or state(a-lane*v,b+lane*u)>=4:return False
        return True
    q=[(0.,0,0.,x,y,0,())];seen={};counter=itertools.count(1)
    for _ in range(6000):
        if not q:return ()
        _,_,cost,x,y,h,path=heapq.heappop(q)
        k=round(x*14),round(y*14),h
        if seen.get(k,1.e6)<=cost:continue
        seen[k]=cost
        if math.hypot(x-gx,y-gy)<.23:return path
        if len(path)>=limit:continue
        for a in (1,2,3):
            if a==1:
                u,v=vectors[h]
                if (h in deny and 1 not in path) or not clear(x,y,u,v):continue
                xx,yy,hh=x+STEP*u,y+STEP*v,h
            else:
                if path and path[-1]+a==5:continue
                xx,yy,hh=x,y,(h+(1 if a==2 else -1))%12
            g=cost+(1. if a==1 else 1.10)
            if seen.get((round(xx*14),round(yy*14),hh),1.e6)<=g:continue
            dist=math.hypot(gx-xx,gy-yy)
            u,v=vectors[hh]
            rank=g+1.32*dist/STEP+1.18*(1.-((gx-xx)*u+(gy-yy)*v)/max(.001,dist))
            heapq.heappush(q,(rank,next(counter),g,xx,yy,hh,path+(a,)))
    return ()

class ExitMemory:
    def __init__(self):
        self.rays={};self.visited=set();self.failures=[];self.used=set()
        self.leg=None;self.next_pick=0;self.at=-1;self.answer=None;self.recent=[]

    def stamp(self,cells,p):
        x,y=key(p)
        return {(i,j) for i in range(x-10,x+11) for j in range(y-10,y+11) if cells.get((i,j))==3}

    def blocked(self,cells,goal,step):
        for center,stamp,until,n,why in self.failures:
            if step<until and np.linalg.norm(np.subtract(center,goal))<.85 and len(self.stamp(cells,center)-stamp)<32:return True
        return False

    def options(self,cells,pose,radius,step):
        if not self.visited or not cells:return []
        # Connected footprint and clearance. Unknown cells score possible information only,
        # never as navigable or as a proposed waypoint.
        xy=np.array(list(cells),int)
        origin=xy.min(0)-12
        size=xy.max(0)-origin+13
        if size.max()>2400:return []
        grid=np.zeros(tuple(size),np.uint8)
        grid[tuple((xy-origin).T)]=list(cells.values())
        wall_dist=cv2.distanceTransform((grid<4).astype(np.uint8),cv2.DIST_L2,5)
        free=(grid==3)&(wall_dist>radius*10+.4)
        start=tuple(np.array(key(pose))-origin)
        if not all(0<=x<n for x,n in zip(start,size)):return []
        free[start]=True
        _,labels=cv2.connectedComponents(free.astype(np.uint8),connectivity=4)
        valid=labels==labels[start]
        visits=np.ones_like(grid)
        v=np.array(list(self.visited),int)-origin
        v=v[((v>=0)&(v<size)).all(1)]
        visits[tuple(v.T)]=0
        clearance=cv2.distanceTransform(visits,cv2.DIST_L2,5)*.1
        unseen=valid&(clearance>.78)
        # Cluster free space that has yet to be entered, across all older views.
        count,clusters,stats,_=cv2.connectedComponentsWithStats(unseen.astype(np.uint8),connectivity=4)
        boundary=(grid<3).astype(np.float32)
        edge=cv2.boxFilter(boundary,-1,(11,11))
        area=cv2.boxFilter(unseen.astype(np.float32),-1,(13,13))
        out=[];allrays=[item for views in self.rays.values() for item in views]
        for i in range(1,count):
            mass=int(stats[i,cv2.CC_STAT_AREA])
            if mass<32:continue
            idx=np.argwhere((clusters==i)&(clearance>1.04)&(wall_dist>=radius*10+1.35)&(area>.16))
            if not len(idx):continue
            pts=(idx+origin)*.1
            history=clearance[tuple(idx.T)]
            near=np.linalg.norm(pts-np.asarray(pose[:2]),axis=1)
            supports=np.zeros(len(pts));which=np.full(len(pts),-1,int)
            for start0,ray,src in allrays:
                rel=pts-start0
                distance=np.linalg.norm(rel,axis=1)
                cosine=(rel@ray)/np.maximum(.1,distance)
                ok=(cosine>.88)&(distance<5.5)&(distance>.5)
                supports[ok]+=np.clip((cosine[ok]-.88)/.12,.0,1.)
                which[ok]=src
            score=(1.50*np.minimum(history,3.5)+1.5*np.minimum(edge[tuple(idx.T)],.4)
                    +area[tuple(idx.T)]+.9*np.minimum(supports/2,1)+.16*np.minimum(wall_dist[tuple(idx.T)],5)
                    +.5*min(mass/150,1)-.23*near)
            for j in np.argsort(-score):
                q=pts[j]
                if any(np.linalg.norm(q-k['goal'])<1.05 for k in out):continue
                if self.blocked(cells,q,step):continue
                out.append(dict(goal=q,source=int(which[j]),mass=mass,novel=round(float(history[j]),2),
                                utility=round(float(score[j]),3),support=round(float(supports[j]),2)))
                if len(out)>=24:break
        return sorted(out,key=lambda a:-a['utility'])
