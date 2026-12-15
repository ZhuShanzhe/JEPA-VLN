"""Ephemeral RGB opening hypotheses in a local action-odometry frame."""
import math
import numpy as np

def rgb_has_detail(rgb):
    thumbnail=np.asarray(rgb)[::8,::8,:3]
    return thumbnail.size>0 and any(np.ptp(np.percentile(thumbnail[:,:,c],[5,95]))>=12 for c in range(3))

def direction(rad):
    return np.array([math.cos(rad),math.sin(rad)])
def angle_delta(a,b):
    return math.remainder(float(a-b),2*math.pi)
class OpeningMemory:
    def __init__(self):
        self.position=np.zeros(2);self.yaw=0.;self.step=None;self.rays=[];self.tried=[]
    def update(self,t,previous,stalled=False):
        if self.step==t:return
        if self.step is not None and t!=self.step+1:
            self.rays=[];self.tried=[];self.position=np.zeros(2);self.yaw=0.
        elif self.step is not None:
            if previous==1 and not stalled:self.position+=.25*direction(self.yaw)
            if previous==2:self.yaw+=math.pi/6
            if previous==3:self.yaw-=math.pi/6
        self.step=t;self.rays=[r for r in self.rays if t-r['t']<=32];self.tried=[r for r in self.tried if t-r[0]<=64]
    def ingest(self,boxes):
        for b in boxes:
            x0,y0,x1,y1=b['xyxy']
            if not (0<=x0<x1<=1 and 0<=y0<y1<=1):continue
            if x1-x0>.66 or y1-y0>.94 or y1-y0<.10:continue
            bearing=self.yaw-math.atan((x0+x1-1)*math.tan(math.pi/3))
            self.rays.append(dict(t=self.step,origin=self.position.copy(),yaw=self.yaw,bearing=bearing,score=b['score'],box=b['xyxy']))
    def options(self,grid,pose,scale,budget):
        if grid is None or pose is None or not scale or budget<3:return []
        anchor=np.array(pose[:2]);ca=math.cos(pose[2]-self.yaw);sa=math.sin(pose[2]-self.yaw)
        rotation=np.array([[ca,-sa],[sa,ca]])
        reverse=rotation.T
        start=grid.world_to_cell(anchor)
        if not grid.in_bounds(start):return []
        max_error=.65
        if not grid.traversable(start):
            candidates=[]
            ix,iy=start;n=int(math.ceil(max_error/(grid.res*scale)))
            for y in range(iy-n,iy+n+1):
                for x in range(ix-n,ix+n+1):
                    if not grid.in_bounds((x,y)) or not grid.traversable((x,y)):continue
                    distance=np.linalg.norm(grid.cell_to_world((x,y))-anchor)*scale
                    if distance>max_error:continue
                    link=np.rint(np.linspace(start,(x,y),max(abs(x-ix),abs(y-iy))+1)).astype(int)
                    if not all(grid.in_bounds(z) and not grid.raw_obstacle[z[1],z[0]] and (grid.free[z[1],z[0]] or grid.traversed[z[1],z[0]]) for z in link):continue
                    candidates.append((distance,x,y))
            if not candidates:return []
            _,x,y=min(candidates);start=(x,y)
        start_xy=grid.cell_to_world(start)
        # Score route endpoints by angular agreement from multiple independent observations.
        # Rays weakly constrain distance; endpoints are explicitly approach/reinspection sites.
        opts=[];ix,iy=grid.world_to_cell(anchor);n=int(math.ceil(4./(scale*grid.res)))+1
        sy,sx=grid.free.shape;l,r=max(ix-n,0),min(ix+n+1,sx);b,t=max(iy-n,0),min(iy+n+1,sy)
        if l>=r or b>=t:return []
        yy,xx=np.nonzero(grid.free[b:t,l:r] & ~grid.obstacle[b:t,l:r]);yy=yy+b;xx=xx+l
        pts=np.array([grid.cell_to_world((x,y)) for x,y in zip(xx,yy)])
        if not len(pts):return []
        odom=(pts-anchor)@reverse.T*scale+self.position
        current_distance=np.linalg.norm(odom-self.position,axis=1)
        for k,p in enumerate(odom):
            if not 0.95<=current_distance[k]<=4.:continue
            if any(np.linalg.norm(p-v)<.85 for _,v in self.tried):continue
            support=[]
            for r in self.rays:
                line=p-r['origin'];distance=np.linalg.norm(line)
                if not .60<=distance<=4.5:continue
                residual=abs(angle_delta(math.atan2(line[1],line[0]),r['bearing']))
                if residual<=math.radians(19):support.append((r,residual))
            if not any(a['t']!=b['t'] and (np.linalg.norm(a['origin']-b['origin'])>=.18 or abs(angle_delta(a['yaw'],b['yaw']))>=math.radians(20))
                       for i,(a,_) in enumerate(support) for b,_ in support[:i]):continue
            best_by_time={}
            for r,e in support:
                strength=r['score']*math.exp(-e/.27)*math.exp(-(self.step-r['t'])/28)
                if strength>best_by_time.get(r['t'],0):best_by_time[r['t']]=strength
            score=sum(sorted(best_by_time.values(),reverse=True)[:4])/(1+.09*current_distance[k])
            opts.append((score,k,sorted(best_by_time)))
        chosen=[]
        for score,k,times in sorted(opts,reverse=True):
            p=pts[k]
            if any(np.linalg.norm(p-z['world'])*scale<1.1 for z in chosen):continue
            path=grid.astar(start_xy,p,snap_radius=1)
            if path is None or len(path)<2:continue
            path=np.asarray(path)
            if np.linalg.norm(path[-1]-p)*scale>.26:continue
            length=(np.linalg.norm(start_xy-anchor)+np.linalg.norm(np.diff(path,axis=0),axis=1).sum())*scale
            if length>min(8.,.25*(budget-1)):continue
            strongest=max((r for r in self.rays if r['t'] in times),key=lambda r:r['score']*np.exp(-(self.step-r['t'])/28)*np.exp(-abs(angle_delta(math.atan2(*(odom[k]-r['origin'])[::-1]),r['bearing']))/.27))
            viewing_yaw=strongest['bearing']+pose[2]-self.yaw
            chosen.append(dict(world=p,scale=scale,path=grid.shortcut(list(path)),path_cost_m=float(length),terminal_yaw=float(viewing_yaw),
                         evidence_steps=times,score=float(score),odom=odom[k],novelty='remembered_rgb_opening',reason='opening_reinspection',
                         branch_id='opening_'+str(times[-1])+'_'+str(len(chosen)),key=('opening',times[-1],len(chosen))))
            if len(chosen)>=2:break
        return chosen


