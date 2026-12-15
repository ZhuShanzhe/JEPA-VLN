"""Equivalent per-ray voter, used only by our agent. Avoid scanning all short rays for one long ray."""
import numpy as np

def sparse_votes(xy,z,fids,cam_centers,cam_fids,qlo,res,shape,floor_z,u,max_rays_per_frame=400,
                 torso_low_m=.25,torso_high_m=1.6):
    h,w=shape
    votes=np.zeros((h,w),np.int32)
    if fids is None or cam_fids is None:return votes>0,votes
    fid=np.asarray(fids);pts=np.asarray(xy);alt=np.asarray(z)
    order=np.arange(len(fid))
    if np.any(fid[1:]<fid[:-1]):
        order=fid.argsort(kind='stable');fid=fid[order]
    cams={int(k):np.asarray(c,np.float64) for k,c in zip(cam_fids,cam_centers)}
    ids=[];origins=[]
    for key,c in cams.items():
        i,j=np.searchsorted(fid,key),np.searchsorted(fid,key,'right')
        if i==j:continue
        chosen=order[i:j]
        if len(chosen)>max_rays_per_frame:
            chosen=chosen[np.linspace(0,len(chosen)-1,max_rays_per_frame).astype(np.int64)]
        ids.append(chosen);origins.append(np.broadcast_to(c,(len(chosen),3)))
    if not ids:return votes>0,votes
    ix=np.concatenate(ids);o=np.concatenate(origins)
    dirs=pts[ix]-o[:,:2]
    length=np.hypot(dirs[:,0],dirs[:,1])
    dz=alt[ix]-o[:,2]
    good=(length>res)&np.isfinite(length)&np.isfinite(dz)
    dirs=dirs[good];o=o[good];dz=dz[good]
    steps=np.maximum((length[good]/(res*.75)).astype(np.int64),1)
    lo=floor_z+torso_low_m*u;hi=floor_z+torso_high_m*u
    start=np.ones(len(steps),dtype=np.int64);stop=steps-1
    # Clip only portions demonstrably outside the volume. Retain two boundary
    # samples on either side to avoid changing floating-point edge decisions.
    for origin,delta,low,high in ((o[:,0],dirs[:,0],qlo[0],qlo[0]+w*res),
                                  (o[:,1],dirs[:,1],qlo[1],qlo[1]+h*res),
                                  (o[:,2],dz,lo,hi)):
        fixed=delta==0
        stop[fixed&((origin<low)|(origin>high))]=0
        den=np.where(fixed,1.,delta)
        left=(low-origin)/den;right=(high-origin)/den
        enter=np.floor(np.clip(np.minimum(left,right),0,1)*steps).astype(np.int64)-2
        leave=np.ceil(np.clip(np.maximum(left,right),0,1)*steps).astype(np.int64)+3
        start=np.maximum(start,np.where(fixed,1,enter))
        stop=np.minimum(stop,np.where(fixed,steps,leave))
    length=np.maximum(0,stop-start)
    total=np.cumsum(length)
    if not len(total):return votes>0,votes
    # Flatten the ragged, valid samples in compact blocks; no change to cell math.
    begin=total-length
    for offset in range(0,int(total[-1]),180000):
        at=np.arange(offset,min(offset+180000,int(total[-1])),dtype=np.int64)
        r=np.searchsorted(total,at,side='right')
        frac=(start[r]+at-begin[r])/steps[r]
        xy1=o[r,:2]+dirs[r]*frac[:,None]
        height=o[r,2]+dz[r]*frac
        ij=np.floor((xy1-qlo)/res).astype(np.int64)
        x,y=ij.T
        good=(height>=lo)&(height<=hi)&(x>=0)&(x<w)&(y>=0)&(y<h)
        np.add.at(votes,(y[good],x[good]),1)
    return votes>0,votes

def install():
    from agents.navigator import OccupancyGrid
    OccupancyGrid._raycast_free_cells=staticmethod(sparse_votes)
