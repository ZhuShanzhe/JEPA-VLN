"""Test the observed image motion against an actually executed MOST camera yaw."""
import math
import cv2
import numpy as np


def _texture_warp(previous, current, action):
    gray = [cv2.cvtColor(cv2.resize(v[:,:,:3],(480,480),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY)
            for v in (previous,current)]
    f=240/math.tan(math.radians(60))
    K=np.array([[f,0,239.5],[0,f,239.5],[0,0,1]])
    pitch=math.radians(15)
    axis=np.array([0.,math.cos(pitch),math.sin(pitch)])
    observed=gray[1].astype(float)
    measurements=[]
    for yaw in (30 if action==2 else -30,0,-30 if action==2 else 30):
        H=K@cv2.Rodrigues(axis*math.radians(yaw))[0]@np.linalg.inv(K)
        warped=cv2.warpPerspective(gray[0],H,(480,480)).astype(float)
        valid=cv2.warpPerspective(np.full((480,480),255,np.uint8),H,(480,480))==255
        cells=[]
        for y in range(24,432,36):
            for x in range(24,432,36):
                block=np.s_[y:y+34,x:x+34]
                a,b=warped[block],observed[block]
                if not valid[block].all() or min(a.std(),b.std())<5:continue
                corr=float(np.mean((a-a.mean())*(b-b.mean()))/(a.std()*b.std()))
                cells.append((x,y,corr,float(np.mean(abs(a-b)))))
        good=[c for c in cells if c[2]>.91 and c[3]<8]
        area=0.
        if len(good)>=3:
            area=cv2.contourArea(cv2.convexHull(np.float32([c[:2] for c in good])))/(480**2)
        measurements.append((len(good),len(cells),area))
    support,eligible,area=measurements[0]
    other=max(n for n,_,_ in measurements[1:])
    ok=support>=5 and support>=.6*eligible and support>=4*max(1,other) and area>=.025
    return dict(ok=bool(ok),reason="verified_texture_warp" if ok else "insufficient_rotation_evidence",
                agreeing_tiles=support,textured_tiles=eligible,other_yaw_tiles=other,tile_hull_fraction=round(area,4))


def verify_yaw(previous_raw_rgb, current_raw_rgb, actual_action):
    if actual_action not in (2, 3):
        return {"ok":False, "reason":"not_a_turn"}
    frames = [np.asarray(v) for v in (previous_raw_rgb, current_raw_rgb)]
    if any(v.shape[:2] != (1280,1280) or v.ndim != 3 or v.shape[2] not in (3,4)
           or v.dtype != np.uint8 for v in frames):
        return {"ok":False, "reason":"unsupported_native_camera"}
    side = 480
    dense=_texture_warp(*frames,actual_action)
    if dense["ok"]:return dense
    detector = cv2.SIFT_create(nfeatures=1000)
    pairs = []
    for frame in frames:
        image = cv2.resize(frame[:,:,:3],(side,side),interpolation=cv2.INTER_AREA)
        points,desc = detector.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),None)
        if desc is None or len(points)<24:
            return {"ok":False,"reason":"insufficient_texture"}
        pairs.append((np.array([p.pt for p in points]),desc))
    matcher = cv2.BFMatcher()
    a,b = pairs
    def good(first, second):
        return {m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(first,second,k=2)
                if m.distance < .76*n.distance}
    forward,backward = good(a[1],b[1]),good(b[1],a[1])
    matched = [(i,j) for i,j in forward.items() if backward.get(j)==i]
    if len(matched)<18:
        return {"ok":False,"reason":"few_mutual_matches","matches":len(matched)}
    ii,jj = np.array(matched).T
    xy,observed = a[0][ii],b[0][jj]
    center=(side-1)*.5
    focal=.5*side/math.tan(math.radians(60))
    rays=np.column_stack(((xy-center)/focal,np.ones(len(xy))))
    pitch=math.radians(15)
    axis=np.array([0.,math.cos(pitch),math.sin(pitch)])
    delta=math.radians(30 if actual_action==2 else -30)
    def residual(angle):
        rot=cv2.Rodrigues(angle*axis)[0]
        target=rays@rot.T
        uv=target[:,:2]/np.maximum(target[:,2:],.001)*focal+center
        return np.linalg.norm(uv-observed,axis=1)
    err=residual(delta)
    agree=err<3.5
    n=int(np.count_nonzero(agree))
    alternative=max(int(np.sum(residual(angle)<3.5)) for angle in (0.,-delta))
    def coverage(points):
        if len(points)<3:return 0.
        hull=cv2.convexHull(points.astype(np.float32))
        return cv2.contourArea(hull)/(side*side)
    cover=min(coverage(xy[agree]),coverage(observed[agree]))
    accepted=n>=18 and n>=.65*len(xy) and cover>=.05 and alternative<n/3
    return dict(ok=bool(accepted),reason="observed_yaw" if accepted else "rotation_not_supported",
                matches=len(xy),supported=n,alternative_supported=alternative,
                hull_fraction=round(cover,4))
