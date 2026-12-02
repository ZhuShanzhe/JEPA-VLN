"""Render split-isolated rooms containing low-texture planar instances."""
import math
import numpy as np
import cv2


SIZE = 256
FOCAL = (SIZE/2)/math.tan(math.radians(41))
P = 185
WALL_W, WALL_H = 8., 3.
Y, X = np.mgrid[:SIZE,:SIZE].astype(np.float32)
U, V = (X+.5-SIZE/2)/FOCAL, (SIZE/2-Y-.5)/FOCAL
SPLITS = {"train": range(0,48), "val": range(48,60), "test": range(60,76)}
CLASSES = ("door", "cabinet_door", "access_panel")


def scene(index):
    rng = np.random.default_rng(91007+index)
    bg = np.zeros((int(WALL_H*P),int(WALL_W*P),3),np.uint8)
    base = rng.integers(85,226,3)
    bg[:] = base
    pattern = index % 6
    for x in range(0,bg.shape[1],int(rng.integers(13,38))):
        tone = np.clip(base + rng.integers(-26,27,3),0,255).astype(int).tolist()
        cv2.line(bg,(x,0),(x+int(rng.integers(-6,7)),bg.shape[0]-1),tone,1+pattern%3)
    for _ in range(18):
        x,y=rng.integers([0,0],[bg.shape[1]-90,bg.shape[0]-40])
        w,h=rng.integers([8,10],[91,95])
        color=rng.integers(60,230,3).astype(int).tolist()
        cv2.rectangle(bg,(x,y),(min(x+w,bg.shape[1]-1),min(y+h,bg.shape[0]-1)),color,-1)
    cv2.line(bg,(0,bg.shape[0]-12),(bg.shape[1]-1,bg.shape[0]-12),np.clip(base-35,0,255).astype(int).tolist(),8)
    mask=np.zeros(bg.shape[:2],np.uint8)
    kind=index%3
    style=rng.integers(160,249,3)
    if index%2==0:
        style[:]=rng.integers(199,250)
    form=[]
    for ident,cx in enumerate(np.array([-2.25,0.,2.25])+rng.uniform(-.18,.18,3),1):
        width=float(rng.uniform(.76,1.14) if kind==0 else rng.uniform(.56,1.05))
        height=float(rng.uniform(1.85,2.26) if kind==0 else rng.uniform(.7,1.39))
        base_y=float(.055 if kind==0 else (.70 if kind==1 else 1.03))
        box=((cx-width/2+4)*P,(3-base_y-height)*P,(cx+width/2+4)*P,(3-base_y)*P)
        l,t,r,b=tuple(map(round,box))
        color=np.clip(style+rng.integers(-8,9,3),0,255)
        cv2.rectangle(bg,(l-7,t-8),(r+7,b+5),np.clip(color-22,0,255).astype(int).tolist(), -1)
        cv2.rectangle(bg,(l,t),(r,b),color.astype(int).tolist(), -1)
        shade=float(rng.uniform(-54.,54.))
        xv = np.linspace(-.5,.5,r-l+1)[None,:,None]
        yv = np.linspace(-.5,.5,b-t+1)[:,None,None]
        shaded=np.clip(color+shade*xv+shade*.6*yv,0,255).astype(np.uint8)
        bg[t:b+1,l:r+1]=shaded
        edge=np.clip(color-39,0,255).astype(int).tolist()
        if index%5!=0:
            cv2.rectangle(bg,(l+9,t+9),(r-9,b-9),edge,2)
        if index%3==0:
            cv2.line(bg,(l+8,(b+t)//2),(r-8,(b+t)//2),edge,2)
        ox=l+14 if (ident+index)%3==0 else r-14
        oy=round(t+.57*(b-t))
        cv2.circle(bg,(ox,oy),3+index%5,rng.integers(38,125,3).astype(int).tolist(),-1)
        mask[t:b+1,l:r+1]=ident
        form.append((cx,base_y+height/2,width,height))
    floor=np.zeros((360,720,3),np.uint8)
    for y in range(0,360,18):
        wood=np.array([124,92,63])+rng.integers(-30,45,3)
        floor[y:y+17]=np.clip(wood,0,255)
    return dict(wall=bg,mask=mask,floor=floor,doors=form,category=CLASSES[kind],lighting=float(rng.uniform(.73,1.15)), index=index)


def yaw_to(x,z,tx,wall_z=4.):
    return math.atan2(-(tx-x),wall_z-z)


def render(room,x,z,yaw,height,pitch=0.,light=1.):
    sy,cy=math.sin(yaw),math.cos(yaw)
    sp,cp=math.sin(pitch),math.cos(pitch)
    rx=cy*U-sy*(cp-sp*V)
    rz=sy*U+cy*(cp-sp*V)
    ry=sp+cp*V
    with np.errstate(divide="ignore",invalid="ignore"):
        wall=np.where(rz>1e-4,(4-z)/rz,np.inf)
        floor=np.where(ry<-1e-4,-height/ry,np.inf)
        ceil=np.where(ry>1e-4,(3-height)/ry,np.inf)
        side=np.where(np.abs(rx)>1e-4,(np.where(rx>0,4.,-4.)-x)/rx,np.inf)
    hits=np.stack([wall,floor,ceil,side])
    surface=hits.argmin(axis=0)
    dist=hits.min(axis=0)
    px=x+dist*rx
    py=height+dist*ry
    pz=z+dist*rz
    wi=np.clip(((px+4)*P).astype(int),0,room["wall"].shape[1]-1)
    wj=np.clip(((3-py)*P).astype(int),0,room["wall"].shape[0]-1)
    img=room["wall"][wj,wi].copy()
    floor_hit=surface==1
    img[floor_hit]=room["floor"][(pz[floor_hit]*51).astype(int)%360,(px[floor_hit]*93).astype(int)%720]
    img[surface==2]=[198,199,194]
    img[surface==3]=[150,152,158]
    sem=np.where(surface==0,room["mask"][wj,wi],0)
    light_field=room["lighting"]*light*(1.+.10*U+.06*V)
    img=np.clip(img.astype(np.float32)*light_field[...,None],0,255).astype(np.uint8)
    return img,sem,dist.astype(np.float32)


def box_of(sem,ident):
    yy,xx=np.nonzero(sem==ident)
    if len(xx)<32:
        return None
    return np.array([xx.min(),yy.min(),xx.max()+1,yy.max()+1])


def crop_pair(rgb,box):
    l,t,r,b=box
    w,h=r-l,b-t
    out=[]
    for f in (.15,.80):
        x,y=max(0,math.floor(l-f*w)),max(0,math.floor(t-f*h))
        z,v=min(rgb.shape[1],math.ceil(r+f*w)),min(rgb.shape[0],math.ceil(b+f*h))
        out.append((rgb[y:v,x:z].copy(),(l-x,t-y,r-x,b-y)))
    return out[0][0],out[1][0],out[1][1]
