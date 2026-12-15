"""Metric, sparse below-knee evidence for the current floor. Inputs are axial depth in metres."""
import math
import numpy as np


CELL = .10
OFF = np.arange(-36, 37)
GX, GZ = (v.ravel() for v in np.meshgrid(OFF, OFF))
SWEEP = np.array([(lateral, forward) for forward in (.125,.25,.35) for lateral in (-.15,0.,.15)])


def lattice(value,unit):
    # Rigid transforms may differ by <1e-7m. Use a consistent half-cell convention.
    return np.floor(np.asarray(value)/unit+.500001).astype(np.int64)


class LowMap:
    """A cell needs two independently rendered height rays; blocked cells override free evidence."""
    def __init__(self):
        self.cells = {}
        self.tries = set()
        self.last_step = -1

    def observe(self, depth, pose, *, pitch_deg=0., step=None, calibration=None):
        step = self.last_step+1 if step is None else int(step)
        if step <= self.last_step or depth is None:
            return False
        d = np.asarray(depth).squeeze()
        if calibration is None and d.shape!=(192,192):
            raise ValueError("low geometry needs registered 192-square 90-degree axial depth and calibrated metric pose")
        camera_height, hfov, depth_max = calibration or (1.31, 90., 15.)
        if (d.ndim!=2 or not np.isfinite(pose).all() or not np.isfinite(pitch_deg) or abs(pitch_deg)>90
                or not np.isfinite([camera_height, hfov, depth_max]).all()
                or camera_height<=0 or not 0<hfov<180 or depth_max<=.1):
            raise ValueError("low geometry needs a calibrated metric pose, depth and camera")
        height,width=d.shape
        cx,cy=width/2.,height/2.
        focal=96. if calibration is None else cx/math.tan(math.radians(hfov)/2.)
        x,z,yaw = pose
        cs,sn = math.cos(yaw),math.sin(yaw)
        pitch = math.radians(pitch_deg)
        cp,sp = math.cos(pitch),math.sin(pitch)
        ix,iz = GX+int(lattice(x,CELL)),GZ+int(lattice(z,CELL))
        dx,dz = ix*CELL-x,iz*CELL-z
        right,forward = cs*dx+sn*dz,-sn*dx+cs*dz
        bands = np.zeros(len(ix),np.uint8)
        for bit,h in ((1,.15),(2,.40)):
            up = h-camera_height
            axial = cp*forward + sp*up
            camera_up = cp*up - sp*forward
            u = np.floor(cx+focal*right/np.maximum(.001,axial)).astype(int)
            v = np.floor(cy-focal*camera_up/np.maximum(.001,axial)).astype(int)
            inside = (u>=0)&(u<width)&(v>=0)&(v<height)&(axial>.10)
            sampled = d[v.clip(0,height-1),u.clip(0,width-1)]
            # A surface before the sample is an occluder: space behind it stays unknown.
            free = inside&np.isfinite(sampled)&(sampled > axial+.055)&(sampled<depth_max)
            bands[free] |= bit
        # Actual surface endpoints at other low heights, including narrow table legs.
        stride=max(2,min(height,width)//96)
        vv,uu = np.mgrid[stride//2:height:stride,stride//2:width:stride]
        obs = d[vv,uu]
        camera_y = (cy-vv-.5)*obs/focal
        up = cp*camera_y+sp*obs
        fw = cp*obs-sp*camera_y
        lateral = (uu+.5-cx)*obs/focal
        valid = np.isfinite(obs)&(obs>.06)&(obs<min(5.,depth_max))&(up+camera_height>=.075)&(up+camera_height<=.52)
        ox = lattice(x+cs*lateral[valid]-sn*fw[valid],CELL)
        oz = lattice(z+sn*lateral[valid]+cs*fw[valid],CELL)
        hits = set(zip(ox.tolist(),oz.tolist()))
        for kx,kz,flags in zip(ix[bands>0].tolist(),iz[bands>0].tolist(),bands[bands>0].tolist()):
            key = kx,kz
            if key in hits:
                continue
            old = self.cells.get(key,0)
            # Two later frames fully clearing a formerly occupied column displace old evidence.
            self.cells[key] = ((5 if old==4 else 3) if flags==3 else old) if old>=4 else (flags|old)
        for key in hits:
            self.cells[key] = 4
        self.last_step = step
        return True

    def query(self, x, z):
        x,z=np.broadcast_arrays(x,z)
        raw=np.zeros(x.shape,np.uint8)
        valid=np.isfinite(x)&np.isfinite(z)
        ix=lattice(x[valid],CELL).tolist()
        iz=lattice(z[valid],CELL).tolist()
        raw[valid]=[self.cells.get(pair,0) for pair in zip(ix,iz)]
        return np.where(raw>=4,2,np.where(raw==3,1,0)).astype(np.uint8)

    def sweep(self,x,z,yaw):
        cs,sn=math.cos(yaw),math.sin(yaw)
        lateral,fw=SWEEP.T
        values=self.query(x+cs*lateral-sn*fw,z+sn*lateral+cs*fw)
        state="blocked" if 2 in values else "clear" if np.all(values==1) else "unknown"
        key=(int(lattice(x-.25*sn,.20)),int(lattice(z+.25*cs,.20)),int(lattice(yaw,math.pi/6))%12)
        return dict(state=state,coverage=float(np.mean(values==1)),key=key)

    def attempted(self,key):
        return key in self.tries

    def mark_attempt(self,key):
        self.tries.add(key)
