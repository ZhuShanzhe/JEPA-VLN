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

    def observe(self, depth, pose, *, pitch_deg=0., step=None):
        step = self.last_step+1 if step is None else int(step)
        if step <= self.last_step or depth is None:
            return False
        d = np.asarray(depth).squeeze()
        if d.shape!=(192,192) or not np.isfinite(pose).all() or not np.isfinite(pitch_deg) or abs(pitch_deg)>90:
            raise ValueError("low geometry needs registered 192-square 90-degree axial depth and calibrated metric pose")
        x,z,yaw = pose
        cs,sn = math.cos(yaw),math.sin(yaw)
        pitch = math.radians(pitch_deg)
        cp,sp = math.cos(pitch),math.sin(pitch)
        ix,iz = GX+int(lattice(x,CELL)),GZ+int(lattice(z,CELL))
        dx,dz = ix*CELL-x,iz*CELL-z
        right,forward = cs*dx+sn*dz,-sn*dx+cs*dz
        bands = np.zeros(len(ix),np.uint8)
        for bit,h in ((1,.15),(2,.40)):
            up = h-1.31
            axial = cp*forward + sp*up
            camera_up = cp*up - sp*forward
            u = np.floor(96+96*right/np.maximum(.001,axial)).astype(int)
            v = np.floor(96-96*camera_up/np.maximum(.001,axial)).astype(int)
            inside = (u>=0)&(u<192)&(v>=0)&(v<192)&(axial>.10)
            sampled = d[v.clip(0,191),u.clip(0,191)]
            # A surface before the sample is an occluder: space behind it stays unknown.
            free = inside&np.isfinite(sampled)&(sampled > axial+.055)&(sampled<15.)
            bands[free] |= bit
        # Actual surface endpoints at other low heights, including narrow table legs.
        vv,uu = np.mgrid[1:192:2,1:192:2]
        obs = d[vv,uu]
        camera_y = (96.-vv-.5)*obs/96.
        up = cp*camera_y+sp*obs
        fw = cp*obs-sp*camera_y
        lateral = (uu+.5-96.)*obs/96.
        valid = np.isfinite(obs)&(obs>.06)&(obs<5.)&(up+1.31>=.075)&(up+1.31<=.52)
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
