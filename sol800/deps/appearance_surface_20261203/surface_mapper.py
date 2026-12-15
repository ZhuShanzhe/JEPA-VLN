"""Transfer the exact SAM pixels attached to native pick_segment; leave the mapper unchanged on disk."""
import base64
import hashlib
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import patch
import zlib

import numpy as np


def extent(mask):
    y,x=np.nonzero(mask)
    return None if not len(x) else [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]


def bind_rows(server, fid, response):
    cache=server._som_cache.get(fid,{})
    segments={m['mask_id']:m for m in cache.get('masks',[])}
    # Leave headroom in the native 1 MiB JSON header when multiple masks are selected.
    remaining=700_000
    for row in response.get('candidates',[]):
        cid=row.get('candidate_id');mid=row.get('mask_id')
        cand=server._ground_candidates.get(cid,{})
        seg=segments.get(mid,{})
        if cand.get('frame_id')!=fid or row.get('frame_id')!=fid or 'mask' not in seg or 'mask' not in cand:
            continue
        m=np.asarray(seg['mask'],bool)
        if m.ndim!=2 or tuple(m.shape)!=tuple(cache.get('shape',())) or not np.array_equal(m,cand['mask']):
            continue
        box=extent(m)
        if box is None or not all(np.array_equal(box,b) for b in (seg.get('bbox'),row.get('bbox'),cand.get('bbox'))):
            continue
        packed=np.packbits(m).tobytes()
        encoded=base64.b64encode(zlib.compress(packed)).decode('ascii')
        if len(encoded)>remaining:continue
        remaining-=len(encoded)
        row['surface_pixels']=dict(frame=fid,mask_id=mid,candidate=cid,shape=list(m.shape),bbox=box,
            digest=hashlib.sha256(packed).hexdigest(),data=encoded)


def unpack(row):
    sig=row.get('surface_pixels',{})
    if (sig.get('frame')!=row.get('frame_id') or sig.get('mask_id')!=row.get('mask_id') or
            sig.get('candidate')!=row.get('candidate_id') or not np.array_equal(sig.get('bbox'),row.get('bbox'))):
        return None
    shape=sig.get('shape',())
    if len(shape)!=2 or not all(type(s) is int and 0<s<=4096 for s in shape):return None
    size=shape[0]*shape[1]
    try:
        unz=zlib.decompressobj()
        bits=unz.decompress(base64.b64decode(sig['data'],validate=True),(size+7)//8+1)
        if not unz.eof or len(bits)!=(size+7)//8 or hashlib.sha256(bits).hexdigest()!=sig['digest']:return None
        m=np.unpackbits(np.frombuffer(bits,np.uint8),count=size).reshape(shape).astype(bool)
        if np.array_equal(extent(m),row.get('bbox')):return m
    except (TypeError,KeyError,ValueError,zlib.error):
        pass
    return None


def install(server_type):
    native=server_type.pick_segment
    def pick(server,fid,ids):
        result=native(server,fid,ids)
        bind_rows(server,int(fid),result)
        return result
    server_type.pick_segment=pick


def enable_surface_sidecar(runtime):
    original=runtime.launch_sidecar
    entry=str(Path(__file__).resolve())
    harness=str(runtime.RT/'harness/start_mapping.py')
    def launch(folder):
        native_popen=subprocess.Popen
        def augmented(args,*opts,**kw):
            if isinstance(args,(list,tuple)) and harness in args and list(args[-2:])==['--port',str(runtime.PORT)]:
                args=list(args)
                args.insert(args.index(harness),entry)
            return native_popen(args,*opts,**kw)
        with patch.object(subprocess,'Popen',augmented):
            return original(folder)
    runtime.launch_sidecar=launch


if __name__=='__main__':
    from mapping.server import MappingServer
    install(MappingServer)
    sys.argv=sys.argv[1:]
    runpy.run_path(sys.argv[0],run_name='__main__')
