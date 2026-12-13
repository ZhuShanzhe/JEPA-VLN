"""Only supply additional real mask proposals to the native RGB-D pipeline."""
from hashlib import sha256
import numpy as np
import cv2

def point_ok(reply):
    if not isinstance(reply,dict) or not all(reply.get(k) is True for k in
            ('same_object','diagnostic','no_suitable_mask')):
        return False
    xy=reply.get('xy')
    return (isinstance(xy,list) and len(xy)==2 and all(type(x) in (int,float) and 0<=x<1000 for x in xy))

def propose(ask,goal,ref,raw,overlay,clue,xy):
    prompt=(f'Task: {goal}. The earlier unresolved clue is near {xy} on the reference (0–1000), '
            f'described as {clue}. The second image is the current, uncoloured view. The third is its automatic '
            'segmentation. Only if the same object is clearly identifiable in the CURRENT image, and no numbered '
            'mask isolates its diagnostic part, locate a pixel well inside that physical part in the second image. '
            'Avoid background, neighbouring objects and supports. Do not guess. '
            'Return JSON {"same_object":boolean,"diagnostic":boolean,"no_suitable_mask":boolean,'
            '"xy":[x,y] on 0–1000 or null,"reason":"brief"}.')
    return ask('relook_point_proposal',prompt,[('original',ref),('actual',raw),('automatic',overlay)])

def validate(ask,goal,ref,raw,isolated):
    prompt=(f'Task: {goal}. In the third image only the proposed physical surface remains. '
          'Judge independently whether it is a diagnostic part of the same requested object in the first and '
          'second images. Reject a nearby support, shadow, reflection, unrelated surface or uncertain identity. '
          'Return JSON {"same_object":boolean,"diagnostic":boolean,"reason":"short"}.')
    reply=ask('relook_point_ownership',prompt,[('reference',ref),('actual',raw),('selected',isolated)])
    return isinstance(reply,dict) and reply.get('same_object') is True and reply.get('diagnostic') is True

def refine(sam,image,xy,existing):
    h,w=image.shape[:2]
    x,y=[float(a)*b/1000 for a,b in zip(xy,(w,h))]
    hit=sam.segment_at_point(image,(x,y))
    if not hit:return None,'no_segment'
    m=np.asarray(hit['mask'],bool)
    if m.shape!=(h,w) or not m[int(y),int(x)]:return None,'missed_point'
    for row in existing:
        other=row['mask']
        if np.count_nonzero(m&other)>=.9*np.count_nonzero(m|other):
            return None,'already_automatic'
    return hit,'ok'

def isolated(image,mask):
    out=image.copy()
    out[~mask]=127
    ok,jpg=cv2.imencode('.jpg',cv2.cvtColor(out,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,95])
    if not ok:raise ValueError('encode')
    return jpg.tobytes()

def install_points(cls):
    normal=cls.handle_message
    def dispatch(server,header,payload):
        if header.get('cmd')!='review_point':return normal(server,header,payload)
        def decline(reason):return dict(ok=True,found=False,reason=reason),b''
        fid=int(header['frame_id'])
        with server.data_lock:
            meta,raw=server.get_frame_image(fid)
            if not meta.get('found') or sha256(raw).hexdigest()!=header['rgb_hash']:return decline('wrong_rgb')
            cache=server._som_cache.get(fid)
            if cache is None:return decline('cache_expired')
            from mapping.sam_backend import render_som_overlay
            image,_,_=server._frame_rgb(fid)
            masks=cache['masks']
            if sha256(render_som_overlay(image,masks)).hexdigest()!=header['overlay_hash']:return decline('stale_overlay')
            if header.get('commit'):
                pair=getattr(server,'_pending_point',None)
                if not pair or pair[0] is not cache or pair[1]!=header['commit']:return decline('expired_proposal')
                server._pending_point=None
                hit=pair[2]
                mid=max((int(r['mask_id']) for r in masks),default=0)+1
                cache['masks']=[*masks,dict(hit,mask_id=mid)]
                return dict(ok=True,found=True,mask_id=mid),b''
            if not point_ok(header['proposal']):return decline('invalid_pointer')
            hit,reason=refine(server.sam,image,header['proposal']['xy'],masks)
            if hit is None:return decline(reason)
            cut=isolated(image,hit['mask'])
            token=sha256(cut+raw+np.packbits(hit['mask']).tobytes()).hexdigest()
            server._pending_point=(cache,token,hit)
            details={}
            if header.get("companion_ids"):
                w=image.shape[1];h=image.shape[0]
                other=[r['mask'] for r in masks if r['mask_id'] in header['companion_ids']]
                if len(other)!=len(header['companion_ids']):return decline('missing_selected_mask')
                check=np.asarray(hit['mask'],bool)
                overlap=max(np.count_nonzero(check & q)/max(1,min(np.count_nonzero(q),np.count_nonzero(check))) for q in other)
                details['overlap']=float(overlap)
                details['companion_bounds']=[float(a*1000/b) for a,b in zip(hit['bbox'],(w,h,w,h))]
            return dict(ok=True,found=True,token=token,area=float(hit['area_frac']),**details),cut
    cls.handle_message=dispatch
