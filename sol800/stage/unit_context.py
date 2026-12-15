"""Use an earlier RGB-D observation when a detection is cut off by the image edge."""
import math
import numpy as np
from metric_instance_geometry import camera_coordinates, camera_matrix


def wide_view(frames, anchor, box, now):
    if anchor is None or box is None:
        return None
    src = frames.get(anchor.source_step)
    current = frames.get(now)
    if src is None or current is None or src.component != anchor.component or current.component != anchor.component:
        return None
    h,w = src.bundle.rgb.shape[:2]
    rect = np.asarray(box,dtype=float)
    if rect.shape != (4,) or not np.isfinite(rect).all():
        return None
    x0,y0,x1,y1 = rect
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        return None
    if min(x0,y0,w-x1,h-y1) > 2:
        return None
    point = anchor.point
    base = max(np.linalg.norm(point - f.pose[:3,3]) for f in (src,current))
    best = None
    for step,frame in frames.items():
        if step >= anchor.source_step or step < now-24 or frame.component != anchor.component:
            continue
        dist = np.linalg.norm(point - frame.pose[:3,3])
        if not base + .20 <= dist <= 4.0:
            continue
        ray = camera_coordinates(frame.pose,point)
        if not np.isfinite(ray).all() or ray[2] < .3:
            continue
        bundle = frame.bundle
        K = camera_matrix(bundle.hfov)
        x,y = ((K@ray)[:2]/ray[2]).astype(int)
        margin = min(x,y,w-1-x,h-1-y)
        if margin < 22 or np.array_equal(bundle.rgb,src.bundle.rgb) or np.array_equal(bundle.rgb,current.bundle.rgb):
            continue
        depth = bundle.metric_depth()[y-10:y+11,x-10:x+11]
        agree = np.isfinite(depth) & (abs(depth-ray[2]) < .10+.06*ray[2])
        # Require local depth agreement both near the center and over the region.
        support = int(agree.sum())
        if support < 45 or agree[7:14,7:14].sum() < 9:
            continue
        # Visible margin around the anchor in metres, discounted for partial occlusion.
        quality = min(2.,margin*ray[2]/K[0,0]) * math.sqrt(support/agree.size)
        if best is not None and quality <= best['quality']:
            continue
        radius = int(np.clip(.55*K[0,0]/ray[2],48,120))
        best = dict(quality=float(quality),step=int(step),distance=round(float(dist),3),
                    support=support,center=[int(x),int(y)],rgb=bundle.rgb,
                    crop=bundle.rgb[max(0,y-radius):y+radius,max(0,x-radius):x+radius])
    return best


def packet(agent,obs,cid,images,original):
    from panel_evidence import combined_views
    frames = getattr(getattr(agent,'_metric_instance_camera',None),'frames',{})
    anchor = getattr(agent,'_metric_instance_anchors',{}).get(cid)
    fields = getattr(agent,'_metric_instance_inputs',{}).get(cid)
    if not fields or anchor is None or len(images) not in (3,4):
        return original,images,None
    view = wide_view(frames,anchor,fields[2],int(obs.step_count))
    if view is None:
        return original,images,None
    vlm = agent.vlm
    wider = [('independent_view',vlm.encode_rgb(view['rgb'])),('independent_region',vlm.encode_rgb(view['crop']))]
    if len(images)==4:
        pairs = combined_views(vlm,list(images)+wider)
        if len(pairs)!=3:
            return original,images,None
        layout = ('Each panel shows a full view on the left and a detail on the right. '
                  'Panel 1 shows the selected region, panel 2 the current scene and panel 3 the earlier wide view. ')
    else:
        pairs = list(images)+wider[:1]
        if len(vlm._image_parts(pairs))!=4:
            return original,images,None
        layout = 'The images show the reference, its crop, the present view and a wider view from before approach. '
    add = (' The initial selection is clipped at the image edge. '+layout+
           'Use the earlier view to check the entire surrounding structure. The projected region is approximate. '
           'Follow joins, repeated neighboring units and visible boundaries across views. '
           'State which physical assembly owns the selected surface and test the strongest alternative. '
           'If the outer outline belongs to a larger unit, identify that unit separately from the surface. '
           'Do not infer a distinct object from the border of a larger assembly. '
           'If either identity or the level of the physical unit remains ambiguous, withhold. '
           'Include booleans same_instance and owner_resolved, and the short string owner_evidence '
           'describing what the wider view adds. Use no more than one short phrase per text field.')
    meta={k:v for k,v in view.items() if k not in ('rgb','crop')}
    return original+add,pairs,meta


def verify(data,meta,decision):
    if meta is None or decision!='confirmed':
        return decision
    if not isinstance(data,dict) or data.get('same_instance') is not True or data.get('owner_resolved') is not True:
        return 'uncertain'
    note=data.get('owner_evidence')
    return decision if isinstance(note,str) and note.strip().lower() not in ('','none','unknown','unclear') else 'uncertain'
