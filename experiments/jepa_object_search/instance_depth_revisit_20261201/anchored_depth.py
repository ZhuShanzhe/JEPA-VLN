"""Estimate an inspection anchor from measured rays linked to an instance registration."""
import numpy as np


def roi_mask(x,y,box):
    l,t,r,b=box
    return (x>=l)&(x<r)&(y>=t)&(y<b)


def reference_support(point,source_box,source_camera,origin,rotation,depth,source_lookup):
    """Recover an off-centre hole using source-box pixels near the registered 3D point."""
    point=np.asarray(point,float)
    box=np.asarray(source_box,float)
    if point.shape!=(3,) or not np.isfinite(point).all() or box.shape!=(4,) or not np.isfinite(box).all():
        return None,"invalid_registration"
    pose=source_camera["c2w"]
    position=(point-pose[:3,3])@pose[:3,:3]
    if position[2]<=.05:
        return None,"registration_behind_source"
    pick=(source_camera["K"]@position)[:2]/position[2]
    if not ((pick>=box[:2]-4).all() and (pick<=box[2:]+4).all()):
        return None,"source_ray_outside_detection"
    target=(point-origin)@rotation
    if not .05<target[2]<10.:
        return None,"registration_outside_range"
    xs,ys=source_lookup.transpose(2,0,1)
    h,w=depth.shape
    # The mask carries the original RGB pixel for each z-buffered depth pixel.
    # Bounding-rectangle pixels can belong to a wall or a different instance.
    rr,cc=np.nonzero(roi_mask(xs,ys,box)&np.isfinite(depth)&(depth>.05)&(depth<10.))
    if not len(rr):
        return None,"no_depth_linked_to_detection"
    scale=max(8.,min(42.,float(np.min(box[2:]-box[:2]))*.55))
    image_near=np.hypot(xs[rr,cc]-pick[0],ys[rr,cc]-pick[1])<=scale
    z=depth[rr,cc]
    xyz=np.column_stack(((cc+.5-w/2)*z/(w/2),(rr+.5-h/2)*z/(h/2),z))
    delta=np.linalg.norm(xyz-target,axis=1)
    near=(image_near & (delta<=min(.30,.12+.06*target[2]))
          & (np.abs(z-target[2])<=min(.22,.09+.05*target[2])))
    ids=np.flatnonzero(near)
    if len(ids)<4:
        return None,"insufficient_instance_neighborhood"
    # Pick a measured ray with independent neighboring support on its surface.
    for i in ids[np.argsort(delta[ids])[:12]]:
        coherent=(np.abs(z[ids]-z[i])<=min(.09,.035+.025*z[i]))&(np.hypot(rr[ids]-rr[i],cc[ids]-cc[i])<=5)
        region=ids[coherent]
        source_pixels=np.column_stack((xs[rr[region],cc[region]],ys[rr[region],cc[region]]))
        if len(np.unique(source_pixels,axis=0))>=4:
            return (xyz[i]*[1,-1,1]).tolist(),"measured_instance_neighborhood"
    return None,"no_coherent_instance_surface"


def box_center_support(depth,box):
    l,t,r,b=map(int,box)
    y,x=(t+b)//2,(l+r)//2
    values=depth[max(0,y-1):y+2,max(0,x-1):x+2]
    return int(np.count_nonzero(np.isfinite(values)&(values>.05)))


def raw_instance_surface(point,box,view,origin,rotation,depth,source_lookup):
    """Recover real in-box samples removed by surface interpolation or z-buffer sparsity."""
    point=np.asarray(point,float)
    box=np.asarray(box,float)
    if point.shape!=(3,) or not np.isfinite(point).all() or box.shape!=(4,) or not np.isfinite(box).all():
        return None,"invalid_registration"
    pose=view["c2w"]
    native=(point-pose[:3,3])@pose[:3,:3]
    if native[2]<=.05:
        return None,"registration_behind_source"
    pick=(view["K"]@native)[:2]/native[2]
    if not ((pick>=box[:2]-4).all() and (pick<=box[2:]+4).all()):
        return None,"raw_source_ray_outside_detection"
    # Use the source box, not the bounding rectangle formed after reprojection.
    grid=view["grid"]
    stride=view["stride"]
    sy,sx=np.indices(grid.shape[:2])*stride
    radius=max(12.,min(48.,float(np.min(box[2:]-box[:2]))*.55))
    selected=roi_mask(sx,sy,box)&(np.hypot(sx-pick[0],sy-pick[1])<=radius)&np.isfinite(grid).all(axis=2)
    world=grid[selected]
    source=np.column_stack((sx[selected],sy[selected]))
    if len(world)<4:
        return None,"insufficient_raw_instance_pixels"
    target=(point-origin)@rotation
    camera=(world-origin)@rotation
    z=camera[:,2]
    delta=np.linalg.norm(camera-target,axis=1)
    good=(z>.05)&(z<10.)&(delta<=min(.32,.15+.07*native[2]))&(np.abs(z-target[2])<=min(.23,.10+.06*native[2]))
    camera,delta,source=camera[good],delta[good],source[good]
    if len(camera)<4:
        return None,"raw_instance_point_disagreement"
    h,w=depth.shape
    z=camera[:,2]
    x=(w/2*(1+camera[:,0]/z)).astype(int)
    y=(h/2*(1+camera[:,1]/z)).astype(int)
    valid=(x>=1)&(x<w-1)&(y>=1)&(y<h-1)
    if not valid.any():
        return None,"raw_instance_outside_level_view"
    x,y,camera,delta,source=x[valid],y[valid],camera[valid],delta[valid],source[valid]
    z=camera[:,2]
    old=depth[y,x]
    measured=roi_mask(source_lookup[y,x,0],source_lookup[y,x,1],box)
    clear=(old<=.05)|(measured&(old>=z-.06-.02*z))|(old>z+.10)
    x,y,camera,delta,source=x[clear],y[clear],camera[clear],delta[clear],source[clear]
    z=camera[:,2]
    for i in np.argsort(delta)[:16]:
        peer=(np.hypot(x-x[i],y-y[i])<=7)&(np.abs(z-z[i])<=min(.12,.045+.035*z[i]))
        region=np.column_stack((x[peer],y[peer]))
        if len(np.unique(region,axis=0))>=4:
            return ((camera[i]*[1,-1,1]).tolist(),region,source[peer],z[peer]),"measured_raw_instance_surface"
    return None,"raw_instance_occluded_or_incoherent"
