"""Task-conditioned region selection. Box coordinates use native SAM's 0..1000 convention."""
import cv2
import numpy as np


def valid_box(box):
    box=np.asarray(box,dtype=float)
    return box.shape==(4,) and np.isfinite(box).all() and np.all(box[2:]>box[:2])


def select(vlm,obs,rgb,overlay,masks,roi,previous=None,hints=(),**options):
    roi=np.clip(np.asarray(roi,dtype=float),0,518)
    marked=cv2.resize(rgb[...,:3],(518,518),interpolation=cv2.INTER_AREA)
    cv2.rectangle(marked,tuple(roi[:2].astype(int)),tuple(roi[2:].astype(int)),(255,158,0),2)
    table={int(row['mask_id']):np.asarray(row['bbox'],float) for row in masks if valid_box(row.get('bbox'))}
    prompt=(f"Task: {obs.goal_text}. Identify up to two separate candidate physical objects for this task. "
            "Inspect the current RGB and numbered SAM masks. Prioritize the instance in the reference "
            "when shown. The orange rectangle is a location estimate, which can be wrong. "
            "Use stable surroundings and do not select neighboring objects in place of it. "
            "For each plausible object give its current mask_id only when the mask covers that object, "
            "else null. Include a point inside it in FULL image coordinates 0..1000. Set target_match "
            "to yes if the visible object satisfies the requested category and attributes, uncertain "
            "if identity/attributes are unresolved, no if incompatible. If no candidate, return an empty list. "
            'Return {"objects":[{"mask_id":integer or null,"point":[x,y],"target_match":"yes|no|uncertain"}]}. '
            f"Available mask IDs: {list(table)}.")
    images=[('current_observation',vlm.encode_rgb(marked)),('numbered_masks',overlay)]
    if previous is not None:
        images.append(('reference_instance',vlm.encode_rgb(previous)))
    vlm.set_trace_context(episode=str(obs.episode_id),step=int(obs.step_count),goal_text=obs.goal_text)
    raw=vlm.chat_json(prompt,images=images,trace_kind='instance_region_review')
    output=[]
    for r in (raw.get('objects',[]) if isinstance(raw,dict) and isinstance(raw.get('objects'),list) else [])[:2]:
        if not isinstance(r,dict) or r.get('target_match') not in ('yes','uncertain','no'):
            continue
        mid=r.get('mask_id')
        if type(mid) is not int or mid not in table:
            mid=None
        try:
            seed=np.asarray(r.get('point'),float)
        except (ValueError,TypeError):
            seed=np.array([])
        if seed.shape!=(2,) or not np.isfinite(seed).all() or not np.all((0<=seed)&(seed<=1000)):
            if mid is None:
                continue
            seed=(table[mid][:2]+table[mid][2:])/2
        if mid is not None and not np.all((seed>=table[mid][:2]-12)&(seed<=table[mid][2:]+12)):
            mid=None
        # "white" is the legacy identity head's input name for target-attribute agreement.
        output.append(dict(mask_id=mid,seed=seed,white=r['target_match']))
    return output


def mark_source(rgb,box):
    out=cv2.resize(rgb[...,:3],(518,518),interpolation=cv2.INTER_AREA)
    bounds=np.clip(np.rint(box).astype(int),0,517)
    cv2.rectangle(out,tuple(bounds[:2]),tuple(bounds[2:]),(75,230,130),2)
    return out
