"""The upper model identifies door regions. Native SAM and mapping supply the geometry."""
import cv2
import numpy as np

from door_pair import MAX_DOOR_BOX_AREA,compatible_masks,distinct,reliable_depth


def choose(vlm,obs,rgb,overlay,rows,roi,previous=None,hints=(),*,max_box_area=MAX_DOOR_BOX_AREA,prefer_whole_leaf=False,full_image=False):
    masks=compatible_masks(rows,roi,max_box_area=max_box_area)
    local_ids=set(masks)
    if full_image:
        frame_masks=compatible_masks(rows,[0,0,518,518],max_box_area=max_box_area)
        masks={**frame_masks,**masks}
    image=cv2.resize(rgb,(520,520),interpolation=cv2.INTER_AREA)
    grid=image.copy()
    for i in range(100,1000,100):
        x=round(i*.52)
        cv2.line(grid,(x,0),(x,519),(140,190,190),1)
        cv2.line(grid,(0,x),(519,x),(140,190,190),1)
        cv2.putText(grid,str(i),(x+1,15),0,.33,(255,80,0),1)
        cv2.putText(grid,str(i),(2,x-2),0,.33,(255,80,0),1)
    l,t,r,b=np.asarray(roi,float)*520/518
    cv2.rectangle(grid,(int(l),int(t)),(int(r),int(b)),(255,160,0),2)
    for label,x,y in hints:
        center=(round(x*.52),round(y*.52))
        cv2.circle(grid,center,7,(244,60,220),2)
        cv2.putText(grid,label,(center[0]+8,center[1]),0,.55,(244,60,220),2)
    extent=np.clip([l-55,t-55,r+55,b+55],0,520).astype(int)
    a,c,d,e=extent
    zoom=image[c:e,a:d]
    prompt=(f"Navigation task: {obs.goal_text}\n"
            "The orange box is an ambiguous door detection. Identify up to two physically distinct door leaves near it. "
            "Avoid wall, jamb, doorway void, wardrobe and repeated fragments of the same leaf. "
            "For each door use a candidate SAM ID only if its colored region is that specific leaf. Otherwise set mask_id to null and "
            "give a point inside the visible solid leaf for point-prompt SAM. Always include a seed point if possible. "
            "Point coordinates are normalized x,y 0..1000 in the FULL camera view, with origin at top left. "
            "white=yes only for a clearly white actual door leaf matching the task; use uncertain for exposure, occlusion or partial frame. "
            "Do not assume there must be two visible leaves. Do not act or report. "
            'Return {"doors":[{"mask_id": integer or null,"point":[x,y],"white":"yes|no|uncertain"}]}. '
            f"Allowed SAM IDs and their [x1,y1,x2,y2] in full-image coordinates: "
            f"{[(i,np.round(m['box']).astype(int).tolist()) for i,m in masks.items()]}. "
            f"The detail crop covers {[round(x*1000/520) for x in extent]} in those coordinates.")
    frames=[("current_observation",vlm.encode_rgb(grid)),("sam_numbered_regions",overlay),
            ("current_door_detail",vlm.encode_rgb(zoom))]
    if previous is not None:
        prompt+=(" The fourth image is an earlier view. Compare the leaf and fixed surroundings across camera views when possible. "
                 "Old mask IDs do not carry over to this frame.")
        frames.append(("earlier_door_view",vlm.encode_rgb(previous)))
    if hints:
        prompt+=(f" Pink markers are projected prior map locations {[(k,round(x),round(y)) for k,x,y in hints]}. "
                 "Use them to look for the same doors. If a marker hits a wall, points outside the visible leaf, "
                 "or covers an occluded door, do not label the occluder as the door. A white leaf may look cool or gray in shadow. "
                 "Keep the actual door leaf separate from adjacent jambs or painted walls.")
    if prefer_whole_leaf:
        prompt+=(" This observation was taken from farther away to fit the door. Select the mask for the entire "
                 "visible physical door leaf, including its upper and lower panels. Do not choose a hinge, "
                 "edge, single decorative panel, handle, or another leaf instead. If a full leaf cannot be "
                 "separated, return no door for that location so that a different view can be obtained.")
    if full_image:
        prompt+=(" The orange box and projected markers are suggestions. Inspect the entire current image as well. "
                 "If a clearly visible white door leaf is outside the local box, include it among the two proposals "
                 "with its full-image seed and current mask ID if available. Include at most one such alternative.")
    vlm.set_trace_context(episode=str(obs.episode_id),step=int(obs.step_count),goal_text=obs.goal_text)
    raw=vlm.chat_json(prompt,images=frames,trace_kind="door_instance_split")
    return parse_door_regions(raw,masks,roi,local_ids=local_ids if full_image else None)


def parse_door_regions(reply,masks,roi,*,local_ids=None):
    if not isinstance(reply,dict) or not isinstance(reply.get("doors"),list):
        return []
    result=[]
    roi=np.asarray(roi,float)*1000/518
    limit=np.clip(roi+[-115,-115,115,115],0,1000)
    global_used=False
    for row in reply["doors"][:2]:
        if not isinstance(row,dict) or row.get("white") not in ("yes","no","uncertain"):
            continue
        mid=row.get("mask_id")
        mid=mid if type(mid) is int and mid in masks else None
        try:
            p=np.asarray(row.get("point"),float)
        except (TypeError,ValueError):
            p=np.empty(0)
        valid=p.shape==(2,) and np.isfinite(p).all() and np.all((p>=0)&(p<=1000))
        outside=valid and (np.any(p<limit[:2]) or np.any(p>limit[2:]))
        global_choice=(local_ids is not None and (outside or mid is not None and mid not in local_ids))
        if global_choice and (global_used or not valid or row['white']!='yes'):
            continue
        if not valid or (outside and not global_choice):
            p=masks[mid]["center"] if mid is not None else None
        if p is None or (local_ids is None and any(np.linalg.norm(p-r["seed"])<28 for r in result)):
            continue
        if mid is not None and any(r["mask_id"]==mid for r in result):
            mid=None
        if mid is not None and not np.all((p>=masks[mid]["box"][:2]-12)&(p<=masks[mid]["box"][2:]+12)):
            mid=None
        result.append(dict(mask_id=mid,seed=p,white=row["white"]))
        global_used=global_used or global_choice
    return result


def make_candidates(client,frame_id,choices,*,max_box_area=MAX_DOOR_BOX_AREA,same_region=None):
    candidates=[]
    collapsed=False
    for entry in choices:
        mid=entry["mask_id"]
        seed=entry["seed"]
        for mode in (("mask","seed") if mid is not None else ("seed",)):
            response=(client.pick_segment(frame_id,[mid]) if mode=="mask" else
                      client.prepare_pixels(frame_id,[seed.tolist()],normalized=True))
            rows=response.get("candidates",[])
            if len(rows)!=1:
                continue
            hit=rows[0]
            if hit.get("frame_id")!=frame_id or not hit.get("refined") or not hit.get("candidate_id"):
                continue
            box=np.asarray(hit.get("bbox"),float)*1000/518
            if (box.shape!=(4,) or not np.isfinite(box).all() or np.min(box[2:]-box[:2])<18
                    or not np.all((seed>=box[:2]-14)&(seed<=box[2:]+14))):
                continue
            if max_box_area is not None and np.prod(box[2:]-box[:2])>max_box_area:
                continue
            duplicate=any(same_region(client,frame_id,hit,prev["native"]) if same_region is not None
                          else not distinct(dict(box=box),prev) for prev in candidates)
            if duplicate:
                collapsed=True
                continue
            candidates.append(dict(box=box,white=entry["white"],native=hit))
            break
    if len(candidates)==2:
        return candidates,"ok"
    if collapsed:
        return candidates,"two_regions_resolved_to_same_mask"
    return candidates,"ok" if candidates else "no_refined_native_mask"


def measure(client,candidates,scale):
    ids=[r["native"]["candidate_id"] for r in candidates]
    resolved=client.resolve_candidates(ids) if ids else {}
    result=[]
    for row in candidates:
        obj=row["native"]
        metric=reliable_depth(resolved.get(obj["candidate_id"],{}),scale)
        if metric is not None:
            point,spread,count=metric
            result.append(dict(row,point=point,spread=spread,count=count))
    if len(result)==2 and np.linalg.norm(result[0]["point"]-result[1]["point"])*scale<.32:
        return [],"masked_depths_not_separated"
    return result,"ok" if result else "no_reliable_mask_depth"
