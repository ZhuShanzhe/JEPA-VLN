"""Inspect a source-bound SAM point proposal and reuse the mapper's numbered menu."""
from hashlib import sha256


def _overlap(a, b):
    import numpy as np

    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 0.


def _supported(mask, xy, box, witnesses):
    import numpy as np

    h, w = mask.shape
    locations = np.floor(np.asarray([xy, *witnesses]) * [w,h] / 1000).astype(int)
    inside = mask[locations[:, 1], locations[:, 0]]
    left, top = np.floor(np.asarray(box[:2])*[w,h]/1000).astype(int)
    right, bottom = np.ceil(np.asarray(box[2:])*[w,h]/1000).astype(int)
    count = int(mask.sum())
    # A support or wall that merely contains the point usually extends far
    # outside the earlier Sol region. Require most pixels in that region and
    # a second independently projected source point on the same mask.
    coverage = float(mask[top:bottom,left:right].sum()/count) if count else 0.
    return bool(inside[0] and inside[1:].any() and coverage >= .5), coverage


def _probe(server, header):
    import numpy as np
    from mapping.sam_backend import render_som_overlay
    from point_bridge import isolated, refine

    def decline(reason):
        return dict(ok=True, found=False, reason=reason), b""

    fid = header.get("frame_id")
    xy = np.asarray(header.get("xy"), dtype=float)
    box = np.asarray(header.get("box"), dtype=float)
    witnesses = np.asarray(header.get("witnesses"), dtype=float)
    if (type(fid) is not int or xy.shape != (2,) or box.shape != (4,) or witnesses.shape != (2,2)
            or not np.isfinite(np.r_[xy, box, witnesses.ravel()]).all()
            or np.any(np.r_[xy,witnesses.ravel()] < 0) or np.any(np.r_[xy,witnesses.ravel()] >= 1000)
            or np.any(box < 0) or np.any(box > 1000) or np.any(box[:2] >= box[2:])
            or np.any(xy < box[:2]) or np.any(xy >= box[2:])):
        return decline("invalid_projection")
    with server.data_lock:
        meta, raw = server.get_frame_image(fid)
        cache = server._som_cache.get(fid)
        if (cache is None or not meta.get("found") or meta.get("frame_id",fid) != fid
                or not raw or sha256(raw).hexdigest() != header.get("rgb_hash")):
            return decline("unbound_rgb_or_menu")
        image,_,_ = server._frame_rgb(fid)
        masks = cache["masks"]
        if sha256(render_som_overlay(image, masks)).hexdigest() != header.get("overlay_hash"):
            return decline("stale_overlay")
        # The native backend and its own point/shape checks are shared with
        # review_point. This command never writes a mask, token or menu.
        hit, reason = refine(server.sam, image, xy, [])
        if hit is None:
            return decline(reason)
        region = np.asarray(hit["mask"], dtype=bool)
        ok, coverage = _supported(region, xy, box, witnesses)
        if not ok:
            return decline("mask_outside_source_region")
        receipt = dict(ok=True, found=True, frame_id=fid, rgb_hash=header["rgb_hash"],
                       overlay_hash=header["overlay_hash"], region_coverage=round(coverage,5))
        # Native refine rejects a mask when IoU >= .90 with any cached mask.
        # Resolve that refusal to an ID only when there is exactly one match.
        matches = [row for row in masks if _overlap(region,np.asarray(row["mask"],bool)) >= .90]
        if len(matches)>1:
            return decline("ambiguous_existing_ids")
        if not matches:
            return decline("no_existing_match")
        row=matches[0]
        original=np.asarray(row["mask"],bool)
        ok, original_coverage = _supported(original,xy,box,witnesses)
        if type(row.get("mask_id")) is not int or not ok:
            return decline("existing_mask_unbound")
        receipt.update(status="existing", mask_id=row["mask_id"],
                       mask_iou=round(_overlap(region,original),6),
                       existing_region_coverage=round(original_coverage,5))
        cut=isolated(image,original)
        return dict(receipt, isolated_hash=sha256(cut).hexdigest()), cut


def install_projected_menu(cls):
    if getattr(cls,"_projected_menu_installed",False):
        return
    native=cls.handle_message

    def dispatch(server, header, payload):
        if header.get("cmd") != "projected_sam_menu":
            return native(server,header,payload)
        import cv2
        try:
            return _probe(server,header)
        except (TypeError, ValueError, IndexError, KeyError, RuntimeError, cv2.error) as error:
            return dict(ok=True, found=False, reason=type(error).__name__), b""

    cls.handle_message=dispatch
    cls._projected_menu_installed=True

