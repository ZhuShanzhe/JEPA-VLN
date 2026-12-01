"""Preserve distinct native segmentation requests while their frames enter the map."""
import math


def mask_signature(row):
    box=row.get("bbox") or ()
    center=row.get("centroid") or ()
    area=row.get("area_frac")
    if len(box)!=4 or len(center)!=2 or not isinstance(area,(float,int)) or not 0<area<=1:
        return None
    if not all(math.isfinite(v) for v in (*box,*center)) or box[2]<=box[0] or box[3]<=box[1]:
        return None
    return tuple(box),tuple(center),area


def equivalent_ids(signatures,rows):
    """A regenerated mask is usable only when the previous footprint matches unambiguously."""
    available=[(int(row["mask_id"]),sig) for row in rows if (sig:=mask_signature(row)) is not None]
    result=[]
    for box,center,area in signatures:
        a=(box[2]-box[0])*(box[3]-box[1])
        candidates=[]
        for mid,(other,c,frac) in available:
            inter=(max(0,min(box[2],other[2])-max(box[0],other[0]))*
                   max(0,min(box[3],other[3])-max(box[1],other[1])))
            union=a+(other[2]-other[0])*(other[3]-other[1])-inter
            if inter/union>=.9 and math.dist(center,c)<=12. and abs(frac/area-1.)<=.10:
                candidates.append(mid)
        if len(candidates)!=1 or candidates[0] in result:
            return None
        result.append(candidates[0])
    return result


class PendingPicks:
    max_wait_steps=24
    retry_limit=3
    per_step=4

    def __init__(self):
        self.items={}

    def key(self,frame,mask_ids,query,goal):
        return frame,tuple(sorted(set(mask_ids))),query,goal

    def add(self,frame,request):
        key=self.key(frame,request["mask_ids"],request.get("query"),request.get("goal_index"))
        self.items.setdefault(key,dict(request,attempts=0,refreshed=False))

    def drain(self,step,ready,pick):
        attempts=0
        for key,entry in list(self.items.items()):
            frame=key[0]
            response=None
            if step-entry["step"]>=self.max_wait_steps:
                response={"error":"Source still unavailable. Capture a new observation and select its mask.",
                          "error_code":"PICK_EVIDENCE_TIMEOUT"}
            elif attempts<self.per_step and ready(frame):
                attempts+=1
                try:
                    response=pick(frame,entry)
                except (OSError,RuntimeError,EOFError,TimeoutError):
                    entry["attempts"]+=1
                    if entry["attempts"]>=self.retry_limit:
                        response={"error":"Could not retrieve mapped mask evidence after retries.",
                                  "error_code":"PICK_TRANSPORT_RETRY_EXHAUSTED"}
                if response is not None and response.get("error_code")=="FRAME_NOT_READY":
                    response=None
            if response is not None:
                del self.items[key]
                yield frame,entry,response
