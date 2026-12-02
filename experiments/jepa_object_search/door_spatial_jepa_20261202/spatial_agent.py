"""Optional spatial matcher for the existing white-door re-observation loop."""
import math
import os
from pathlib import Path
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'door_second_view_20261202'))
from run_second_view import SecondViewAgent, branch
from door_perception import measure
from spatial_worker import SpatialProcess


def _revision(client):
    state=client.get_state()
    return tuple(state.get(k) for k in ('num_submaps','num_loop_closures'))


def refresh_views(client, align, scale, frame, rows):
    """Re-resolve the candidate points in the current map coordinate frame."""
    pose=client.get_frame_pose(int(frame))
    if pose is None or np.shape(pose)!=(4,4) or not np.isfinite(pose).all():
        return None
    camera=align@pose[:3,3]*scale
    forward=align@pose[:3,2]
    if np.linalg.norm(forward[:2])<.2 or not np.isfinite(camera).all():
        return None
    heading=math.atan2(forward[1],forward[0])
    good,_=measure(client,rows,scale)
    resolved={row['native']['candidate_id']:row for row in good}
    if len(resolved)!=len(rows):
        return None
    ordered=[resolved[row['native']['candidate_id']] for row in rows]
    boxes=np.asarray([row['native']['bbox'] for row in ordered],np.float32)
    geometry=np.stack([np.r_[camera,heading,align@row['point']*scale,row['spread'],box/518.]
                       for row,box in zip(ordered,boxes)]).astype(np.float32)
    if not np.isfinite(geometry).all():
        return None
    return ordered,boxes,geometry


class SpatialDoorAgent(SecondViewAgent):
    allow_legacy_fallback=True

    def _match_frame(self,obs,old,prior,previous_pose,source,rows,pose,scale,*,identity_only=False):
        def baseline():
            if self.allow_legacy_fallback:
                return super(SpatialDoorAgent,self)._match_frame(
                    obs,old,prior,previous_pose,source,rows,pose,scale,identity_only=identity_only)
            return []
        before=_revision(self.client)
        if (None in before or not math.isfinite(scale) or scale<=0 or self.align_R is None or
                not np.isfinite(self.align_R).all() or not prior or not rows):
            return baseline()
        first=refresh_views(self.client,self.align_R,scale,old.frame,prior)
        current=refresh_views(self.client,self.align_R,scale,source.frame,rows)
        if first is None or current is None:
            self._door_event(obs,'door_spatial_skipped',reason='frame_or_metric_support_unavailable')
            return baseline()
        if before!=_revision(self.client):
            self._door_event(obs,'door_spatial_skipped',reason='map_revision_changed')
            return []
        old_rows,old_boxes,old_geometry=first
        new_rows,new_boxes,new_geometry=current
        try:
            if not hasattr(self,'_spatial_worker'):
                self._spatial_worker=SpatialProcess(HERE/'bounded_shared.pt',os.environ.get('NAV_SPATIAL_DEVICE','cpu'))
            images=[self._encoded(old)]+[self._encoded(source)]*len(rows)
            outputs={}
            for ref,box,geometry in zip(old_rows,old_boxes,old_geometry):
                outputs[ref['native']['candidate_id']]=self._spatial_worker.compare_views(
                    images,np.vstack((box,new_boxes)),np.vstack((geometry,new_geometry)))
        except (OSError, ValueError, RuntimeError, EOFError, cv2.error) as exc:
            self._door_event(obs,'door_spatial_skipped',reason=type(exc).__name__)
            return baseline()
        if before!=_revision(self.client):
            return []
        return self._resolve_spatial(obs,old,old_rows,previous_pose,source,new_rows,pose,scale,outputs,identity_only)

    def _resolve_spatial(self,obs,old,old_rows,previous_pose,source,new_rows,pose,scale,outputs,identity_only):
        # Reuse mutual nomination, color rules and the existing geometric veto.
        self._spatial_outputs=outputs
        try:
            hits=super()._match_frame(obs,old,old_rows,previous_pose,source,new_rows,pose,scale,identity_only=identity_only)
            self._door_event(obs,'door_spatial_matcher_used',nominees=len(hits))
        finally:
            del self._spatial_outputs
        return hits

    def _score(self,old,prior,previous_pose,source,rows,pose):
        outputs=getattr(self,'_spatial_outputs',None)
        if outputs is not None:
            return outputs[prior['native']['candidate_id']]
        return super()._score(old,prior,previous_pose,source,rows,pose)


if __name__=='__main__':
    ordinal,arm,output=sys.argv[1:]
    assert int(ordinal)==32 and arm=='spatial_identity'
    branch.PANEL[32]=11,28,'white_door_spatial_reidentification'
    branch.PersistentRevisitAgent=SpatialDoorAgent
    branch.run(32,'new',Path(output))
