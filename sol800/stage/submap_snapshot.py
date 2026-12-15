"""Publish submap ids in the same atomic snapshot as the original point clouds."""
from threading import RLock


def install_submap_snapshot(server_class):
    initialize=server_class.__init__
    get_points=server_class.get_frame_points

    def init(server,*args,**kwargs):
        initialize(server,*args,**kwargs)
        # The outer wrapper holds the same lock while calling the native getter.
        server.data_lock=RLock()

    def snapshot(server,stride):
        with server.data_lock:
            metadata,payload=get_points(server,stride)
            ids=[]
            expected=[]
            for submap in server.solver.map.ordered_submaps_by_key():
                if submap.get_lc_status():
                    continue
                frames=submap.get_frame_ids()
                ids.extend([int(submap.get_id())]*len(submap.pointclouds))
                expected.extend(int(frames[i]) if frames else i for i in range(len(submap.pointclouds)))
            if [int(row["frame_id"]) for row in metadata["frames"]]==expected:
                metadata["snapshot_revision"]["frame_submaps"]=ids
            return metadata,payload

    server_class.__init__=init
    server_class.get_frame_points=snapshot


def tag_snapshot_frames(frames,revision):
    ids=revision.get("frame_submaps")
    if not isinstance(ids,list) or len(ids)!=len(frames):
        return frames
    return [dict(frame,submap_id=sid) for frame,sid in zip(frames,ids)]


