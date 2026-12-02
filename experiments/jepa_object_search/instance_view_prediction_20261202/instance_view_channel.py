"""Transport one map-consistent instance observation to the CPU view predictor."""
from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'door_disambiguation_20261202'))
from pair_channel import PairChannel


class InstanceViewChannel(PairChannel):
    def __init__(self, observer=None):
        super().__init__(HERE / 'instance_view_worker.py')
        self.observer = observer

    def infer_pair(self, packet, ref, meta):
        arrays = {k: packet[k] for k in ('rgb', 'depth', 'cells')}
        for k in ('anchors', 'boxes', 'native_anchors', 'source_anchors', 'source_yaws',
                  'focal_xy', 'source_focal_xy', 'camera_pitch', 'source_rgb'):
            if k in ref and ref[k] is not None:
                arrays[k] = ref[k]
        arrays.update({f'crop_{i}': crop for i,crop in enumerate(ref['crops'])})
        np.savez(self.path, **arrays)
        meta = dict(meta, map_yaw=float(packet['map_pose'][2]))
        self.proc.stdin.write((json.dumps(dict(path=str(self.path),meta=meta))+'\n').encode())
        self.proc.stdin.flush()
        reply = json.loads(self.read('LIVE_RESULT ',90))
        if 'error' in reply:
            raise RuntimeError('Instance-view worker: '+reply['error'])
        if self.observer is not None:
            self.observer(meta,reply,ref)
        return reply
