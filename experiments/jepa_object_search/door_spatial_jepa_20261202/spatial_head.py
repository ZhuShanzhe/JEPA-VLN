"""Predict future visual and scene features conditioned on camera motion and map evidence."""
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / 'jepa_reid_v20' / part) for part in ('model', 'adapter')]
from regions import crop_evidence
from reid_model import DIM, Encoder, ViewHead, mask_context, preprocess


def raster_inputs(image, box):
    """Keep the old local crops and add a wider scene view with the object masked."""
    if isinstance(image, bytes):
        bgr = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError('unreadable region image')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        encoded = image
    else:
        rgb = np.asarray(image)
        ok, png = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError('unreadable region image')
        encoded = png.tobytes()
    crops = crop_evidence(encoded, box)
    if crops is None:
        raise ValueError('unsupported object crop')
    obj, context, inner = crops
    box = np.r_[np.floor(box[:2]), np.ceil(box[2:])].astype(int)
    return preprocess(obj), preprocess(mask_context(context, inner)), preprocess(mask_context(rgb, box))


@torch.inference_mode()
def encode(encoder, raster):
    obj, context, full = [torch.stack(group).to(next(encoder.parameters()).device)
                          for group in zip(*raster)]
    local = encoder(obj, context)
    scene = F.normalize(encoder.base.forward_features(full)['x_norm_clstoken'].float(), dim=-1)
    return local, scene


def view(camera, heading, point, spread, box, shape):
    """Metric camera/point geometry and normalized box, with NaNs for unavailable geometry."""
    h, w = shape
    return np.asarray([*camera, heading, *point, spread, *(np.asarray(box)/[w,h,w,h])], np.float32)


def local(coords, heading):
    c, s = heading.cos(), heading.sin()
    x, y, z = coords.unbind(-1)
    return torch.stack((c*x+s*y, -s*x+c*y, z), dim=-1)


def evidence(source, target, geometry):
    """Build single-direction forecast inputs and candidate-only comparison evidence."""
    a, b = source[..., :3], target[..., :3]
    ha, hb = source[..., 3], target[..., 3]
    pa, pb = source[..., 4:7], target[..., 4:7]
    sa, sb = source[..., 7:8], target[..., 7:8]
    clipped = torch.cat((source[..., 8:10], 1-source[..., 10:12]), dim=-1).amin(-1, keepdim=True) < .012
    visible_box = source[..., 8:12]
    yaw = torch.rad2deg(ha-hb)
    camera_ok = torch.isfinite(a).all(-1, keepdim=True) & torch.isfinite(b).all(-1, keepdim=True)
    known = torch.isfinite(pa).all(-1, keepdim=True) & torch.isfinite(sa) & camera_ok
    measured = known & torch.isfinite(pb).all(-1, keepdim=True) & torch.isfinite(sb)
    # Use relative values only, in one local metric frame. Global coordinates are discarded.
    motion = local(b-a, ha)
    ray = local(pa-a, ha)
    projected_ray = local(pa-b, hb)
    delta_point = local(pb-pa, ha)
    gap = delta_point.norm(dim=-1, keepdim=True)
    box_delta = target[..., 8:12]-visible_box
    z = torch.zeros_like
    if not geometry:
        camera_ok, known, measured = z(camera_ok), z(known), z(measured)
    forecast = torch.cat((
        torch.where(camera_ok, motion, z(motion)).clamp(-4,4)/4,
        torch.where(known, ray, z(ray)).clamp(-5,5)/5,
        torch.where(known, projected_ray, z(projected_ray)).clamp(-5,5)/5,
        torch.where(known, sa, z(sa)).clamp(0,.5)*2,
        camera_ok.float(), known.float(), visible_box, clipped.float(),
    ), dim=-1)
    compare = torch.cat((
        torch.where(measured, delta_point, z(delta_point)).clamp(-3,3)/3,
        torch.where(measured, gap, z(gap)).clamp(0,3)/3,
        torch.where(measured, sb, z(sb)).clamp(0,.5)*2,
        measured.float(), box_delta,
    ), dim=-1)
    return yaw, forecast, compare


class SpatialHead(nn.Module):
    def __init__(self, mode='joint'):
        super().__init__()
        self.mode = mode
        if mode != 'geometry':
            self.visual = ViewHead()
            self.feature = nn.Sequential(nn.Linear(768+17,128), nn.GELU())
            self.visual_delta = nn.Linear(128,DIM)
            self.scene_delta = nn.Linear(128,768)
            nn.init.zeros_(self.visual_delta.weight)
            nn.init.zeros_(self.visual_delta.bias)
            nn.init.zeros_(self.scene_delta.weight)
            nn.init.zeros_(self.scene_delta.bias)
        self.pair = nn.Sequential(nn.Linear(29,64), nn.GELU(), nn.Linear(64,32),
                                  nn.GELU(), nn.Linear(32,1))
        if mode=='bounded':
            self.visual_change=nn.Sequential(nn.Linear(29,32),nn.GELU(),nn.Linear(32,1))

    def compare_direction(self, a, b, ae, be, view_a, view_b):
        yaw, cues, agreement = evidence(view_a, view_b, self.mode != 'image')
        if self.mode == 'geometry':
            cos = torch.zeros_like(yaw)
            scene_cos = torch.zeros_like(yaw)
            similarity = torch.stack((cos, scene_cos), dim=-1)
            logit = self.pair(torch.cat((cues,agreement,similarity),dim=-1)).squeeze(-1)
            return logit, cos, scene_cos
        latent = self.feature(torch.cat((ae*math.sqrt(768),cues),dim=-1))
        future = F.normalize(self.visual.forecast(a,yaw)+self.visual_delta(latent)/math.sqrt(DIM),dim=-1)
        scene = F.normalize(ae+self.scene_delta(latent)/math.sqrt(768),dim=-1)
        cos = (future*b).sum(-1)
        scene_cos = (scene*be).sum(-1)
        similarity = torch.stack((cos,scene_cos),dim=-1)
        if self.mode=='bounded':
            # Learn a metric-first score. A large crop/context shift should not drown out
            # reliable physical support. Vision can resolve ambiguous geometry in either direction.
            metric = self.pair(torch.cat((cues,agreement,torch.zeros_like(similarity)),dim=-1)).squeeze(-1)
            correction = 1.5*torch.tanh(self.visual_change(
                torch.cat((cues,agreement,similarity),dim=-1)).squeeze(-1))
            return metric+correction, cos, scene_cos
        base_logit = self.visual.log_scale.exp().clamp(1,64)*cos+self.visual.bias
        logit = base_logit+self.pair(torch.cat((cues,agreement,similarity),dim=-1)).squeeze(-1)
        return logit, cos, scene_cos

    def forward(self, a, b, ae, be, view_a, view_b):
        ab = self.compare_direction(a,b,ae,be,view_a,view_b)
        ba = self.compare_direction(b,a,be,ae,view_b,view_a)
        return tuple((x+y)*.5 for x,y in zip(ab,ba))


def load_head(checkpoint, device='cpu'):
    data = torch.load(checkpoint,weights_only=True,map_location='cpu')
    head = SpatialHead(data['mode']).to(device).eval()
    head.load_state_dict(data['state_dict'])
    return head, float(data['threshold'])
