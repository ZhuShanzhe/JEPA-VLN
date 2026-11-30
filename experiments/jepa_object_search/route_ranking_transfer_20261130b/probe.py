"""Test which signal the frozen exploration head uses. Only 'predicted' is the unmodified actor."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from compare import HERE, ROOT, choices, DetourRanker, one_origin, summarize
sys.path.insert(0,str(ROOT/"detour_transfer_20261130"))
import inputs  # registers the frozen model's inference dependencies
from prior_cues_score import visual_input
from long_data import FrozenImageEncoder
from layout_model import sketch
from detour_ranker import utility


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    checkpoint = ROOT/"detour_jepa_20261130/private_detour.pt"
    net = DetourRanker(checkpoint)
    saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
    encoder = FrozenImageEncoder()
    lengths = np.array([len(plan) for _, plan in choices()])
    metrics = {key: {} for key in ("full_library","observed_prefix")}
    for room in range(6):
        src=ROOT/"detour_transfer_20261130/private"/str(room)
        with np.load(src/"routes.npz") as archive, np.load(src/"inputs.npz") as inputs, np.load(HERE/f"private/terminal_{room}.npz") as terminal:
            for x, f, admitted, truth, rgb, images in zip(inputs["current"],inputs["features"],inputs["admitted"],
                                                         archive["result"],archive["rgb"],terminal["images"]):
                encoded=encoder.encode([visual_input(i) for i in [rgb,*images]]).astype(np.float32)
                observed=torch.from_numpy(np.stack([sketch(v-encoded[0]) for v in encoded[1:]]))
                observed=(observed-saved["future_mean"])/saved["future_sd"]
                feat,_=net.inputs(x,f,"explore")
                pred=net.net.future(net.net.hidden(feat))
                # A within-start mean removes imagined differences across routes while keeping route geometry.
                variants={"predicted":pred,"shared_mean":pred.mean(0).expand_as(pred),"actual_terminal":observed.clamp(-6,6)}
                for name, latent in variants.items():
                    scores=utility(net.net.out(torch.cat([latent,feat[:,-32:]],dim=-1)).sigmoid(),"explore").numpy()
                    if name=="predicted":
                        assert np.allclose(net.score(x,f,mode="explore"),scores)
                    for key,ids in (("full_library",np.arange(len(f))),("observed_prefix",np.flatnonzero(admitted))):
                        if ids.size:
                            metrics[key].setdefault(name,[]).append(one_origin(ids,scores,truth,lengths,room))
    result={key:{name:summarize(rows) for name,rows in vals.items()} for key,vals in metrics.items()}
    (HERE/"probe.json").write_text(json.dumps(result,indent=2)+"\n")
    print({k:{n:v["top1"] for n,v in a.items()} for k,a in result.items()})


if __name__=="__main__":
    main()
