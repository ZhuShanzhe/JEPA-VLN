"""Compare frozen ranking policies with the same actions and independently observed outcomes."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for directory in ("detour_transfer_20261130", "detour_jepa_20261130"):
    sys.path.insert(0, str(ROOT / directory))

from detour_ranker import DetourRanker
from routes import choices


def rank_pairs(scores, hits, lengths, equal_length=False):
    positive, negative = np.where(hits[:, None] & ~hits[None, :])
    if equal_length:
        keep = lengths[positive] == lengths[negative]
        positive, negative = positive[keep], negative[keep]
    difference = scores[positive] - scores[negative]
    return len(difference), float((difference > 0).sum() + .5 * (difference == 0).sum())


def one_origin(indices, scores, truth, lengths, room):
    hits = (truth[:, 0] == 1) & (truth[:, 1] >= .05)
    ranked = indices[np.argsort(-scores[indices], kind="stable")]
    best = ranked[0]
    top3 = ranked[:3]
    metrics = dict(origins=1, options=len(indices), useful=int(hits[indices].sum()),
                   solvable=int(hits[indices].any()), top1=int(hits[best]), top3=int(hits[top3].any()),
                   success_kept=int(hits[top3].sum()), useless_cut=int((~hits[ranked[3:]]).sum()),
                   valid_cut=int(hits[ranked[3:]].sum()), blocked_first=int(truth[best, 0] != 1),
                   unproductive_arrival=int(truth[best, 0] and not hits[best]),
                   actions=int(truth[best, 2]))
    first_ties=indices[scores[indices] == scores[best]]
    metrics["tie_mean_top1"]=float(hits[first_ties].mean())
    metrics["tie_mean_actions"]=float(truth[first_ties,2].mean())
    cutoff=scores[top3[-1]]
    above=indices[scores[indices] > cutoff]
    tied=indices[scores[indices] == cutoff]
    take=len(top3)-len(above)
    chance_none=math.comb(int((~hits[tied]).sum()),take)/math.comb(len(tied),take)
    metrics["tie_mean_top3"]=1.0 if hits[above].any() else 1.0-chance_none
    for field, equal_length in (("pairs",False),("same_cost_pairs",True)):
        n, correct = rank_pairs(scores[indices], hits[indices], lengths[indices], equal_length)
        metrics[field] = n
        metrics[field + "_credit"] = correct
    return room, metrics


def summarize(rows):
    total = {key: sum(row[key] for _, row in rows) for key in rows[0][1]}
    total["hits_per_100_actions"] = round(total["top1"] * 100 / total["actions"], 3)
    for field in ("pairs", "same_cost_pairs"):
        total[field + "_accuracy"] = round(total[field + "_credit"] / total[field], 4)
    return total


def paired(rows, comparator):
    by_house = np.zeros(6, dtype=int)
    gains = losses = 0
    for (room, a), (other_room, b) in zip(rows, comparator):
        assert room == other_room
        diff = a["top1"] - b["top1"]
        by_house[room] += diff
        gains += int(diff > 0)
        losses += int(diff < 0)
    return dict(gains=gains, losses=losses, by_house=by_house.tolist())


def main():
    torch.set_num_threads(1)
    weights = ROOT/"detour_jepa_20261130"
    scorers = {name: DetourRanker(weights/file) for name, file in
               (("jepa","private_detour.pt"), ("direct","private_direct.pt"))}
    lengths = np.array([len(plan) for _, plan in choices()])
    cohorts = {name: {k: [] for k in ("jepa","direct","shortest")}
               for name in ("full_library","observed_prefix")}
    data = ROOT/"detour_transfer_20261130"/"private"
    for room in range(6):
        folder = data/str(room)
        with np.load(folder/"inputs.npz") as packet, np.load(folder/"routes.npz") as physics:
            for x, features, allowed, truth in zip(packet["current"],packet["features"],
                                                   packet["admitted"],physics["result"]):
                scores = {k: m.score(x,features,mode="explore") for k,m in scorers.items()}
                scores["shortest"] = -lengths
                for name, idx in (("full_library",np.arange(len(lengths))),
                                  ("observed_prefix",np.flatnonzero(allowed))):
                    if idx.size:
                        for method, values in scores.items():
                            cohorts[name][method].append(one_origin(idx,values,truth,lengths,room))
    result = {}
    for cohort, groups in cohorts.items():
        result[cohort] = {k: summarize(rows) for k,rows in groups.items()}
        result[cohort]["paired_jepa_minus"] = {
            k: paired(groups["jepa"], groups[k]) for k in ("direct","shortest")}
    old = json.loads((data.parent/"transfer.json").read_text())
    for cohort, reference in (("full_library","all_proposals"),("observed_prefix","observed_first_segment")):
        for method in scorers.keys() | {"shortest"}:
            assert result[cohort][method]["top1"] == old[reference][method]["visible_new"]
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print({key:{m:(v["top1"],v["top3"],v["same_cost_pairs_accuracy"]) for m,v in methods.items()
           if m in ("direct","jepa","shortest")} for key,methods in result.items()})


if __name__ == "__main__":
    main()
