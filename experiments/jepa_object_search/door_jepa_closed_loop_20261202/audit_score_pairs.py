"""Independently replay the branch and audit above-threshold SAM box pairs."""
from collections import defaultdict
import json
from pathlib import Path
import sys

from habitat.sims.habitat_simulator.actions import HabitatSimActions
import numpy as np

from summary_closed import ARMS, run_data

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "registered_instance_audit_20261201"))
from sources import case, environment, evidence, inspect_mask, _env_action, _reset_environment


def audit(folder, *, include_credit_history=False, prior_instance=None, prior_source_identity=None):
    data, logs = run_data(folder)
    cut = data["cut"]
    charts = {}
    nominated = []
    sources = defaultdict(list)
    for row in logs:
        if row["event"] == "door_mask_depth":
            charts[row["source_step"]] = row["regions"]
        elif row["event"] == "door_jepa_identity_scores":
            a, b = row["reference_action"] - 1, row["current_action"] - 1
            matrix = np.asarray(row["scores"])
            if a not in charts or b not in charts or matrix.shape != (len(charts[a]), len(charts[b])):
                continue
            for i, j in np.argwhere(matrix >= row["threshold"]):
                pair = []
                for step, index in ((a, i), (b, j)):
                    token = len(sources[step])
                    sources[step].append(charts[step][index])
                    pair.append((step, token))
                nominated.append((pair, matrix[i, j]))

    _, archive, episode = evidence("fixed_jepa", case(32))
    already_credited = {oid for report in episode["report_events"] if report["step"] < cut
                        for oid in report["new_targets"]}
    prior_claim_steps = {q["step"] for q in episode["paper"]["agent_trace"]["final_memory"]["report_claims"]
                         if q["step"] < cut and q["instance_id"] == prior_instance}
    near_prior_claim = {oid for report in episode["report_events"] if report["step"] in prior_claim_steps
                        for oid in report["near_targets"]}
    env, dataset, item = environment(archive, episode)
    exact_range_repeats = sum(r["issued_report"] and r["near"] > 0 and r["new"] == 0 for r in data["events"])
    exact_outside = sum(r["false_outside"] for r in data["events"])
    replayed = {}
    reports = 0
    rejects = 0
    try:
        _reset_environment(env, item, dataset)
        agent = env.sim.get_agent(0)
        annotations = env.sim.semantic_annotations().objects
        target = set(map(int, item.target_object_ids))
        kinds = {annotations[i].category.name().casefold() for i in target}
        doors = {i for i, obj in enumerate(annotations) if obj and obj.category and obj.category.name().casefold() in kinds}
        history = episode["paper"]["steps"][:cut]
        for step, row in enumerate(history + data["events"]):
            if step < cut:
                assert np.linalg.norm(agent.get_state().position - row["position_before"]) <= .002
            action = row["action"]
            if step in sources or (step >= cut and action == 6):
                semantic = np.squeeze(env.sim.get_sensor_observations()["semantic"])
                for ix, bbox in enumerate(sources[step]):
                    audited = inspect_mask(semantic, bbox, None, doors, doors)
                    shares = audited.get("eligible_pixel_fractions", {})
                    dominant = max(shares, key=shares.get) if shares else None
                    # Require a single dominant actual door before calling a box match verified.
                    if dominant is not None and shares[dominant] >= .20:
                        rivals = [v for k, v in shares.items() if k != dominant]
                        if not rivals or shares[dominant] - max(rivals) >= .10:
                            replayed[(step, ix)] = dominant
                if step >= cut and action == 6:
                    reports += 1
                    rejects += not any(np.any(semantic == oid) for oid in target)
            if action in (1, 2, 3):
                agent.act(getattr(HabitatSimActions, _env_action(action)))
            elif action in (4, 5):
                env.task.actions[_env_action(action)].step(task=env.task)
            else:
                assert action in (0, 6)
    finally:
        env.close()

    audited_pairs = []
    for (ref, new), score in nominated:
        a, b = replayed.get(ref), replayed.get(new)
        verified = a is not None and b is not None
        row = dict(reference_action=ref[0]+1, current_action=new[0]+1, score=float(score),
                   evidence="same_door" if verified and a == b else
                   ("different_doors" if verified else "ambiguous_box"),
                   both_task_eligible=verified and a in target and b in target)
        if include_credit_history:
            row["target_credited_before_breakpoint"] = (
                b in already_credited if verified and a == b and b in target else None)
        if prior_instance is not None:
            row["target_was_near_chosen_instances_prior_report"] = (
                b in near_prior_claim if verified and a == b and b in target else None)
        if prior_source_identity is not None:
            row["target_matches_chosen_instances_verified_source"] = (
                b == prior_source_identity if verified and a == b else None)
        audited_pairs.append(row)
    return dict(replayed_reports=reports, reports_without_any_visible_target=rejects,
                outside_range_reports=exact_outside, repeated_in_range_reports=exact_range_repeats,
                pairs=audited_pairs)


if __name__ == "__main__":
    inputs = dict(ARMS, initial=ARMS["jepa"].with_name("jepa_identity_initial"))
    print(json.dumps({arm: audit(inputs[arm]) for arm in sys.argv[1:]}, indent=2))
