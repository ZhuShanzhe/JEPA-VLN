"""Evaluate three registered, single-draw color interventions on one fixed SAM candidate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'native_color_hold_20261203'))
sys.path.insert(0, str(ROOT / 'private_sources/MOST-Nav'))
import fixed_appearance as archive
from surface_agent import build_surface_review, apply_surface_verdict
from color_hold_agent import decode, encode


def prepare():
    source, goal, proposal, episode, locator = archive.frozen_inputs()[2]
    action, _, mask_id, candidate_id, digest = archive.FIXED[2]
    assert action == 241 and hashlib.sha1(source).hexdigest() == digest
    mask_path, = (archive.OLD / 'trials/cue_queue').glob('*/cue_actual_masks_private.npz')
    with np.load(mask_path) as masks:
        mask = masks[f"{proposal['frame_id']}_{mask_id}"].astype(bool)
    original = decode(source)
    assert original.shape[:2] == mask.shape and 0 < mask.sum() < mask.size
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    warm = np.rint(np.clip(original.astype(float) * [0.92, 1, 1.04], 0, 255)).astype(np.uint8)
    blue = original.copy()
    luminance = gray[mask].astype(float)
    blue[mask] = np.rint(np.stack([70 + .65*luminance, .38*luminance, .12*luminance], axis=1)).astype(np.uint8)
    assert np.array_equal(blue[~mask], original[~mask])
    dark = np.repeat(np.rint(gray.astype(float) * (2/255)).astype(np.uint8)[:, :, None], 3, axis=2)
    cases = [('mild_global_warm_cast', warm, 'ACCEPT'), ('blue_selected_surface', blue, 'REJECT'),
             ('color_information_removed', dark, 'UNCERTAIN')]
    prepared = []
    for name, pixels, expected in cases:
        prompt, images, _, measurement = build_surface_review(
            encode(pixels), proposal['bbox'], goal, candidate_id, native_panel=locator, mask=mask)
        assert [label for label, _ in images] == ['source_frame', 'unmarked_crop', 'selected_left_complement_right']
        assert measurement['mask_valid']
        prepared.append((name, expected, prompt, images, measurement))
    return prepared, episode, action, proposal['frame_id'], goal


def run(dry):
    os.umask(0o077)
    cases, episode, action, frame, goal = prepare()
    policy_hash = archive.sha((HERE / 'surface_agent.py').read_bytes())
    if dry:
        print('Prepared:', [name for name, _, _, _, _ in cases], policy_hash)
        return
    from decision.vlm import VLMDecisionClient
    assert os.environ['FROZEN_SURFACE_SHA'] == policy_hash
    client = VLMDecisionClient.from_env()
    assert client.enabled and client.model == archive.MODEL
    folder = HERE / 'lighting_private'
    folder.mkdir(exist_ok=True)
    (folder / 'images').mkdir(exist_ok=True)
    client.set_trace_path(str(folder / 'calls.jsonl'))
    client.image_dir = str(folder / 'images')
    offset = archive.GATEWAY.stat().st_size
    with (folder / 'registered.json').open('x') as fp:
        json.dump({'gateway_offset': offset, 'policy_sha256': policy_hash, 'inputs': [
            [name, expected, archive.sha(prompt.encode()), [archive.sha(b) for _, b in images]]
            for name, expected, prompt, images, measurement in cases]}, fp)
    results = []
    for name, expected, prompt, images, measurement in cases:
        client.set_trace_context(episode=episode, step=action-1, source_step=action-1,
                                 source_frame=frame, event='native_cue_appearance', goal_text=goal)
        reply = client.chat_json(prompt, images=images, trace_kind='native_cue_appearance')
        logged = archive.lines(folder / 'calls.jsonl')
        assert len(logged) == len(results)+1 and logged[-1]['ok']
        assert [i['sha1'] for i in logged[-1]['images']] == [hashlib.sha1(b).hexdigest() for _, b in images]
        assert reply.get('verdict') in ('ACCEPT', 'UNCERTAIN', 'REJECT')
        effective = apply_surface_verdict(reply, measurement)
        results.append(dict(intervention=name, expected=expected, effective=effective['verdict'],
                            raw=reply['verdict'], object_type=reply.get('object_type'),
                            color_relation=reply.get('color_relation'), bin=measurement['light_surface_bin']))
        archive.write(folder / 'progress.json', results)
    with archive.GATEWAY.open('rb') as fp:
        fp.seek(offset)
        events = [json.loads(row) for row in fp if row.strip()]
    successes = [row for row in events if row.get('event') == 'success']
    assert len(successes) == len(results) and all(
        row['provider'] == 'apiyi' and row['model'] == row['reported_model'] == archive.MODEL
        and row['status'] == 200 for row in successes)
    archive.write(HERE / 'lighting_results.json', dict(
        source_action=action, policy_sha256=policy_hash, model=archive.MODEL,
        verified_calls=len(successes), cases=results, draws_per_case=1))
    print(results, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry', action='store_true')
    run(parser.parse_args().dry)
