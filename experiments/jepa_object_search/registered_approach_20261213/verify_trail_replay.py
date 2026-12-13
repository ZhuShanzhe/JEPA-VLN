"""Compare an independently scored trial to its successful reference.

Use --outcome-only for autonomous trials. Require matching protocol, a natural
end and official completion. Report changes in error counts and steps without
rejecting a different route. Default mode additionally checks exact replay.
This is a post-run analysis. Never pass official results to the controller.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import trail_guard


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def outcome(ref, run):
    protocol = read(ref/'protocol_private.json')
    if read(run/'protocol_private.json') != protocol:
        raise ValueError('protocol mismatch')
    if not all(read(t/'finished.json').get('official_natural_end') for t in (ref, run)):
        raise ValueError('incomplete trial; no score')
    scores = []
    for t in (ref, run):
        metrics = read(t/'official_episode_private.json')
        actions = read(t/'executed_actions_private.json')
        if not (len(actions) == metrics['steps_taken'] <= metrics['max_steps_budget']
                == protocol['action_budget']):
            raise ValueError('invalid action budget')
        if [i for i, a in enumerate(actions) if a == 6] != [e['step'] for e in metrics['report_events']]:
            raise ValueError('report timeline mismatch')
        scores.append(metrics)
    a, b = scores
    if (not a['success'] or a['episode_id'] != b['episode_id'] or
            a['required_target_count'] != b['required_target_count']):
        raise ValueError('incompatible control')
    credited = lambda s: {v for e in s['report_events'] for v in e['new_targets']}
    fields = ('steps_taken', 'true_positive_count', 'false_positive_count', 'repeat_report_count')
    return dict(ok=bool(b['success']), quota=b['required_target_count'],
                reference={k: a[k] for k in fields}, observed={k: b[k] for k in fields},
                delta={k: b[k] - a[k] for k in fields},
                same_target_set=credited(a) == credited(b))


def verify_code(ref, run):
    """Make sure we tested this change, with the archived controller."""
    def hashes(p):
        files = read(p/'release_live.json')['sha256']
        for name, expected in files.items():
            f = p/name
            if (not f.resolve().is_relative_to(p.resolve()) or
                    sha256(f.read_bytes()).hexdigest() != expected):
                raise ValueError('controller integrity check failed')
        return files
    src, dest = ref.parent, run.parent
    a, b = hashes(src), hashes(dest)
    allowed = {'visual_approach.py', 'trail_guard.py', 'run_case.py',
               'receipts69.py', 'window_check.py', 'archive_order.py'}
    changed = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    # A diagnostic harness may have optional distance matching. Accept the
    # harness only when every request was actually matched exactly (below).
    if b.get('offline_distance.py') == 'c70d41ba5cbcb9e27ef63cb0f0a15186405244617968a847c2fca632ffe85d07':
        allowed.add('offline_distance.py')
    if changed - allowed:
        raise ValueError('unrelated source change')
    if read(dest/'window.json')['live'] or not read(dest/'release_live.json')['offline_replay']:
        raise ValueError('requires offline mode')
    if (dest/'trail_guard.py').read_bytes() != Path(trail_guard.__file__).read_bytes():
        raise ValueError('route module differs')
    if trail_guard.patch((src/'visual_approach.py').read_text()) != (dest/'visual_approach.py').read_text():
        raise ValueError('handoff integration differs')
    old = (src/'run_case.py').read_text()
    hook = '            action = int(type(agent).act(agent,obs))'
    if (old.count(hook) != 1 or
            old.replace(hook, '            agent._guard_return_view=True\n'+hook) != (dest/'run_case.py').read_text()):
        raise ValueError('unexpected controller activation')


def check(ref, run):
    verify_code(ref, run)
    actions = 'executed_actions_private.json'
    sensor = 'actual_feedback_private.json'
    episode = 'official_episode_private.json'
    transcript = 'matches.jsonl'
    control, steps = read(ref/actions), read(run/actions)
    initial, feedback = read(ref/sensor), read(run/sensor)
    old, new = rows(ref/transcript), rows(run/transcript)
    finish = read(run/'finished.json')
    baseline = read(ref/episode)
    if not baseline['success'] or not read(ref/'finished.json')['official_natural_end']:
        raise ValueError('control did not succeed')
    done = bool(finish.get('official_natural_end'))
    metrics = read(run/episode) if done else {}
    score = ('steps_taken', 'required_target_count', 'true_positive_count',
             'false_positive_count', 'repeat_report_count', 'success', 'report_events')
    turn = lambda r: (r['step'], r['kind'])
    exact = 0
    for a, b in zip(old, new):
        if turn(a) != turn(b) or not b.get('exact'):
            break
        exact += 1
    checks = dict(completed=done, actions=control == steps,
                  sensor_feedback=initial == feedback,
                  protocol=read(ref/'protocol_private.json') == read(run/'protocol_private.json'),
                  requests=exact == len(new) == len(old),
                  official_events=done and all(metrics[k] == baseline[k] for k in score))
    trace, = run.glob('output/*/agent/native_route_private.jsonl')
    events = rows(trace)
    return dict(ok=all(checks.values()), checks=checks, steps=len(steps),
                actions_match_to_stop=steps == control[:len(steps)],
                feedback_matches_to_stop=feedback == initial[:len(feedback)],
                exact_requests=exact, expected_requests=len(old),
                deferrals=sum(e['event'] == 'old_route_deferred' for e in events),
                score={k: metrics[k] for k in score[:-1]} if done else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('replay', type=Path)
    parser.add_argument('--outcome-only', action='store_true')
    args = parser.parse_args()
    result = (outcome if args.outcome_only else check)(args.reference, args.replay)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['ok'] else 2)
