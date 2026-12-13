"""Summarize an already scored many-target episode without exporting identifiers.

Usage: python score_transfer.py <episode-or-single-result.json> [actions.json]
Only JSON aggregates go to stdout. The original inputs stay private.
"""
import json
from collections import Counter
from pathlib import Path
import sys


def check(condition, name):
    if not condition:
        raise ValueError(name)


def summarize(ep, actions=None):
    if 'episodes' in ep:
        ep, = ep['episodes']
    check(ep['target_mode'] == 'many', 'target mode')
    check(not ep['timed_out'], 'timed out')
    quota = int(ep['required_target_count'])
    budget = int(ep['max_steps_budget'])
    if actions is None:
        actions = [r['action'] for r in ep['paper']['steps']]
    count = Counter(actions)
    check(0 < len(actions) == ep['steps_taken'] <= budget, 'action count')
    check(set(count) <= set(range(7)), 'unexpected action')
    check(ep['action_protocol'] == 'goat', 'action convention')
    check(count[0] == int(ep['finished_by_agent']) == int(actions[-1] == 0), 'finish')
    check(len(actions) == budget or actions[-1] == 0 or ep['success'], 'incomplete run')
    events = ep['report_events']
    check([e['step'] for e in events] == [i for i, a in enumerate(actions) if a == 6], 'reports')
    found = set()
    empty = neutral = excess = contributing = 0
    approach = set(map(int, ep['approached_target_ids']))
    for row in events:
        nearby = set(map(int, row['near_targets']))
        add, allowed, extra = [set(map(int, row[k])) for k in (
            'new_targets', 'within_quota_targets', 'over_quota_targets')]
        check(add == nearby - found, 'new targets')
        check(nearby == add | allowed | extra, 'coverage')
        check(len(nearby) == len(add) + len(allowed) + len(extra), 'not disjoint')
        found |= add
        contributing += int(bool(add))
        neutral += len(allowed)
        excess += len(extra)
        empty += int(not nearby)
    check(len(found) == ep['found_count'], 'distinct targets')
    check(found <= approach, 'credited target never reached')
    check(min(quota, len(found)) == ep['true_positive_count'], 'true positives')
    check(empty + excess == ep['false_positive_count'], 'false positives')
    check(bool(ep['success']) == (len(found) >= quota), 'success')
    return dict(success=bool(ep['success']), required=quota, budget=budget, actions=len(actions),
                finish=bool(ep['finished_by_agent']), in_range=len(approach),
                found=len(found), credited=ep['true_positive_count'],
                false_positives=ep['false_positive_count'], repeats=ep['repeat_report_count'],
                reports=count[6], reports_with_gain=contributing, empty_reports=empty,
                within_quota_hits=neutral, excess_hits=excess, forward=count[1],
                yaw=count[2]+count[3], pitch=count[4]+count[5],
                travel_m=round(float(ep['trajectory_length']), 2))


if __name__ == '__main__':
    data = json.loads(Path(sys.argv[1]).read_bytes())
    acts = json.loads(Path(sys.argv[2]).read_bytes()) if len(sys.argv) > 2 else None
    print(json.dumps(summarize(data, acts), indent=2))
