"""Reconstruct pre-fault credit in the first full attempt without scoring a synthetic finish."""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'door_confidence_20261202'))
from audit_live import RecordedActions, case, environment, evaluate, evidence, replay


def main(output=None):
    trial, = [p.parent for p in (HERE/'trials/full').glob('*/quarantine.json')
              if not p.with_name('executed_actions_private.json').exists()
              and '502 Server Error: Bad Gateway' in p.with_name('run.log').read_text(errors='replace')]
    def read_rows(path):
        return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]

    matches = []
    for folder in (ROOT/'mapping_runtime/runs').glob('breakpoint_*'):
        trace = folder/'agent/action_trace.jsonl'
        if not trace.is_file() or abs(trace.stat().st_mtime - (trial/'quarantine.json').stat().st_mtime) > 300:
            continue
        failed = [r for r in read_rows(folder/'agent/vlm_calls.jsonl') if not r['ok']]
        if failed:
            matches.append((trace, min(r['context']['step'] for r in failed)))
    (trace, cut), = matches
    rows = read_rows(trace)
    assert all(row['step'] == i for i, row in enumerate(rows)) and 0 < cut < len(rows)
    actions = [r['actual_action']['id'] for r in rows[:cut]]
    _, archive, episode = evidence('fixed_jepa', case(32))
    env, dataset, _ = environment(archive, episode)
    try:
        # Terminates the diagnostic replay after the last clean action. It cannot add report credit.
        policy = RecordedActions(actions + [9])
        result, = evaluate(env, dataset, policy, max_steps=300, threshold=.25, action_protocol='goat',
                           instruction_policy='first', seed=0)['episodes']
    finally:
        env.close()
    assert [s['action'] for s in result['paper']['steps'][:cut]] == actions and policy.index == cut+1
    reports = result['report_events']
    assert all(r['step'] < cut for r in reports)
    geometry = replay(dict(cut=0, events=[dict(action=a) for a in actions]), verify_scoring=False)
    independently = geometry['all_reports']
    assert [(r['step']+1,len(r['new_targets'])) for r in reports] == [
        (r['action_number'],r['new']) for r in independently]
    summary = dict(included_as_full_episode=False, cause='decision_provider_timeout',
                   first_affected_action=cut+1, clean_actions=cut, executed_before_quarantine=len(rows),
                   required=result['required_target_count'], unique_credited=len(result['reached_targets']),
                   official_false_positives=result['false_positive_count'], official_repetitions=result['repeat_report_count'],
                   reports=[dict(action=r['step']+1,new=len(r['new_targets']),new_visible=v['newly_credited_targets_visible'])
                            for r,v in zip(reports,independently)])
    if output is None:
        output = HERE/'interrupted_results.json'
    else:
        summary.update(mode=result['target_mode'],diagnostic_scorer_success=bool(result['success']),
                       first_quota_action=result['all_required_found_step']+1 if result['all_required_found_step'] is not None else None,
                       diagnostic_end_action_appended=True)
    output.write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    os.umask(0o077)
    main(HERE/'opportunity_prefix_score.json' if sys.argv[1:]==['score-prefix'] else None)
