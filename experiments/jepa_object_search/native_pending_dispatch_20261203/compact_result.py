"""Join the accepted official replay to independent report-source mask attribution."""
import json
from collections import Counter
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def summarize(official, masks):
    reports = []
    for report in official['official_reports']:
        sources = []
        for row in masks['actual_reported']:
            if report['action'] != row['action']:
                continue
            sources.append(dict(source_action=row['source_action'], mask_id=row['mask_id'],
                                task_instance_iou=row['match']['iou'],
                                majority_semantic_class=row['match']['dominant'],
                                majority_semantic_fraction=row['match']['purity']))
        identity = None
        if sources:
            identity = any(row['task_instance_iou'][4] >= 0.5 for row in sources)
        reports.append(dict(action=report['action'], credited=report['added'],
                            in_range=report['near_ordinals'], credited_target_5=5 in report['added'],
                            reported_mask_matches_target_5_iou_at_least_half=identity,
                            unambiguous_target_5_sources=bool(sources) and all(
                                row['task_instance_iou'][4]>=0.5 for row in sources),
                            bound_source_masks=sources))
    return dict(
        protocol='single white-door checkpoint, 228 prior actions, native finish or 28 additional actions',
        initial_credited=official['initial_credit'], additional_actions=official['actions_executed'],
        actions_from_episode_start=official['cut']+official['actions_executed'],
        native_finish=official['native_end'], official_success=official['success'],
        new_credited=official['correct_new'], total_credited=official['correct_final'],
        additional_false_reports=official['false_reports'], additional_repeats=official['repeated_reports'],
        reports=reports,
        visual_report_criterion_met=any(r['credited_target_5'] and r['unambiguous_target_5_sources']
            for r in reports) and official['false_reports']==0 and official['repeated_reports']==0,
        target_5_selected=bool(masks['fifth']['selected_mask_occurrences']),
        target_5_source_masks_selected=masks['fifth']['selected_mask_occurrences'],
        target_5_selected_masks=[dict(action=r['source_action'],mask_id=s['mask_id'],iou=s['match']['iou'][4])
            for r in masks['source_masks'] if r['scorable']
            for s in r['selected'] if s['match'] and s['match']['iou'][4]>=0.5],
        target_5_sources_linked_to_report=masks['fifth']['candidates_linked_to_report'],
        target_5_appearance_reviews=masks['fifth']['appearance'],
        target_5_native_verdicts=masks['fifth']['native_commit'],
        target_5_dispatch_phases=masks['fifth']['dispatch_requests'],
        target_5_dispatch_outcomes=masks['fifth']['dispatch_dispositions'],
        target_5_new_observations=masks['fifth']['registered_observation'],
        target_5_candidate_with_route=masks['fifth']['candidates_with_selected_route'],
        target_5_visible_one_percent_frames=official['B_at_least_one_percent'],
        target_5_largest_image_fraction=official['B_max_image_fraction'],
        formally_accepted_provider_calls=official['verified_provider_calls'],
        JEPA_worker_calls=official['JEPA_worker_calls'], JEPA_chosen=official['JEPA_route_chosen'],
        JEPA_actions_executed=official['JEPA_actions_applied'],
        executed_observation_motion=official['JEPA_executed_motion'],
    )


def diagnostic_ledger():
    receipt,=(HERE/'trials/pending_dispatch').glob('*/quarantine.json')
    assert not receipt.with_name('accepted.json').exists()
    assert json.loads(receipt.read_bytes())['included_in_scores'] is False
    lo=int(subprocess.check_output(['stat','-c','%W',str(receipt.with_name('run.log'))]))
    hi=receipt.stat().st_mtime
    assert lo>0
    rows=[]
    with (HERE.parent/'private_runtime/most_vlm/requests.jsonl').open('rb') as stream:
        for line in stream:
            row=json.loads(line)
            if lo<=float(row['at'])<=hi:
                rows.append(row)
    unknown=[r for r in rows if r['event']=='outcome_unknown']
    good=[r for r in rows if r['event']=='success']
    assert all(r.get('status')==200 and r.get('provider')=='apiyi' and
               r['model']==r['reported_model']=='gpt-4o-2024-11-20' for r in good)
    assert unknown and all(any(s['request_id']==u['request_id'] and s['attempt']>u['attempt'] for s in good)
                           for u in unknown)
    return dict(event_counts=dict(Counter(r['event'] for r in rows)),verified_successes=len(good),
                unknown_charge_attempts=len(unknown),unrecovered_request_ids=0,
                source='Exclusive live campaign gateway window, from native run-log creation to quarantine')


if __name__ == '__main__':
    diagnostic=sys.argv[2:]==['--quarantine']
    assert diagnostic or not sys.argv[2:]
    official=json.loads((HERE/('diagnostic_official_result.json' if diagnostic else 'official_result.json')).read_bytes())
    masks=json.loads(Path(sys.argv[1]).read_bytes())
    summary=summarize(official,masks)
    if diagnostic:
        assert official['included_in_scores'] is False and masks['included_in_scores'] is False
        summary.update(included_in_formal_scores=False,gateway=diagnostic_ledger())
    else:
        receipt,=(HERE/'trials/pending_dispatch').glob('*/accepted.json')
        transport=json.loads(receipt.with_name('transport_receipts.json').read_bytes())
        assert sum(transport['profiles'].values())==official['verified_provider_calls']
        summary.update(included_in_formal_scores=True,gateway=transport)
    summary['appearance_rule_changes']=sum(v.get('changed_by_color_rule',False)
        for r in masks['source_masks'] if r['scorable'] for s in r['selected']
        for c in s['candidates'] for v in c['appearance'])
    (HERE/('diagnostic_checkpoint_summary.json' if diagnostic else 'checkpoint_summary.json')).write_text(
        json.dumps(summary,indent=2)+'\n',encoding='utf-8')
