"""Build anonymous aggregate results from independently replayed navigation and image tests."""
from collections import Counter
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def summarize():
    prior = read(HERE.parent/'door_cue_schedule_20261202/live_new_result.json')
    arms = {'previous': prior}
    for name in ('instance_view','instance_handoff','instance_mask_handoff'):
        arms[name] = read(HERE/f'live_{name}_result.json')
    panels = {}
    for name,run in arms.items():
        assert run['cut']==228 and run['steps']==28 and run['initial_credit']==2
        assert run['state']==prior['state'] and run['trace_origin']=='independently_replayed_actions'
        counts = run['module_events']
        panel = {key:run[key] for key in ('steps','cut','initial_credit','official_new','reports',
                                          'false_reports','repeat_reports','success')}
        panel['visible_and_in_range'] = len(run['B_visible_and_in_range'])
        panel['views_with_majority_reference_box'] = len(run['B_selected_majority_box'])
        panel['view_actions'] = counts.get('door_jepa_view_action',0)
        panel['view_reviews'] = counts.get('instance_view_review',0)
        panel['identity_scoring_calls'] = counts.get('door_confidence_scores',0)
        if name!='previous':
            forecast = read(HERE/f'live_{name}_forecast_result.json')
            panel['issued_predictions'] = forecast['issued']
            panel['multi_action_plans'] = forecast['multi_step_plans']
            panel['region_hint_methods'] = dict(Counter(e['method'] for e in forecast['region_hints']))
            panel['prediction_reference_is_target_B'] = forecast['source_is_B']
            for key in ('next','terminal'):
                panel[key] = forecast['summary'][key]
                amounts = [item[key]['iou'] for item in forecast['forecasts'] if item[key]['status']=='scored']
                panel[key]['zero_overlap'] = sum(v==0 for v in amounts)
                panel[key]['iou_at_least_half_count'] = sum(v>=.5 for v in amounts)
            panel['source_box_target_B_fractions'] = [p['annotated_target_fractions'][-1] for p in forecast['anchors']]
            panel['source_mask_target_B_fractions'] = [p['annotated_target_mask_fractions'][-1] if
                p.get('annotated_target_mask_fractions') else None for p in forecast['anchors']]
            tracking = read(HERE/f'live_{name}_reference_tracking.json')
            panel['reference_categories_verified'] = tracking.get('reference_objects',[])
            panel['observed_roi_hint_count'] = sum(panel['region_hint_methods'].values())
        panels[name] = panel
    samples = read(HERE/'cross_category_results.json')
    assert samples['calls']==samples['valid_responses']==4
    pixel = read(HERE/'category_pixel_scores.json')
    pixels = {p['category']:p for p in pixel['pairs']}
    tests = {}
    for p in samples['pairs']:
        category = p['category']
        tests[category] = {key:p[key] for key in ('source_detector_iou','reference_fallback','reference_box_iou',
            'same_instance_present','predicted_future_box_iou','geometry_future_box_iou')}
        tests[category]['best_future_selected_box_iou'] = max(s['box_iou'] for s in p['future_choices'])
        tests[category]['best_future_selected_mask_iou_before_id_fix'] = max(s['mask_iou'] for s in pixels[category]['future']['scores'])
    fixed = read(HERE/'mask_independent_fixed_results.json')
    assert fixed['additional_api_calls']==0 and fixed['selection_sha256']==samples['manifest_sha256']
    for pair in fixed['pairs']:
        out = tests[pair['category']]
        for when in ('source','future'):
            kept = pair['fixed_original_inputs'][when]
            out[when+'_mask_iou_after_id_fix_same_request'] = max((e['mask_iou'] for e in kept),default=None)
        comparison = pair['fixed_reply_counterfactual']
        out['original_reply_different_reference'] = dict(input_would_change=comparison['input_changed'],
            actual_source_supported=comparison['production_source_accepted'],predicted_future_box_iou=comparison['updated_forecast_box_iou'],
            max_mask_iou_given_old_reply=max((e['mask_iou'] for e in comparison['retained_future_regions']),default=None))
    challenge = read(HERE/'mask_independent_control_results.json')
    controls = {p['category']:{k:{version:dict(accepted=len(v['retained']),mask_iou_at_least_half=v['correct_pixels'])
                for version,v in versions.items()} for k,versions in p['tests'].items()} if p['evaluable'] else None
                for p in challenge['frames']}
    out = dict(same_restored_state=True,task_requires_distinct_reports=3,panels=panels,
               cross_category_images=tests,extra_held_out_synthetic_reply_controls=controls,
               cross_category_sample_freeze_sha256=samples['manifest_sha256'])
    (HERE/'stage_results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    summarize()
