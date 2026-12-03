"""Share a task-relative appearance standard between advisory and native reviewers."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'native_color_hold_20261203'))
from color_hold_agent import NativeColorHoldAgent, build_appearance_review as previous_review


APPEARANCE_POLICY = (
    'Evaluate the selected single instance separately from its background. First verify that '
    'the segment is the requested type of object. A similar color cannot rescue a wrong object '
    'or an unrelated surface. Assess appearance from original color pixels, never from a locator '
    'overlay. When color is requested, compare the predominant surface finish in context: '
    'look across lit and shaded portions and nearby surfaces under the same light. Ordinary '
    'shade, lightness, and mild warm/cool lighting variations within the requested everyday '
    'color family are compatible unless the task explicitly requires an exact shade. For example, '
    'neutral white and near-neutral off-white can both satisfy white. A definite beige, yellow '
    'or other colored finish on the object is not white merely because it is pale. Similarly a '
    'shaded blue object can still be blue, but a distinctly green object is not blue. If the '
    'pixels cannot distinguish surface color from illumination, classify the attribute as '
    'uncertain. Do not infer color from object type, nearby trim, a wall, or highlights. '
    'Respect every other required attribute; tolerate no material or category mismatch.'
)


def appearance_prompt(previous):
    instruction, marker, _ = previous.rpartition('Return {"verdict"')
    if not marker:
        raise ValueError('unrecognized appearance review prompt')
    return (instruction + APPEARANCE_POLICY + ' For the field color_requested use true if the task '
            'requires a named color or the bound goal image requires that color for identity. '
            'If false set color_relation to unconstrained; if true and the color cannot be judged '
            'use uncertain. other_attributes is none if no further appearance constraints are requested. '
            'Return one JSON object with these fields: object_type (match, other, or uncertain), '
            'color_requested (boolean), color_relation (match, compatible_shade, incompatible, '
            'uncertain, or unconstrained), other_attributes (supported, contradicted, uncertain, or '
            'none), verdict (ACCEPT, UNCERTAIN, or REJECT), and reason (brief evidence from the selected surface).')


def build_appearance_review(source_bytes, bbox, goal, cid, goal_index=None, native_panel=None):
    prompt, images, rect = previous_review(source_bytes, bbox, goal, cid, goal_index, native_panel)
    return appearance_prompt(prompt), images, rect


def apply_appearance_verdict(answer):
    """Resolve explicit observations for advice only. The native reviewer decides registration."""
    fields = answer if isinstance(answer,dict) else {}
    obj = fields.get('object_type')
    requested = fields.get('color_requested')
    color = fields.get('color_relation')
    other = fields.get('other_attributes')
    supplied = fields.get('verdict')
    if obj=='other' or other=='contradicted' or (requested is True and color=='incompatible'):
        verdict='REJECT'
    elif (obj=='match' and other in ('none','supported') and
          ((requested is False and color=='unconstrained') or
           (requested is True and color in ('match','compatible_shade'))) and supplied=='ACCEPT'):
        verdict='ACCEPT'
    else:
        verdict='UNCERTAIN'
    return dict(fields,verdict=verdict,reason=str(fields.get('reason') or 'Incomplete appearance evidence.'))


def state_with_policy(value):
    if isinstance(value,tuple):
        state,map_png=value
        return dict(state,appearance_review_policy=APPEARANCE_POLICY),map_png
    return dict(value,appearance_review_policy=APPEARANCE_POLICY)


class AppearanceToleranceAgent(NativeColorHoldAgent):
    def _chat(self,obs,job,kind,prompt,images):
        if kind!='native_cue_appearance':
            return super()._chat(obs,job,kind,prompt,images)
        answer=super()._chat(obs,job,kind,appearance_prompt(prompt),images)
        if not isinstance(answer,dict) or not any(k in answer for k in ('object_type','verdict','color_relation')):
            # Preserve transport failures as retryable errors in the original polling queue.
            return answer
        effective=apply_appearance_verdict(answer)
        self._note(obs,'appearance_tolerance_verdict',job,cid=job['cids'][0],
                   raw=answer.get('verdict'),effective=effective['verdict'],
                   object_type=answer.get('object_type'),color_requested=answer.get('color_requested'),
                   color_relation=answer.get('color_relation'),other_attributes=answer.get('other_attributes'))
        return effective

    def _build_decider_input(self,observation,local_map=False):
        return state_with_policy(super()._build_decider_input(observation,local_map=local_map))

    def _decider_next(self,observation,event,images=None,state_fn=None):
        # Some native events provide their own state builder (e.g. arrival and adjustment).
        provide = (lambda:state_with_policy(state_fn())) if state_fn is not None else None
        return super()._decider_next(observation,event,images=images,state_fn=provide)
