"""Task vocabulary only. The controller has no access to instance annotations."""
import re
# Contrastive names for this development protocol, not an exhaustive dataset ontology.
# Distinct names only apply where the requested category is itself one of the names.
LEXICON = (
    ('lamp','ceiling lamp','chandelier','light switch'),
    ('chair','stool','bench','sofa'),
    ('table','desk','nightstand','counter'),
    ('door','door frame','window','cabinet door'),
    ('mirror','window','picture','television'),
    ('bed','pillow','blanket','sofa'),
    ('plant','flower pot','vase'),
    ('clock','watch','thermostat'),
    ('sink','bathtub','toilet'),
)

def task_name(text,category=None):
    label=str(category or '').strip().lower().replace('_',' ')
    if not label:
        pat=r'\bdistinct\s+(.+?)\s+objects?\b'
        m=re.search(pat,text,re.I)
        label=m.group(1).strip().lower() if m else ''
    return label

def _original_prompt(text,category=None):
    label=task_name(text,category)
    choices=sorted(set(x for family in LEXICON if label in family for x in family))
    return (f'Task: {text}. Requested category: {label or "use task description"}. '
       f'Contrasting task labels, if applicable: {choices}. '
       'Review ONLY the object in the original reference crop, using the original and current context to identify it. '
       'Name the physical object first, then describe what supports it, separately. Classify the object, not its support. '
       'The contrasting terms are alternatives, not child labels that automatically take priority. '
       'A distinct, individually bounded object carried by a thin cable, stem, stand or bracket keeps its own functional '
       'category regardless of the attachment point. A flush, recessed, built-in fitting or subordinate part of an '
       'integrated assembly should be classified as the more specific whole fixture instead. '
       'Require positive visual evidence of the object boundary and its relationship to its surroundings. '
       'If those alternatives cannot be distinguished, use medium or low confidence. Ignore nearby distractors. '
       'A reflection, glare, or an ambiguous partial view is not enough. Never infer a label from the number still needed. '
       'Return JSON with physical_type, support, task_label, exact_match (true/false), '
       'confidence (high/medium/low), distinct_object_visible (true/false), and brief reason.')

def _original_judge(data,text,category=None):
    if not isinstance(data,dict):return 'uncertain'
    label=task_name(text,category)
    answer=str(data.get('task_label') or '').strip().lower().replace('_',' ')
    if not answer or not str(data.get('physical_type') or '').strip() or data.get('confidence')!='high':
        return 'uncertain'
    if data.get('exact_match') is False:return 'different_category'
    if data.get('exact_match') is not True or data.get('distinct_object_visible') is not True:return 'uncertain'
    if label and any(label in f and answer!=label and answer in f for f in LEXICON):return 'different_category'
    if label and any(label in f for f in LEXICON) and answer!=label:return 'uncertain'
    return 'confirmed'


import object_boundary as units

def prompt_for(text,category=None):
    original=_original_prompt(text,category)
    return original + units.instructions()

def judge(data,text,category=None):
    return units.constrain(data,_original_judge(data,text,category))
