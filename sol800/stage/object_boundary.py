"""Class-independent object ownership check. No access to semantic maps or goal IDs."""


def instructions():
    return (
        ' Determine which physical unit would count as one instance of the request. '
        'Examine the context around the selected crop in each full image. Trace the outer edges '
        'and joins to check whether the selected region has its own body, assembly, functional '
        'joint or mount, or continues across the same panels, trim, seams or material as a larger unit. '
        'An attached, recessed or frameless object can still be a distinct functional unit. '
        'Do not count an appearance alone (material, reflection, image or texture on a different object). '
        'A cropped patch, highlight or single edge alone cannot establish a distinct unit. '
        'If the task specifically asks for a part, evaluate that part at the requested level. '
        'Use visible structural evidence rather than the room, typical location, or nearby objects. '
        'When ownership cannot be resolved, withhold confirmation. '
        'Include three more fields in the same JSON. unit_role must be one of separate_object, '
        'attached_object, requested_part, integral_surface, depiction, other_object, unresolved. '
        'boundary must be one of own_perimeter, own_structure, separate_mount, functional_joint, '
        'distinct_part, shared_joinery, surface_only, unclear. '
        'boundary_evidence is a short visible detail supporting your choice. Keep explanations brief.'
    )


POSITIVE = ('separate_object', 'attached_object', 'requested_part')
OWN = ('own_perimeter', 'own_structure', 'separate_mount', 'functional_joint', 'distinct_part')


def boundary(data):
    if not isinstance(data, dict):
        return 'unresolved'
    role = data.get('unit_role')
    feature = data.get('boundary')
    cue = data.get('boundary_evidence')
    if not isinstance(cue, str) or cue.strip().casefold() in ('', 'unknown', 'unclear', 'none', 'n/a'):
        return 'unresolved'
    if role in POSITIVE and feature in OWN:
        if feature != 'distinct_part' or role == 'requested_part':
            return 'supported'
    if role in ('integral_surface', 'depiction', 'other_object') and data.get('exact_match') is False:
        if data.get('confidence') == 'high' and (feature in ('shared_joinery','surface_only') or role == 'other_object'):
            return 'other'
    return 'unresolved'


def constrain(data, original):
    """Never promote a failed original verdict to a claim."""
    status = boundary(data)
    if status == 'supported':
        return original
    if status == 'other':
        return 'different_category'
    return 'uncertain'
