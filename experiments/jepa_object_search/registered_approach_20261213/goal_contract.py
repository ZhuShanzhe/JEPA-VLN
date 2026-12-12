"""Conservative adapters between task language, instance review and exploration."""
import re

def _singular(noun):
    if len(noun)>4 and noun.endswith("ies"):
        return noun[:-3]+"y"
    if len(noun)>4 and noun.endswith(("ches","shes","xes","zes","sses")):
        return noun[:-2]
    if len(noun)>3 and noun.endswith("s") and not noun.endswith(("ss","us","is")):
        return noun[:-1]
    return noun

def contract(text, category=None):
    """Keep the existing label, else accept a restricted compositional request.

    A parsed fallback applies only to two independent literal positive matches.
    No label is inferred from any model answer.
    """
    from attachment_class import task_name
    label=task_name(text,category)
    if label:return label,True
    raw=" ".join(str(text or "").casefold().split()).rstrip(".!")
    m=re.fullmatch(r"(?:find|locate) (?:exactly )?(?:[1-9][0-9]*|one|two|three|four|five|six|seven|eight|nine|ten) (?:different |distinct )?([a-z]+(?: [a-z]+)*)",raw)
    if not m:return "",False
    phrase=m[1]
    # Do not strip any negative, relative position, disjunction or quantity modifier.
    if set(phrase.split()) & set("any both not no only without except never or nor beside behind near inwards before after least most between from under above every on at by to of for next outside inside either other".split()):
        return "",False
    head,sep,tail=phrase.partition(" that ")
    if not sep or len(head.split())>3 or set(head.split())&{'that','and','in','are','is','with'}:
        return "",False
    match=re.fullmatch(r"(?:(?:are|is) (?:in )?([a-z]+)(?: and |$))?(?:(?:depict|show|depicts|shows) (?:a |an )?([a-z]+(?: [a-z]+)?))?",tail)
    if not match or not any(match.groups()) or tail.endswith(" and"):return "",False
    attr,subject=match.groups()
    props=[attr] if attr else []
    if subject:
        terms=subject.split()
        props+=terms[:-1]+[_singular(terms[-1])]
    if set(props)&{'that','and','in','are','is','with','which','a','an','the'}:return "",False
    parts=head.split()
    return " ".join(parts[:-1]+props+[_singular(parts[-1])]),False

def vote_label(text,category,first,review):
    label,existing=contract(text,category)
    if existing:return label
    if not label or not isinstance(first,dict) or not isinstance(review,dict):return ""
    from object_boundary import boundary
    for r in (first,review):
        if (r.get('exact_match') is not True or r.get('confidence')!='medium' or
                r.get('distinct_object_visible') is not True or boundary(r)!='supported' or
                ' '.join(str(r.get('task_label') or '').lower().replace('_',' ').split())!=label):
            return ""
    return label

def duplicate_only(agent,new,crossed,step):
    """Do not starve exits for a repeated, still-blocked observation revision."""
    prev=agent._p_notice
    if (not prev or len(prev)!=len(new) or crossed!=agent._p_crossed or
            getattr(agent,'target_instance_id',None) is not None or getattr(agent,'_approach',None)
            or getattr(agent,'_adjust_owner',None) is not None):
        return False
    changed=False
    for old,now in zip(prev,new):
        if old==now:continue
        iid,reported,ids=now
        past=old[2]
        if (old[:2]!=now[:2] or reported or len(past)<2 or len(ids)<=len(past)
                or ids[:len(past)]!=past):
            return False
        failure=getattr(agent,'_instance_plan_failures',{}).get(iid)
        if not isinstance(failure,dict) or 'last_step' not in failure:return False
        if not 0<=step-failure['last_step']<getattr(agent,'instance_plan_retry_steps',0):return False
        changed=True
    return changed
