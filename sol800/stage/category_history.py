"""Conservative credit for the same entity across updates. No episode label input."""
import numpy as np

class ClassHistory:
    def __init__(self):
        self.by_id={}
        self.by_observation={}

    def consider(self,iid,obs_ids,outcome,step,signature,position):
        keys={self.by_observation[o] for o in obs_ids if o in self.by_observation}
        keys.add(iid)
        # If two tracks were consolidated, carry forward any unresolved conflict.
        records=[self.by_id[k] for k in keys if k in self.by_id]
        state=self.by_id.get(iid)
        if state is None:
            state=dict(disputed=False,witnesses=[],last_bad=-1)
        for old in records:
            if old['disputed'] and old['last_bad']>state['last_bad']:
                state.update(disputed=True,last_bad=old['last_bad'],witnesses=list(old['witnesses']))
        self.by_id[iid]=state
        for o in obs_ids:self.by_observation[o]=iid
        if outcome!='confirmed':
            state.update(disputed=True,last_bad=step,witnesses=[])
            return outcome
        if not state['disputed']:return 'confirmed'
        if position is None or signature is None or step<=state['last_bad']:
            return 'independent_view_pending'
        at=np.asarray(position,float)
        if at.shape!=(3,) or not np.isfinite(at).all():return 'independent_view_pending'
        views=state['witnesses']
        if any(k!=step and digest!=signature and np.linalg.norm(at-pt)>=.20 for k,digest,pt in views):
            state.update(disputed=False,witnesses=[])
            return 'confirmed'
        if not any(digest==signature or k==step for k,digest,pt in views):
            views.append((step,signature,at.copy()))
        return 'independent_view_pending'
