"""Late identity reconciliation using only source observations and live memory.

The controller owns all claims. Proximity can add a comparison, never a match.
"""
from itertools import combinations


def install(agent):
    if isinstance(agent, IdentityGuard):
        return
    agent.__class__ = type('LiveIdentity', (IdentityGuard, type(agent)), {})
    agent._ig_owner = None
    agent._ig_init()
    # The decision loop captured bound methods when the policy was created.
    agent.decision_loop.tools['resolve_duplicate'] = agent._tool_resolve_duplicate
    agent.decision_loop.tools['merge_instances'] = agent._tool_merge_instances


class IdentityGuard:
    def _ig_init(self):
        if getattr(self, '_ig_owner', None) is not self.instance_store:
            self._ig_owner = self.instance_store
            self._ig_aliases = {}
            self._ig_checked_step = None
            self._ig_checked_pairs = set()
            self._ig_views = {}
            self._ig_verified = set()
            self._ig_conflicts = set()

    def _ig_id(self, iid):
        while iid in self._ig_aliases:
            iid = self._ig_aliases[iid]
        return iid

    def _ig_view(self, oid):
        from reliability_identity import selected_source
        row = self.instance_store.get_observation(oid)
        if not row or not getattr(self, '_er_on', False):
            return None
        surface = self._surface.get(row.candidate_id, {})
        key = (oid, row.frame_id, surface.get('mid'), surface.get('raw_hash'))
        if key not in self._ig_views:
            source = selected_source(self, row)
            view = self._er_bound(source) if source else None
            if view is not None:
                self._ig_views[key] = view
            return view
        return self._ig_views[key]

    def _ig_overlap(self, oid, node):
        from evidence_rooms import compare_views, shared_surface
        a = self._ig_view(oid)
        if a is None:
            return False
        for other in node.observation_ids:
            if oid == other:
                continue
            b = self._ig_view(other)
            if b is not None and shared_surface(compare_views(a, b)):
                return True
        return False

    def _ig_refresh(self, obs, oid):
        self._ig_init()
        store = self.instance_store
        row = store.get_observation(oid)
        entry = self._dup_ledger.get(oid)
        if row is None or entry is None or store.instance_for_observation(oid) is not None:
            return []
        old = [n['instance_id'] for n in entry['neighbors']]
        nodes = {}
        for prev in entry['neighbors']:
            iid = self._ig_id(prev['instance_id'])
            n = store.get(iid)
            if n is not None:
                nodes[iid] = dict(prev, instance_id=iid, reported=bool(n.reported))
        scale = self._metric_scale_value() or 1.0
        close = {n.iid: d for d, n in store.nearby(row.point, scale, self.instance_dup_radius_m,
                                                   top_k=max(1, len(store.nodes)))}
        for n in store.nodes:
            if n.iid in nodes:
                continue
            if n.iid not in close and not self._ig_overlap(oid, n):
                continue
            d = close.get(n.iid)
            nodes[n.iid] = dict(instance_id=n.iid, reported=bool(n.reported),
                                dist_m=None if d is None else round(float(d), 2))
        entry['neighbors'] = list(nodes.values())
        if list(nodes) != old:
            self._route_log(obs, 'identity_neighbors_refreshed', oid=oid,
                            before=old, after=list(nodes))
        return list(nodes)

    def _identity(self, obs, job):
        if job['oid'] in self._dup_ledger:
            self._ig_refresh(obs, job['oid'])
            job['neighbors'] = list(self._dup_ledger[job['oid']]['neighbors'])
        return super()._identity(obs, job)

    def _ig_pair(self, obs, oid, iid):
        row = self.instance_store.get_observation(oid)
        if not row or not self._owned(oid):
            return 'unknown'
        job = dict(goal=obs.goal_text, cid=row.candidate_id, fid=row.frame_id,
                   oid=oid, phase='identity', step=row.step, episode=str(obs.episode_id))
        self._review_pair(obs, job, oid, iid)
        pair = self._sol_pair_review(oid, iid) or {}
        if pair.get('relation') == 'distinct':
            return 'distinct'
        if (pair.get('relation') == 'same' and pair.get('new_part_bound')
                and pair.get('new_evidence') == pair.get('old_evidence') == 'object'
                and not pair.get('distinct_storeys')
                and self._compare(oid, iid).get('relation') == 'same'
                and self._ig_overlap(oid, self.instance_store.get(iid))):
            return 'same'
        return 'unknown'

    def _ig_direct(self, obs, a, b):
        if a.iid == b.iid or not a.observation_ids or not b.observation_ids:
            return False
        goals = getattr(self, '_instance_goal_index', {})
        if goals.get(a.iid) != goals.get(b.iid) or (a.reported and b.reported):
            return False
        store = self.instance_store
        for i in a.observation_ids:
            x = store.get_observation(i)
            for j in b.observation_ids:
                y = store.get_observation(j)
                if x.frame_id is not None and x.frame_id == y.frame_id and x.candidate_id != y.candidate_id:
                    return False
        if not any(self._ig_overlap(i, b) for i in a.observation_ids):
            return False
        for source, other in ((a,b), (b,a)):
            for oid in source.observation_ids:
                relation = self._ig_pair(obs, oid, other.iid)
                if relation != 'same':
                    self._route_log(obs, 'identity_direct_separate', old=other.iid,
                                    other=source.iid, relation=relation)
                    return False
        self._route_log(obs, 'identity_direct_same', first=a.iid, second=b.iid)
        return True

    def _ig_merge(self, obs, a, b, reason):
        # Keep a claimed ID or the active destination. Do not rewrite past reports.
        keep, drop = sorted((a,b), key=lambda n:(not n.reported,
                              n.iid != self.target_instance_id, n.iid))
        result = self._tool_merge_instances(keep.iid, drop.iid)
        if not isinstance(result, dict) or result.get('merged') != drop.iid:
            return None
        self._route_log(obs, 'identity_nodes_combined', keep=keep.iid,
                        removed=drop.iid, reason=reason)
        return keep.iid

    def _tool_merge_instances(self, instance_id, other_instance_id, text=''):
        self._ig_init()
        keep, drop = self.instance_store.get(instance_id), self.instance_store.get(other_instance_id)
        if keep and drop and keep.reported and drop.reported:
            return {'error':'Cannot combine two issued claims'}
        out = super()._tool_merge_instances(instance_id, other_instance_id, text)
        if out.get('merged') != other_instance_id or keep is None:
            return out
        self._ig_aliases[other_instance_id] = keep.iid
        self._ig_verified.clear()
        self._ig_conflicts.clear()
        self._ig_prune(other_instance_id)
        if keep.reported:
            self._ig_prune(keep.iid)
        for record in self._dup_ledger.values():
            neighbors = {}
            for item in record['neighbors']:
                iid = self._ig_id(item['instance_id'])
                n = self.instance_store.get(iid)
                if n is not None:
                    neighbors[iid] = dict(item, instance_id=iid, reported=bool(n.reported))
            record['neighbors'] = list(neighbors.values())
        return out

    def _ig_prune(self, iid):
        getattr(self, '_inbox', {}).pop(iid, None)
        getattr(self, '_cue_ready_instances', set()).discard(iid)
        if (getattr(self, '_approach', None) or {}).get('iid') == iid:
            self._release(self._last_observation, 'duplicate_settled')
        if getattr(self, '_adjust_owner', None) == iid:
            self._adjust_owner = None

    def _ig_reconcile(self, obs, oid, ids):
        same = [i for i in ids if self._compare(oid,i).get('relation') == 'same']
        if len(same) < 2:
            return
        for i, j in combinations(same, 2):
            a = self.instance_store.get(self._ig_id(i))
            b = self.instance_store.get(self._ig_id(j))
            if a and b and a.iid != b.iid:
                if self._ig_direct(obs,a,b):
                    self._ig_merge(obs,a,b,'shared_observation')
                else:
                    self._ig_conflicts.add(frozenset((a.iid,b.iid)))

    def _request(self, obs, job, prompt, images):
        if job.get('phase') == 'identity':
            oid = job['oid']
            ids = self._ig_refresh(obs, oid)
            if len(ids) > 1:
                for iid in ids:
                    self._review_pair(obs, job, oid, iid)
                self._ig_reconcile(obs, oid, ids)
                if ids != self._ig_refresh(obs, oid):
                    # The old prompt still names retired nodes. Only settle a
                    # unique supported match. Otherwise rebuild on the next turn.
                    current = self._ig_refresh(obs, oid)
                    verdicts = {i:self._ig_pair(obs, oid, i) for i in current}
                    yes = [i for i in current if verdicts[i]=='same']
                    if len(yes)==1 and all(i in yes or v=='distinct' for i,v in verdicts.items()):
                        return dict(name='resolve_duplicate', observation_id=oid,
                                    decision='DUPLICATE', duplicate_of=yes[0])
                    self._retry(obs, job, 'identity_neighbors_changed')
                    return None
        return super()._request(obs, job, prompt, images)

    def _tool_resolve_duplicate(self, observation_id, decision, duplicate_of=None, text=''):
        self._ig_init()
        obs = self._last_observation
        if observation_id in self._dup_ledger and self._owned(observation_id):
            ids = self._ig_refresh(obs, observation_id)
            step=getattr(obs,'step_count',None)
            if step != self._ig_checked_step:
                self._ig_checked_pairs.clear()
                self._ig_checked_step=step
            choice=str(decision).strip().upper()
            if choice in ('NEW','DUPLICATE'):
                for iid in ids:
                    if self._compare(observation_id,iid).get('relation') in ('distinct','same'):
                        continue
                    if self._sol_pair_review(observation_id,iid) is not None:
                        continue
                    mark=(observation_id,iid)
                    if mark in self._ig_checked_pairs:
                        continue
                    self._ig_checked_pairs.add(mark)
                    self._ig_pair(obs,observation_id,iid)
                ids=self._ig_refresh(obs,observation_id)
            if choice == 'NEW':
                untested = [i for i in ids if self._compare(observation_id,i).get('relation') != 'distinct']
                if untested:
                    return self._hold_identity(observation_id,'live_neighbors_unresolved',{})
            if duplicate_of is not None:
                duplicate_of = self._ig_id(duplicate_of)
        return super()._tool_resolve_duplicate(observation_id,decision,duplicate_of,text)

    def _ig_claim_alias(self, obs, iid):
        self._ig_init()
        if iid in self._ig_aliases:
            return True
        store = self.instance_store
        node = store.get(iid)
        if not node or node.reported:
            return False
        for claimed in list(store.nodes):
            if not claimed.reported or claimed.iid == iid:
                continue
            signature = (claimed.iid,tuple(claimed.observation_ids),iid,tuple(node.observation_ids))
            if signature in self._ig_verified:
                continue
            if self._ig_direct(obs, claimed, node):
                if self._ig_merge(obs, claimed, node,'prior_claim') is not None:
                    return True
                self._ig_prune(iid)
                return True
            if any((self._sol_pair_review(oid,claimed.iid) or {}).get('relation') == 'distinct'
                   for oid in node.observation_ids):
                self._ig_verified.add(signature)
        return False

    def _choose_intent(self, obs):
        for iid in list(getattr(self, '_inbox', {})):
            self._ig_claim_alias(obs,iid)
        return super()._choose_intent(obs)

    def _report_found(self, instance_id=None):
        obs = self._last_observation
        if instance_id is not None and self._ig_claim_alias(obs,instance_id):
            self._route_log(obs, 'identity_repeat_blocked', instance=instance_id)
            self._stamp_pending_outcome('blocked:report_already_claimed','Previously claimed physical instance.')
            return 2
        return super()._report_found(instance_id)
