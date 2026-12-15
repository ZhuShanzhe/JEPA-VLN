"""Small wiring changes, applied while rendering a new release, before hashing."""
def patch(files):
    def replace(name,old,new):
        src=files[name].decode()
        assert src.count(old)==1,(name,old)
        src=src.replace(old,new)
        compile(src,name,'exec')
        files[name]=src.encode()
    # A stable centred surface is evidence for review, not a reason to skip
    # the existing safe translation comparison when still at its outer edge.
    replace('view_margin.py',"if (task.get('compared_advance') or task['used']>=14", """previous=task.get('checked_translation')
    if previous is not None:
        last_step,last_cid,last_range=previous
        if (n!=last_step+1 or cid!=last_cid or obs.previous_action!=1
                or last_range-view[2]<FORWARD_M/2):
            return False
    if (task.get('compared_advance') or task['used']>=14""")
    replace('view_margin.py','if supported.mean()>=.8:',"""if supported.mean()>=.8 and view[2]<=REVIEW_DEPTH_M and previous is None:""")
    replace('view_margin.py',"task['compared_advance']=task['range_attempted']=True","""task['range_attempted']=True
    task['checked_translation']=(n,cid,view[2])
    task['compared_advance']=previous is not None or view[2]<=REVIEW_DEPTH_M""")
    # The tool interface can be called directly, outside the queued identity job.
    # Route missing comparisons to the same pair reviewer, without bypassing its guard.
    replace('identity_guard.py','            self._ig_aliases = {}','''            self._ig_aliases = {}
            self._ig_checked_step = None
            self._ig_checked_pairs = set()''')
    replace('identity_guard.py',"""            if str(decision).upper() == 'NEW':
                untested""","""            step=getattr(obs,'step_count',None)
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
                untested""")
    # NumPy arrays in two different failure records cannot be compared as booleans.
    replace('exit_memory.py','if record is not None:self.failures.remove(record)',
            'if record is not None:self.failures[:]=[item for item in self.failures if item is not record]')

    name='repeated_review.py'
    src=files[name].decode()
    assert src.count('self._repeat_pending.remove(ticket)')==2
    src=src.replace('self._repeat_pending.remove(ticket)',
            'self._repeat_pending[:]=[item for item in self._repeat_pending if item is not ticket]')
    compile(src,name,'exec')
    files[name]=src.encode()

