"""Check replay agreement with every existing accepted cached control before pairing visibility curves."""
from evaluate import HERE, OLD, tasks, read, write

counts = {}
for suite in ("72", "94"):
    counts[suite] = 0
    for index in range(3):
        house, items = tasks(suite,index)
        for n,_,budget in items:
            original=read(OLD/"private_final"/suite/"cached_pitch"/house/n/"score.json")
            folder=HERE/"private/control_replay"/suite/house/n
            rerun=read(folder/"score.json")
            assert all(rerun[k]==v for k,v in original.items())
            trace=read(folder/"trace.json")
            assert len(trace["posthoc_clear_level"])==len(trace["actions"])==rerun["actions"]+1
            counts[suite]+=1
    assert counts[suite]==int(suite)
write(HERE/"control_replay_check.json",dict(exact_match=counts))
