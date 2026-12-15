"""Compare only the two native SAM pixel masks on the same captured frame."""
import numpy as np


def counts(store,frame,first,second):
    a,b=store.get(first),store.get(second)
    if a is None or b is None or a['frame_id']!=frame or b['frame_id']!=frame:
        return dict(available=False)
    m,n=a.get('mask'),b.get('mask')
    if m is None or n is None or np.shape(m)!=np.shape(n):
        return dict(available=False)
    return dict(available=True,left=int(np.count_nonzero(m)),right=int(np.count_nonzero(n)),
                shared=int(np.count_nonzero(np.logical_and(m,n))))


def install(server_type):
    original=server_type.handle_message
    def handle(server,header,payload):
        if header.get('cmd')=='door_candidate_overlap':
            result=counts(server._ground_candidates,header['frame'],header['first'],header['second'])
            return dict(ok=True,**result),b''
        return original(server,header,payload)
    server_type.handle_message=handle


def same_region(client,frame,first,second):
    if first['candidate_id']==second['candidate_id']:
        return True
    a,b=first['bbox'],second['bbox']
    if min(a[2],b[2])<=max(a[0],b[0]) or min(a[3],b[3])<=max(a[1],b[1]):
        return False
    evidence,_=client._request(dict(cmd='door_candidate_overlap',frame=int(frame),
                                    first=first['candidate_id'],second=second['candidate_id']))
    if 'available' not in evidence:
        raise RuntimeError('candidate overlap service did not answer')
    if not evidence['available']:
        return False
    small,large=sorted((evidence['left'],evidence['right']))
    shared=evidence['shared']
    return small>0 and (shared/(small+large-shared)>=.65 or
                        (shared/small>=.90 and small/large>=.55))
