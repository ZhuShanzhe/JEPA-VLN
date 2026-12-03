"""Zero-paid checks of native wire binding, exact pixels, surface interpretation, and authority."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
from types import SimpleNamespace as S
from unittest.mock import patch

import numpy as np
from surface_mapper import extent,install,unpack
if '--mapper-only' not in sys.argv:
    from surface_agent import AppearanceSurfaceAgent, apply_surface_verdict, build_surface_review, decode, encode
    from check_color_hold import make,tick


def base_answer(**changes):
    return dict(dict(object_type='match',ownership='selected',category_evidence='diagnostic',
        visual_cue='object boundary and attached fitting within the selected surface',color_requested=True,
        color_relation='compatible_shade',requested_family='broad_light_neutral',surface_finish='near_neutral',
        lighting='adequate',other_attributes='none',verdict='ACCEPT'),**changes)


def actual_pick(mask):
    from mapping.protocol import send_msg,recv_msg
    from mapping.server import MappingServer
    from mapping.client import MappingClient
    # Official registration reads the supplied point-grid shape and SAM cache; no weights
    # or simulator need to run to test the wire protocol and ownership binding.
    class IsolatedMapper(MappingServer):pass
    install(IsolatedMapper)
    server=IsolatedMapper.__new__(IsolatedMapper)
    fid,mid=51,9
    seg=dict(mask_id=mid,mask=mask,centroid=[150,120],bbox=extent(mask))
    server._som_cache={fid:dict(submap_id=0,frame_index=0,shape=mask.shape,masks=[seg])}
    server._ground_candidates={};server._candidate_seq=0;server.data_lock=threading.Lock()
    server.solver=S(map=S(get_submap=lambda _:S(pointclouds=[np.zeros((*mask.shape,3),np.uint8)])))
    server._diag_write=lambda *_:None
    client=MappingClient()
    sock,peer=socket.socketpair();client._sock=sock
    def respond():
        with peer:
            request,payload=recv_msg(peer)
            reply,b=server.handle_message(request,payload)
            send_msg(peer,reply,b)
    t=threading.Thread(target=respond);t.start()
    try:return client.pick_segment(fid,[mid])
    finally:client.close();t.join(timeout=3);assert not t.is_alive()


def synthetic_mask():
    mask=np.zeros((518,518),bool)
    mask[80:390,100:210]=True; mask[90:365,120:195]=False
    return mask


def run():
    results=[]
    mask=synthetic_mask()
    root=Path(__file__).resolve().parents[1]
    env={**os.environ,'PYTHONPATH':str(root/'private_sources/MOST-Nav'),'CUDA_VISIBLE_DEVICES':''}
    env.pop('LD_LIBRARY_PATH',None)
    packet=json.loads(subprocess.check_output([str(root/'mapping_runtime/env/bin/python'),'-B',
                      __file__,'--mapper-only'],env=env,text=True))
    row=packet['candidates'][0];cid=row['candidate_id']
    np.testing.assert_array_equal(unpack(row),mask)
    for field,bad in [('frame_id',52),('mask_id',8),('candidate_id','other'),('bbox',[0,0,20,20])]:
        assert unpack(dict(row,**{field:bad})) is None
    assert unpack(dict(row,surface_pixels=dict(row['surface_pixels'],digest='wrong'))) is None
    results+=['official_mapper_registered_mask_roundtrip_via_native_socket_client','wrong_frame_mask_id_candidate_or_extent_rejected','wire_digest_validated']
    pic=np.full((*mask.shape,3),190,np.uint8);pic[mask]=(201,208,214)
    pic[90:365,120:195]=(0,0,250)
    source=encode(pic)
    goal='Find the light neutral cupboards.'
    prompt,images,rect,m=build_surface_review(source,row['bbox'],goal,cid,mask=mask)
    x,y,X,Y=rect;sub=pic[y:Y,x:X];region=mask[y:Y,x:X];w=X-x
    pair=decode(images[-1][1])
    np.testing.assert_array_equal(pair[:,:w][region],sub[region])
    np.testing.assert_array_equal(pair[:,w+4:][~region],sub[~region])
    assert (pair[:,:w][~region]==127).all() and (pair[:,w+4:][region]==127).all()
    assert images[0][1]==source and m['light_surface_bin']=='light_low_chroma'
    results+=['selected_and_surrounding_original_colors_disjoint','neighboring_colored_object_excluded_from_selected_measurements']
    def verdict(measure,**kwargs):return apply_surface_verdict(base_answer(**kwargs),measure)['verdict']
    for case,measure,kwargs,want in (
        ('pale_broad_neutral',m,{'color_relation':'uncertain','surface_finish':'pale_warm_boundary','verdict':'UNCERTAIN'},'ACCEPT'),
        ('exact_or_explicitly_excluded_shade',m,{'requested_family':'exact_or_exclusion'},'UNCERTAIN'),
        ('object_seen_only_in_neighbor',m,{'ownership':'adjacent_only'},'REJECT'),
        ('rectangle_without_identifying_evidence',m,{'category_evidence':'insufficient'},'UNCERTAIN'),
        ('wrong_class',m,{'object_type':'other'},'REJECT'),
        ('true_distinct_pigment',m,{'surface_finish':'definitely_different'},'REJECT'),
        ('ambiguous_illumination',m,{'lighting':'ambiguous'},'UNCERTAIN'),
        ('missing_native_mask',{'mask_valid':False},{},'UNCERTAIN'),
        ('other_color_family_retained',m,{'requested_family':'other','color_relation':'match','surface_finish':'other'},'ACCEPT'),
        ('other_required_attribute_disagrees',m,{'other_attributes':'contradicted'},'REJECT')):
        assert verdict(measure,**kwargs)==want,case
        results.append(case)
    bright=pic.copy();bright[mask]=(20,220,245)
    _,_,_,s=build_surface_review(encode(bright),row['bbox'],goal,cid,mask=mask)
    assert s['light_surface_bin']=='strong_chroma' and verdict(s,color_relation='incompatible')=='REJECT'
    dark=pic.copy();dark[mask]=(0,0,0)
    _,_,_,s=build_surface_review(encode(dark),row['bbox'],goal,cid,mask=mask)
    assert not s['measurement_usable'] and verdict(s)=='UNCERTAIN'
    results+=['strong_chroma_cannot_promote_white','exposure_insufficient_does_not_promote']
    _,_,_,s=build_surface_review(source,row['bbox'],goal,cid,mask=mask[::-1,:])
    assert not s['mask_valid'];results.append('moved_mask_does_not_bind')
    # Actual queue: capture the production outgoing request, compare all labels/bytes and
    # the prompt against the frozen-frame builder, then commit only via the native method.
    a=make(goal=goal);a.__class__=AppearanceSurfaceAgent
    a.client.pick_segment=lambda f,ids:packet;a.client.image=source
    obs=a._last_observation
    # _review_source compares a native frame with the source RGB; supply the exact
    # original-grid pixels stored by the mapper in this controlled case.
    obs.rgb=pic[...,::-1].copy()
    a.client.get_candidate_evidence=lambda id:({'found':True,'frame_id':51,'candidate_id':cid},encode(pic))
    calls=[]
    def chat(p,images,trace_kind):
        calls.append((trace_kind,p,images))
        return {'selected':[{'mask_id':9}]} if trace_kind=='native_cue_select' else base_answer(ownership='adjacent_only')
    a.vlm.chat_json=chat
    tick(a,0)
    assert len(calls)==2 and calls[-1]==('native_cue_appearance',prompt,images)
    assert a._held[cid]['advice']=='REJECT' and a._proposal_queue[cid]['status']=='pending'
    receipt=a._tool_commit_candidates([dict(candidate_id=cid,verdict='ACCEPT',reason='native independent decision')],goal)
    assert receipt['accepted_count']==1
    results+=['formal_queue_matches_fixed_review_prompt_and_all_three_image_bytes','advice_leaves_final_commit_to_native']
    return dict(passed=len(results),checks=results,paid_calls=0,real_habitat_episodes=0,
                scope='synthetic mask, official mapping and transport methods; no simulated response is a perception score')


if __name__=='__main__':
    if '--mapper-only' in sys.argv:
        print(json.dumps(actual_pick(synthetic_mask())));sys.exit(0)
    result=run();Path(__file__).with_name('interface_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
