"""Exercise the actual POST adapter with a local stub and check real service startup without a paid call."""
import http.client
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from urllib.parse import urlsplit

import review_transport as t


def main():
    sys.path.insert(0,str(t.RUNTIME))
    import gateway
    def call(url, *, method="GET", body=None, token="test-only"):
        parsed=urlsplit(url)
        conn=http.client.HTTPConnection(parsed.hostname,parsed.port,timeout=3)
        try:
            conn.request(method, parsed.path, json.dumps(body).encode() if body else None,
                         {"Authorization": "Bearer "+token, "Content-Type":"application/json"})
            resp=conn.getresponse()
            return resp.status,json.loads(resp.read())
        finally:
            conn.close()
    class LocalTestPool:
        context=threading.local()
        def __init__(self):
            self.received=[]
        def dispatch(self,messages,options,at,limiter):
            self.received.append((self.context.review_kind,messages,options))
            return {"model":t.MODEL,"choices":[{"message":{"content":"{}"}}]}
    mock=LocalTestPool()
    ready=threading.Event();ports=[]
    def capture(port,server):
        ports.extend((port,server))
        ready.set()
    thread=threading.Thread(target=t.run_server,args=(gateway,mock,"test-only",lambda _:None,capture))
    thread.start()
    assert ready.wait(5)
    port,server=ports
    payload={"model":t.MODEL,"messages":[{"role":"user","content":"local regression only"}],
             "temperature":0,"max_tokens":300}
    try:
        for kind in t.KINDS:
            url=f"http://127.0.0.1:{port}/{kind}/v1/chat/completions"
            assert call(url,method="POST",body=payload)[0]==200
            assert mock.received[-1]==(kind,payload["messages"],{"temperature":0,"max_tokens":300})
        assert call(url,method="POST",body=payload,token="unrecognized")[0]==401
        assert call(url,method="POST",body=dict(payload,model="wrong"))[0]==400
        assert call(url.replace(kind,"decision"),method="POST",body=payload)[0]==404
        assert len(mock.received)==4
    finally:
        server.shutdown();thread.join(5)
    client=SimpleNamespace(api_url="original",model=t.MODEL,timeout=480)
    policy=SimpleNamespace(vlm=client)
    def simulate(obs,job,kind,prompt,images):
        if kind=="native_pending_identity":
            raise ValueError("stub exception")
        return client.api_url
    policy._chat=simulate
    assert t.attach_review_transport(policy) is policy
    adapter=policy._project_review_transport
    try:
        assert policy._chat(None,None,"decision","",[])=="original" and adapter.child is None
        private_url=policy._chat(None,None,"native_cue_appearance","",[])
        assert private_url.endswith("/native_cue_appearance/v1") and client.api_url=="original"
        assert call(f"http://127.0.0.1:{adapter.port}/health")[0]==200
        try: policy._chat(None,None,"native_pending_identity","",[])
        except ValueError: pass
        else: raise AssertionError("lost exception")
        assert client.api_url=="original"
    finally:adapter.close()
    print("Four review types, exact payload, fixed model, private authorization, unmodified native routing, "
          "production service readiness, error cleanup and shutdown passed. Paid upstream calls: 0.")


if __name__=="__main__":
    main()
