"""Versioned in-process and authenticated loopback perception API. No arbitrary file access."""
import argparse
import base64
import binascii
import hmac
import io
import json
import os
import re
from http.server import BaseHTTPRequestHandler,HTTPServer
from urllib.request import Request,build_opener,ProxyHandler,HTTPRedirectHandler
from urllib.error import HTTPError
import numpy as np
from PIL import Image

VERSION="perception.rpc.v1"
MAX_BYTES=4*1024*1024
MAX_PIXELS=1_048_576

def _json(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode("utf-8")
def _reject_constant(s):raise ValueError("Nonfinite JSON")
def _parse(data):
    return json.loads(data,parse_constant=_reject_constant)
def _image(value):
    if not isinstance(value,str) or len(value)>MAX_BYTES:raise ValueError("Bounded PNG base64 required")
    raw=base64.b64decode(value,validate=True)
    with Image.open(io.BytesIO(raw)) as im:
        if im.format!="PNG" or min(im.size)<8 or im.width*im.height>MAX_PIXELS:
            raise ValueError("PNG pixel budget exceeded")
        return np.asarray(im.convert("RGB")).copy()
def capabilities():
    return {"protocol":VERSION,"engine":ENGINE,"operations":sorted(_operations()),"max_request_bytes":MAX_BYTES,
            "max_image_pixels":MAX_PIXELS,"local_only":True,"execution_authorized":False}
def invoke(request):
    """Same contract for embedded calls and HTTP."""
    if not isinstance(request,dict) or set(request)!={"protocol","operation","payload"} or request["protocol"]!=VERSION or not isinstance(request["operation"],str) or not isinstance(request["payload"],dict):
        raise ValueError("Invalid RPC envelope")
    if len(_json(request))>MAX_BYTES:raise ValueError("Request budget exceeded")
    operation=request["operation"];payload=request["payload"]
    if operation=="capabilities":
        if payload:raise ValueError("Empty capability payload required")
        result=capabilities()
    else:
        ops=_operations()
        if operation not in ops:raise ValueError("Unknown operation")
        result=ops[operation](payload)
    reply={"protocol":VERSION,"engine":ENGINE,"operation":operation,"ok":True,"result":result,
           "execution_authorized":False}
    if len(_json(reply))>MAX_BYTES:raise ValueError("Response budget exceeded")
    return reply
def _token(token):
    if not isinstance(token,str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,128}",token):
        raise ValueError("Use a random URL-safe token of 32 to 128 characters")
    return token

def make_server(token,port=0):
    token=_token(token)
    if type(port) is not int or not 0<=port<=65535:raise ValueError("Invalid port")
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(5.)
        def log_message(self,*args):pass
        def reply(self,status,value):
            raw=_json(value)
            self.send_response(status);self.send_header("Content-Type","application/json")
            self.send_header("Cache-Control","no-store");self.send_header("Connection","close")
            self.send_header("Content-Length",str(len(raw)));self.end_headers()
            self.wfile.write(raw);self.close_connection=True
        def fail(self,status,code):self.reply(status,{"protocol":VERSION,"ok":False,"error":code})
        def do_POST(self):
            host="127.0.0.1:"+str(self.server.server_port)
            if self.headers.get("Host")!=host or self.headers.get("Origin") is not None:
                self.fail(403,"origin_not_allowed");return
            auth=self.headers.get("Authorization","")
            if not hmac.compare_digest(auth.encode("utf-8"),("Bearer "+token).encode()):
                self.fail(401,"unauthorized");return
            if self.path!="/v1/invoke":self.fail(404,"unknown_route");return
            if self.headers.get("Transfer-Encoding") or self.headers.get_content_type()!="application/json":
                self.fail(415,"invalid_content_type");return
            try:
                length=int(self.headers.get("Content-Length","-1"))
                if not 1<=length<=MAX_BYTES:raise ValueError()
            except ValueError:self.fail(413,"request_size");return
            try:
                raw=self.rfile.read(length)
                if len(raw)!=length:raise ValueError()
                result=invoke(_parse(raw))
            except (ValueError,TypeError,KeyError,IndexError,OverflowError,OSError,binascii.Error,RecursionError):
                self.fail(400,"invalid_request");return
            except Exception:
                self.fail(500,"engine_error");return
            self.reply(200,result)
    return HTTPServer(("127.0.0.1",port),Handler)

class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None

def call(port,token,operation,payload,*,timeout=30):
    _token(token)
    if type(port) is not int or not 1<=port<=65535:raise ValueError("Invalid port")
    raw=_json({"protocol":VERSION,"operation":operation,"payload":payload})
    if len(raw)>MAX_BYTES:raise ValueError("Request budget exceeded")
    req=Request("http://127.0.0.1:"+str(port)+"/v1/invoke",data=raw,
                headers={"Content-Type":"application/json","Authorization":"Bearer "+token},method="POST")
    # Never send local credentials through configured proxies.
    with build_opener(ProxyHandler({}),_NoRedirect()).open(req,timeout=timeout) as response:
        body=response.read(MAX_BYTES+1)
    if len(body)>MAX_BYTES:raise ValueError("Response budget exceeded")
    result=_parse(body)
    if result.get("protocol")!=VERSION or result.get("ok") is not True or result.get("operation")!=operation or result.get("engine")!=ENGINE or result.get("execution_authorized") is not False:raise ValueError("Unexpected response")
    return result
def self_test(count=10):
    """Real loopback stress probe; no physical accuracy or GPU claims."""
    import secrets,threading,time,statistics
    import cv2
    if type(count) is not int or not 1<=count<=1000:raise ValueError("Invalid sample count")
    buffer=io.BytesIO();Image.new("RGB",(128,128),(100,100,100)).save(buffer,format="PNG")
    image=base64.b64encode(buffer.getvalue()).decode("ascii")
    op="articulation.measure";payload={"points":[[1,0],[0,0],[0,1]],"joints":{"hinge":[0,1,2]}};expected="votra.articulation-measure.v1"
    token=secrets.token_urlsafe(32);times=[]
    with make_server(token) as server:
        t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
        try:
            port=server.server_port
            baseline=invoke({"protocol":VERSION,"operation":op,"payload":payload})
            assert baseline["result"]["schema"]==expected
            for i in range(count):
                start=time.perf_counter();result=call(port,token,op,payload)
                times.append((time.perf_counter()-start)*1000)
                if result!=baseline:raise RuntimeError("Unstable response")
            try:call(port,"z"*40,op,payload)
            except HTTPError as e:
                if e.code!=401:raise
            else:raise RuntimeError("Incorrect token accepted")
        finally:server.shutdown();t.join(5)
    return {"schema":"perception.sdk-benchmark.v1","engine":ENGINE,"operation":op,"requests":count,
            "p50_ms":float(statistics.median(times)),"p95_ms":float(np.percentile(times,95)),
            "requests_per_s":1000*count/max(sum(times),1e-9),"cpu_threads_opencv":cv2.getNumThreads(),
            "real_loopback":True,"gpu_benchmark":False,"physical_accuracy_verified":False}

def main():
    p=argparse.ArgumentParser();p.add_argument("--port",type=int,default=DEFAULT_PORT)
    p.add_argument("--self-test",action="store_true");p.add_argument("--samples",type=int,default=10)
    args=p.parse_args()
    if args.self_test:
        print(json.dumps(self_test(args.samples),allow_nan=False));return
    with make_server(os.environ.get("PERCEPTION_API_TOKEN",""),args.port) as server:
        server.serve_forever()
ENGINE="votra"
DEFAULT_PORT=18743

def _operations():
    from .optics import localized_optical_quality
    from .sensor_fusion import fuse
    from .articulation import measure
    return {"optical.quality":lambda p: localized_optical_quality(_image(p["image_png"])),
            "sensor.fuse":lambda p: fuse(p["first"],p["second"]),
            "articulation.measure":lambda p: {"schema":"votra.articulation-measure.v1","angles_deg":measure(p["points"],p["joints"]),"physical_angle_verified":False,"robot_control_authorized":False}}

if __name__=="__main__":main()
