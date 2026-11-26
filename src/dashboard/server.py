import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()
import argparse
import json
import socket
import secrets
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from adapter import HousingAdapter
from jobs import JobManager
from range_jobs import RangeAdapter
from estimator import PropertyEstimator

class LocalHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False
    def server_bind(self):
        # Windows SO_REUSEADDR can let two old/new servers occupy the same port.
        if hasattr(socket,'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        super().server_bind()

class Handler(BaseHTTPRequestHandler):
    def __init__(self,*a,adapter,jobs,range_jobs,estimator,shutdown_token=None,**kw):
        self.adapter=adapter; self.jobs=jobs;self.range_jobs=range_jobs;self.estimator=estimator;self.shutdown_token=shutdown_token
        super().__init__(*a,**kw)
    def log_message(self,*a): pass
    def respond(self,data,status=200,ctype='application/json; charset=utf-8'):
        body=json.dumps(data,ensure_ascii=False,allow_nan=False).encode() if isinstance(data,(dict,list)) else data
        self.send_response(status); self.send_header('Content-Type',ctype); self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store'); self.send_header('X-Content-Type-Options','nosniff'); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        url=urlparse(self.path); args=parse_qs(url.query)
        try:
            if url.path=='/api/estimate/options':return self.respond(self.estimator.describe())
            if url.path=='/api/options': return self.respond(self.adapter.describe())
            if url.path=='/api/range/job':return self.respond(self.range_jobs.poll(args['token'][0]))
            if url.path=='/api/range/plot':return self.respond(self.range_jobs.adapter.plot(args['run_id'][0],args.get('kind',['interval'])[0]))
            if url.path=='/api/range/saved':return self.respond(self.range_jobs.adapter.saved({k:v[0] for k,v in args.items()}))
            if url.path=='/api/job': return self.respond(self.jobs.poll(args['token'][0]))
            if url.path=='/api/record': return self.respond(self.adapter.record(args['raw_id'][0],args['scheme'][0]))
            name={'/':'index.html','/presentation':'index.html','/research':'index.html','/estimate':'index.html','/help':'v2-help.html','/v2.css':'v2.css','/charts-v2.js':'charts-v2.js','/v2-ui.js':'v2-ui.js','/estimate.js':'estimate.js','/viewport.js':'viewport.js','/app.js':'app.js','/style.css':'style.css','/export.js':'export.js','/map.js':'map.js','/range.js':'range.js','/prediction.js':'prediction.js'}.get(url.path)
            if not name: return self.respond({'error':'不存在'},404)
            mime={'html':'text/html','css':'text/css','js':'text/javascript'}[name.split('.')[-1]]
            self.respond((Path(__file__).parent/'static'/name).read_bytes(),ctype=mime+'; charset=utf-8')
        except (ValueError,KeyError) as e: self.respond({'error':str(e)},400)
        except Exception: self.respond({'error':'服务异常，请查看本地日志'},500)
    def do_POST(self):
        # Only this local UI may send requests; no cross-origin writes or task actions.
        origin=self.headers.get('Origin')
        if origin and origin not in ('http://'+self.headers.get('Host',''),): return self.respond({'error':'拒绝跨来源请求'},403)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=16384: raise ValueError('请求大小无效')
            body=json.loads(self.rfile.read(size))
            if self.path=='/api/shutdown':
                if not self.shutdown_token or not secrets.compare_digest(str(body.get('token','')),self.shutdown_token):return self.respond({'error':'关闭令牌无效'},403)
                self.respond({'status':'stopping'});threading.Thread(target=self.server.shutdown,daemon=True).start();return
            if self.path=='/api/estimate':return self.respond(self.estimator.predict(body.get('property',{})))
            if self.path=='/api/range/job':return self.respond(self.range_jobs.start(body.get('query',{}),body.get('retry',False)))
            if self.path=='/api/range/cancel':return self.respond(self.range_jobs.cancel(body['token']))
            if self.path=='/api/job': return self.respond(self.jobs.start(body.get('query',{}),body.get('retry',False)))
            if self.path=='/api/cancel': return self.respond(self.jobs.cancel(body['token']))
            self.respond({'error':'不存在'},404)
        except (ValueError,KeyError,TypeError) as e: self.respond({'error':str(e)},400)
        except Exception: self.respond({'error':'估价服务异常，请查看本地日志或检查模型文件'},500)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--port',type=int,default=8795)
    p.add_argument('--root',default=str(Path(__file__).resolve().parent.parent))
    p.add_argument('--test-delay',type=float,default=0); p.add_argument('--test-fail-once',action='store_true')
    p.add_argument('--shutdown-token',default=None)
    a=p.parse_args(); adapter=HousingAdapter(a.root,a.test_delay,a.test_fail_once); jobs=JobManager(adapter)
    range_jobs=JobManager(RangeAdapter(adapter),workers=1)
    server=LocalHTTPServer(('127.0.0.1',a.port),partial(Handler,adapter=adapter,jobs=jobs,range_jobs=range_jobs,estimator=PropertyEstimator(adapter),shutdown_token=a.shutdown_token))
    print(f'苏州房价实验 http://127.0.0.1:{a.port}/presentation',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close(); jobs.close();range_jobs.close()
if __name__=='__main__': main()
