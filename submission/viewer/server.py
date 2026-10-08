"""Loopback-only HTTP service; serves the preserved editor and project APIs."""
from __future__ import annotations

import http.server
import io
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, unquote, urlsplit
import webbrowser

from core import Project, Conflict, composite, overlay, atlas_overlay, canonical, safe_id, load_json

WEB = Path(__file__).resolve().parent/'web'
MAX_JSON_BYTES = 64*1024*1024


def serve(root, port=8766, open_browser=False):
    project = Project(root)
    config_revision = (project.root/'project.json').read_bytes()

    class Handler(http.server.BaseHTTPRequestHandler):
        server_version = 'ScrollLabelStudio/1.0'

        def response(self, status, payload, content_type='application/json', revision=None):
            if isinstance(payload,dict): payload = canonical(payload)
            self.send_response(status)
            self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(payload)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Referrer-Policy','same-origin')
            self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            if revision:
                self.send_header('X-Annotation-SHA256',revision)
                self.send_header('ETag','"'+revision+'"')
            self.end_headers()
            if self.command != 'HEAD': self.wfile.write(payload)

        def png(self,path):
            self.response(200,path.read_bytes(),'image/png')

        def body(self):
            length = int(self.headers.get('Content-Length','0'))
            if not 0 < length <= MAX_JSON_BYTES:
                raise ValueError('Invalid request size')
            def reject(value): raise ValueError('Non-finite JSON number')
            return json.loads(self.rfile.read(length),parse_constant=reject)

        def dispatch(self):
            try:
                # Prevent a stale editor from writing into a changed project/round.
                if (project.root/'project.json').read_bytes() != config_revision:
                    raise Conflict('Project configuration changed; restart the server and reload the viewer')
                host = self.headers.get('Host','')
                allowed = {f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
                if host not in allowed:
                    self.response(403,dict(error='Use the loopback viewer URL'))
                    return
                origin = self.headers.get('Origin')
                if origin and origin not in {f'http://{h}' for h in allowed}:
                    self.response(403,dict(error='Cross-origin requests are not allowed'))
                    return
                parts = urlsplit(self.path)
                path = unquote(parts.path)
                method = 'GET' if self.command == 'HEAD' else self.command
                if path == '/api/labeling-crops/manifest' and method=='GET':
                    self.response(200,project.manifest())
                    return
                tokens = path.strip('/').split('/')
                if len(tokens) in [5,6] and tokens[:2] == ['api','labeling-crops'] and method=='GET':
                    kind = tokens[2]
                    cid = safe_id(tokens[-1].removesuffix('.png'))
                    sid = safe_id(tokens[-2])
                    project.crop(sid,cid)
                    query = parse_qs(parts.query)
                    if kind=='raw' and len(tokens)==5:
                        get = lambda k,default: int(query.get(k,[default])[0])
                        self.png(composite(project,sid,cid,get('start',0),get('end',0),query.get('method',['max'])[0],get('window',255)))
                    elif kind == 'atlas-overlay' and len(tokens)==6:
                        self.png(atlas_overlay(project,safe_id(tokens[3]),sid,cid,query.get('mode',['overlay'])[0],query.get('stretch',['model'])[0]))
                    elif kind in {'probability','prediction-overlay'} and len(tokens)==6:
                        fid = safe_id(tokens[3])
                        if kind=='probability': self.png(project.prediction_path(fid,sid,cid))
                        else: self.png(overlay(project,fid,sid,cid,int(query.get('threshold',['5'])[0])))
                    else: self.response(404,dict(error='Unknown crop endpoint'))
                    return
                if len(tokens) in [3,4] and tokens[:2] in [['api','review-labels'],['api','labels']]:
                    sid = safe_id(tokens[2])
                    if sid not in project.segments: raise KeyError('Unknown segment')
                    if method=='GET' and len(tokens)==3:
                        with project.locked(sid):
                            value,revision = project.annotation(sid)
                        self.response(200,value,revision=revision)
                        return
                    if self.headers.get('X-Label-Set-ID') != project.config['label_set_id']:
                        raise Conflict('Label set changed; reload before saving')
                    if method=='PUT' and len(tokens)==3:
                        expected = self.headers.get('If-Match','').strip('"')
                        if not re.fullmatch('[0-9a-f]{64}',expected):
                            self.response(428,dict(error='Save requires the loaded annotation revision'))
                            return
                        result = project.save(sid,self.body(),expected)
                        self.response(200,result,revision=result['annotation_sha256'])
                        return
                    if method=='POST' and len(tokens)==4 and tokens[3] in ['export','export-background']:
                        result = project.export(sid,self.body().get('annotation_sha256'))
                        self.response(200,result)
                        return
                    if method=='POST' and len(tokens)==4 and tokens[3]=='readiness':
                        value = self.body()
                        result = project.readiness(sid, safe_id(value.get('crop_id')),
                                                   value.get('annotation_sha256'))
                        self.response(200,result)
                        return
                    self.response(405,dict(error='Unsupported label action'))
                    return
                if method=='GET':
                    if path.startswith('/assets/'):
                        relative = path[len('/assets/'):]
                        allowed_paths = {r['path'] for r in project.config.get('reference_labels',[])}
                        if relative not in allowed_paths: raise KeyError('Unknown reference image')
                        self.png(project.file(relative))
                        return
                    name = 'labeling-viewer-6000.html' if path in ['/','/index.html'] else path.lstrip('/')
                    if name not in {p.name for p in WEB.iterdir() if p.is_file()}:
                        raise KeyError('Unknown page')
                    content_type = {'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8'}[Path(name).suffix]
                    self.response(200,(WEB/name).read_bytes(),content_type)
                    return
                self.response(405,dict(error='Unsupported method'))
            except Conflict as error:
                self.response(409,dict(error=str(error)))
            except (KeyError,FileNotFoundError,StopIteration) as error:
                self.response(404,dict(error=f'Asset or segment not found: {error}'))
            except (ValueError,TypeError,IndexError) as error:
                self.response(400,dict(error=str(error)))
            except BrokenPipeError:
                pass
            except Exception as error:
                self.response(500,dict(error=str(error)))

        do_GET = dispatch
        do_HEAD = dispatch
        do_PUT = dispatch
        do_POST = dispatch

        def log_message(self,fmt,*args):
            if args and str(args[1] if len(args)>1 else '').startswith(('4','5')):
                super().log_message(fmt,*args)

    class Server(http.server.ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    with Server(('127.0.0.1',port),Handler) as server:
        url = f'http://127.0.0.1:{server.server_port}/labeling-viewer-6000.html'
        print(f'{project.config["title"]} · {project.config["label_set_id"]}\n{url}\nLabels: {project.label_root()}',flush=True)
        if open_browser: webbrowser.open(url)
        try: server.serve_forever()
        except KeyboardInterrupt: pass
