# SPDX-License-Identifier: AGPL-3.0-only
"""Interactive particle picker on local micrographs."""
import argparse
from source_access import offer_source
from concurrent.futures import ThreadPoolExecutor
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import sys
import webbrowser
from urllib.parse import parse_qs, urlsplit

import torch

import model_http
from teach_local import FolderPicker, local_source
from teach_session import ROOT, TeachingRoom, Source


class Handler(BaseHTTPRequestHandler):
    def send(self,content,mime='application/json',status=200):
        if mime=='application/json':
            content = json.dumps(content,allow_nan=False,separators=(',',':')).encode()
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(content)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' data: blob:; "
                         "script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                         "base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        self.end_headers()
        try:
            self.wfile.write(content)
        except (ConnectionResetError,BrokenPipeError):
            pass

    def valid_origin(self):
        host = self.headers.get('Host')
        port = self.server.server_port
        if host not in (f'127.0.0.1:{port}',f'localhost:{port}'):
            return False
        origin = self.headers.get('Origin')
        return origin=='http://'+host or (self.command=='GET' and origin is None)

    @offer_source
    def do_GET(self):
        if not self.valid_origin():
            return self.send_error(403)
        parsed = urlsplit(self.path)
        path = parsed.path
        if path=='/':
            self.send_response(302)
            self.send_header('Location','/teach')
            self.end_headers()
            return
        if path=='/teach':
            return self.send((ROOT/'teach_review.html').read_bytes(),'text/html; charset=utf-8')
        if path not in ('/api/teach','/api/teach/image','/api/teach/state'):
            return self.send_error(404)
        try:
            args = parse_qs(parsed.query,strict_parsing=True,max_num_fields=6)
            if any(len(v)!=1 for v in args.values()):
                raise ValueError('Repeated parameter')
            self.send(*self.server.pool.submit(self.server.teaching.read,path,args).result())
        except (KeyError,TypeError,ValueError,OSError,OverflowError) as exc:
            self.send(dict(error=str(exc)),status=400)

    def do_POST(self):
        if self.path.partition('?')[0] in (model_http.IMPORT, model_http.EXPORT):
            return model_http.post_model(self)
        if not self.valid_origin() or self.headers.get_content_type()!='application/json':
            return self.send_error(403)
        if self.path not in ('/api/teach/edit','/api/teach/score','/api/teach/similar','/api/teach/folder'):
            return self.send_error(404)
        try:
            n = int(self.headers.get('Content-Length','0'))
            if not 0<n<=(262144 if self.path=='/api/teach/edit' else 8192):
                raise ValueError('Invalid request size')
            req = json.loads(self.rfile.read(n))
            if not isinstance(req,dict):
                raise ValueError('Expected an object')
            room,pool = self.server.teaching,self.server.pool
            if self.path=='/api/teach/folder':
                if not room.folder_picker:
                    return self.send_error(403)
                # Never hold the scoring/annotation worker during a native dialog.
                data = self.server.folders.handle(req)
                if isinstance(data,Source):
                    data = pool.submit(room.register,data).result()
            elif self.path=='/api/teach/score':
                data = room.http_score(req,pool,getattr(self.server,'trainer',None))
            elif self.path=='/api/teach/similar':
                data = room.http_similarity(req,pool)
            else:
                data = pool.submit(room.post,self.path,req).result()
            self.send(data)
        except (KeyError,TypeError,ValueError,OSError,RuntimeError,OverflowError) as exc:
            self.send(dict(error=str(exc)),status=400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8782)
    parser.add_argument('--device',choices=['cpu','cuda','mps'],
                        help='Uses MPS when available on Apple silicon, otherwise CPU.')
    parser.add_argument('--journals',type=Path)
    parser.add_argument('--open',action='store_true')
    parser.add_argument('--prepare-yolo',action='store_true',
                        help='Download or verify the optional YOLO11n weights and exit')
    parser.add_argument('--folder',type=Path,help='Folder of aligned micrographs, one image per file')
    parser.add_argument('--denoised-folder',type=Path,help='Optional counterparts with matching names and sampling')
    parser.add_argument('--pixel-size',type=float,help='Original Å/px, overrides header values')
    parser.add_argument('--diameter',type=float,help='Particle diameter in Å')
    parser.add_argument('--training',type=int,default=1,help='First N files in filename order')
    args = parser.parse_args()
    from teach_yolo import resolve_device
    try:
        args.device = resolve_device(args.device, local=True)
    except ValueError as exc:
        parser.error(str(exc))
    os.umask(0o077)
    if args.prepare_yolo:
        from teach_yolo import prepare_weights
        try:
            print(f'Verified YOLO11n weights at {prepare_weights()}')
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        return
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    torch.set_num_threads(3)
    if not args.folder and (args.denoised_folder or args.pixel_size is not None or
                            args.diameter is not None or args.training!=1):
        parser.error('Specify --folder to use local micrograph options')
    if args.journals is None:
        args.journals = Path.home()/'.local/share/live-picker/teaching'
    args.journals.mkdir(parents=True,exist_ok=True)
    room = TeachingRoom(journals=args.journals,device=args.device,studies=not args.folder,
                        folder_picker=sys.platform=='darwin')
    if args.folder:
        try:
            room.register(local_source(args.folder,args.journals,args.diameter,args.pixel_size,
                                       args.training,args.denoised_folder))
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
    if not room.catalog()['samples'] and not room.folder_picker:
        parser.error('Specify --folder and --diameter to open your own micrographs')
    with (args.journals/'server.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another teaching server is editing these annotations')
        with (ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as s,
              ThreadPoolExecutor(1) as pool, ThreadPoolExecutor(1) as trainer):
            s.pool = pool
            s.trainer = trainer
            s.teaching = room
            s.folders = FolderPicker(args.journals)
            url = f'http://127.0.0.1:{s.server_port}/teach'
            print(url,flush=True)
            if args.open:
                webbrowser.open(url)
            try:
                s.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__=='__main__':
    main()
