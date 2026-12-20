# SPDX-License-Identifier: AGPL-3.0-only
"""Private browser interface for specimen training, batch inference and CryoSPARC."""
import argparse
from source_access import offer_source
from concurrent.futures import ThreadPoolExecutor
import fcntl
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import signal
import tempfile
import sys
from zipfile import BadZipFile
from socketserver import ThreadingUnixStreamServer
from urllib.parse import parse_qs, urlsplit

import torch

from app import Handler
from encoders import ENCODERS
from model import ROOT
import model_http
from real_picker import read_json
from sample_hub import EncoderUnavailable, Hub, name_of
from teach_session import TeachingRoom


class SampleHandler(Handler):
    def end_headers(self):
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        super().end_headers()

    @offer_source
    def do_GET(self):
        if not self.valid_origin():
            return self.send_error(403)
        parsed = urlsplit(self.path)
        path = parsed.path
        server,hub = self.server,self.server.hub
        if path in ('/','/review'):
            if path=='/review' and (not hub.sample or not hub.sample.review_available):
                self.send_response(302)
                self.send_header('Location','/')
                self.end_headers()
                return
            page = 'sample_hub.html' if path=='/' else 'review.html'
            return self.send((ROOT/page).read_bytes(),'text/html; charset=utf-8')
        try:
            thumbnail = re.fullmatch(r'/api/gallery/([0-9a-f]{32})\.jpg',path)
            if thumbnail:
                try:
                    return self.send(hub.gallery.thumbnail(thumbnail[1]),'image/jpeg')
                except (BrokenPipeError,ConnectionResetError):
                    return
            if path=='/api/defocus':
                args = parse_qs(parsed.query,strict_parsing=True,max_num_fields=1)
                return self.send(hub.defocus(name_of(args['sample'][0])))
            if path=='/teach':
                return self.send((ROOT/'teach_review.html').read_bytes(),'text/html; charset=utf-8')
            if path in ('/api/teach','/api/teach/state','/api/teach/image'):
                args = parse_qs(parsed.query,strict_parsing=True,max_num_fields=6)
                payload,mime = server.pool.submit(server.teaching.read,path,args).result()
                return self.send(payload,mime)
            filaments = hub.filaments or getattr(server,'filaments',None)
            if path=='/api/hub':
                return self.send(dict(server.pool.submit(hub.status).result(),filaments=filaments is not None,
                                          filament_join=True))
            if filaments is not None:
                if path=='/filaments':
                    return self.send((ROOT/'filament_review.html').read_bytes(),'text/html; charset=utf-8')
                args = parse_qs(parsed.query,strict_parsing=True,max_num_fields=4)
                def read_review():
                    if filaments is not (hub.filaments or getattr(server,'filaments',None)):
                        raise ValueError('The filament sample changed. Reopen it from Home.')
                    if 'sample' in args and args['sample']!=[filaments.config.get('sample')]:
                        raise ValueError('Reopen the original filament sample from Home.')
                    if path!='/api/filaments' or 'review' in args or 'cursor' in args:
                        if args.get('review')!=[filaments.identity]:
                            raise ValueError('This review belongs to a different sample. Reopen it from Home.')
                    if path=='/api/filaments':
                        if 'cursor' in args:
                            return filaments.state(cursor=args['cursor'][0])
                        return filaments.state()
                    if path=='/api/filaments/ridge':
                        return filaments.ridge_display({k:int(args[k][0]) for k in ('field','version')})
                    if args.get('version')!=[str(filaments.version)]:
                        raise ValueError('The review changed. Reload before downloading.')
                    return filaments.export()
                if path in ('/api/filaments','/api/filaments/ridge'):
                    return self.send(server.pool.submit(read_review).result())
                if path=='/api/filaments/export':
                    content = server.pool.submit(read_review).result()
                    self.send_response(200)
                    data = json.dumps(content,allow_nan=False,separators=(',',':')).encode()
                    self.send_header('Content-Type','application/json')
                    self.send_header('Content-Disposition','attachment; filename="reviewed-filaments.json"')
                    self.send_header('Content-Length',str(len(data)))
                    self.send_header('Cache-Control','no-store')
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if re.fullmatch(r'/filaments/image/[0-9]{1,4}\.jpg',path):
                    # Review images stay fixed across edits, but another sample may
                    # have an identically named JPEG with the same dimensions.
                    if args.get('review')!=[filaments.identity]:
                        raise ValueError('The filament image changed. Reopen the original sample.')
                    return self.send((filaments.folder/Path(path).name).read_bytes(),'image/jpeg')
            sample = hub.sample
            if sample is None:
                raise ValueError('Open a sample first')
            query = parse_qs(parsed.query,strict_parsing=True,max_num_fields=4)
            def val(key):
                return query[key][0]
            if path=='/api/relion-download':
                import relion_export
                name = name_of(val('name'))
                with hub.lock:
                    if (sample is not hub.sample or sample.real.name!=val('sample')
                            or hub.runs[name]['status']!='completed' or not hub.runs[name].get('relion_output')):
                        raise ValueError('Open the matching completed RELION run.')
                    directory = sample.real/'runs'/name/'relion'
                with tempfile.TemporaryFile() as stream:
                    relion_export.archive(directory,stream)
                    self.send_response(200)
                    self.send_header('Content-Type','application/zip')
                    self.send_header('Content-Disposition',f'attachment; filename="{sample.real.name}-{name}.zip"')
                    self.send_header('Content-Length',str(stream.seek(0,2)))
                    self.send_header('Cache-Control','no-store')
                    self.end_headers()
                    stream.seek(0)
                    shutil.copyfileobj(stream,self.wfile)
                return
            if path=='/api/download':
                name = name_of(val('name'))
                with hub.lock:
                    if (sample is not hub.sample or query.get('sample')!=[sample.real.name]
                            or hub.runs[name]['status']!='completed'):
                        raise ValueError('Open the matching completed run to download its picks.')
                    src = sample.real/'runs'/name/'picks.jsonl'
                with src.open('rb') as stream:
                    self.send_response(200)
                    self.send_header('Content-Type','application/x-ndjson')
                    self.send_header('Content-Disposition',f'attachment; filename="{name}.jsonl"')
                    self.send_header('Content-Length',str(src.stat().st_size))
                    self.send_header('Cache-Control','no-store')
                    self.end_headers()
                    shutil.copyfileobj(stream,self.wfile)
                return
            if hub.filaments:
                raise ValueError('Open Trace & train for the active filament sample.')
            if path=='/api/picks':
                result = server.pool.submit(sample.export,int(val('version')),query.get('unreviewed')==['1']).result()
                return self.send(result)
            if path=='/api/state':
                return self.send(server.pool.submit(sample.state).result())
            if path=='/api/training':
                return self.send(server.pool.submit(sample.training).result())
            if path=='/api/preview':
                return self.send(server.pool.submit(sample.preview,int(val('version')),float(val('threshold')),val('mode')).result())
            image = re.fullmatch(r'/real/([0-9]{1,3})-(raw|low|denoised)\.jpg',path)
            if image:
                jpeg = server.pool.submit(sample.review_jpeg,int(image[1]),image[2]).result()
                return self.send(jpeg,'image/jpeg')
            return self.send_error(404)
        except (KeyError,ValueError,FileNotFoundError) as exc:
            self.send(dict(error=str(exc)),status=400)

    def do_POST(self):
        if self.path.partition('?')[0] in (model_http.IMPORT, model_http.EXPORT):
            return model_http.post_model(self)
        host = self.headers.get('Host','')
        if (not self.valid_origin() or self.headers.get('Origin')!='http://'+host
                or self.headers.get_content_type()!='application/json'):
            return self.send_error(403)
        filament_post = self.path in ('/api/filaments','/api/filaments/trace')
        teach_post = self.path in ('/api/teach/edit','/api/teach/score','/api/teach/similar','/api/teach/import-preview')
        if not filament_post and not teach_post and self.path not in ('/api/hub','/api/edit','/api/refine'):
            return self.send_error(404)
        try:
            n = int(self.headers.get('Content-Length','0'))
            limit = 8*1024**2 if self.path=='/api/teach/edit' else (262144 if filament_post else 8192)
            if not 0<n<=limit:
                raise ValueError('Invalid request size')
            event = json.loads(self.rfile.read(n))
            if not isinstance(event,dict):
                raise ValueError('Expected an object')
            if n>262144 and event.get('op')!='import':
                raise ValueError('Invalid request size')
            server,hub = self.server,self.server.hub
            if self.path=='/api/hub' and event.get('action') in ('projects','relion_jobs','production_gpus'):
                # Project listings can be slow. Keep the picker responsive to typed IDs.
                return self.send(hub.handle(event))
            if self.path=='/api/teach/import-preview':
                return self.send(server.teaching.http_import(event,server.pool))
            if self.path=='/api/teach/score':
                return self.send(server.teaching.http_score(event,server.pool,getattr(server,'trainer',None)))
            if self.path=='/api/teach/similar':
                return self.send(server.teaching.http_similarity(event,server.pool))
            def dispatch():
                if teach_post:
                    if hub.filaments or hub.busy or hub.training():
                        raise ValueError('Wait for the current operation to finish or pause the run.')
                    return server.teaching.post(self.path,event)
                if filament_post:
                    filaments = hub.filaments or getattr(server,'filaments',None)
                    if not filaments:
                        raise ValueError('No filament dataset is open')
                    if hub.busy:
                        raise ValueError('Wait for the current operation.')
                    if event.pop('review',None)!=filaments.identity:
                        raise ValueError('The filament sample changed. Reopen it from Home.')
                    if self.path.endswith('/trace'):
                        return filaments.preview(event)
                    return filaments.edit(event,server.trainer,server.pool)
                if self.path=='/api/hub':
                    if event.get('action') in ('launch','probe_run') and event.get('encoder') not in ('filament','yolo'):
                        raise ValueError('New runs use YOLO. Reload the picker and preview the current model.')
                    return hub.handle(event)
                if not hub.sample or hub.busy or hub.filaments:
                    raise ValueError('Wait for the current operation to finish or pause the run.')
                if self.path=='/api/refine':
                    raise ValueError('New fits use YOLO. Open Train & preview in the sample hub.')
                return hub.sample.edit(event)
            return self.send(server.pool.submit(dispatch).result())
        except (KeyError,TypeError,ValueError,RuntimeError,OSError,OverflowError) as exc:
            self.send(dict(error=str(exc)),status=400)


def reopen_last(hub):
    """A stale pointer must not prevent access to the other saved samples."""
    pointer = hub.root/'.active'
    if not pointer.is_file():
        return
    try:
        hub.open(read_json(pointer))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError,
            RuntimeError, EOFError, OverflowError, BadZipFile, EncoderUnavailable) as exc:
        hub.sample, hub.runs = None, {}
        hub.error = ('Could not reopen the last sample. Choose a saved sample or create a new one. '
                     f'Check the sample folder and its saved files ({type(exc).__name__}).')


def main(*,room_class=TeachingRoom,instance_info=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'samples')
    p.add_argument('--port',type=int,default=8769)
    p.add_argument('--filaments',type=Path,help='Prepared local filament dataset and review journal')
    p.add_argument('--socket',type=Path,help='Private Unix socket for SSH forwarding from a remote installation')
    p.add_argument('--device',choices=['cpu','cuda','mps'],
                   help='Uses MPS when available on Apple silicon for local projects, otherwise CPU.')
    p.add_argument('--steps',type=int,default=320)
    p.add_argument('--encoder-packages',type=Path,help='Optional per-user directory with timm and safetensors')
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--cryosparc',action='store_true',help='Enable the credentialled CryoSPARC integration')
    p.add_argument('--instance-info',type=Path)
    p.add_argument('--relion-root',type=Path,help='Enable RELION under this project or projects folder')
    p.add_argument('--web-url',help='CryoSPARC web URL for links to connected jobs')
    p.add_argument('--import-dir',type=Path,help='Register a cs_bridge export as a sample')
    p.add_argument('--encoder-weights',type=Path,default=ROOT/'weights',
                   help='Directory of local DINO checkpoints (default: weights beside this script)')
    p.add_argument('--encoder',choices=ENCODERS,
                   help='Encoder for --import-dir (default: cnn for new samples)')
    p.add_argument('--name',default='sample')
    p.add_argument('--diameter',type=float,help='Particle diameter in Å for a local export')
    p.add_argument('--training',type=int,default=1)
    p.add_argument('--fields',type=int,default=8)
    p.add_argument('--seed',action='store_true',help='Use the first image’s reference centres as seeds')
    p.add_argument('--open',action='store_true')
    a = p.parse_args()
    from teach_yolo import resolve_device
    try:
        a.device = resolve_device(a.device, local=not a.cryosparc)
    except ValueError as exc:
        p.error(str(exc))
    if a.encoder_packages and a.encoder_packages.is_dir():
        # Keep the server's original Python packages first on the import path.
        sys.path.append(str(a.encoder_packages.expanduser().resolve()))
    if not 1<=a.steps<=100000 or not 1<=a.batch_size<=64:
        p.error('Invalid training steps or batch size')
    if a.encoder and not a.import_dir:
        p.error('--encoder requires --import-dir')
    os.umask(0o077)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    torch.set_num_threads(4)
    if a.device=='cuda':
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    a.root = a.root.expanduser().resolve()
    hub = Hub(a.root,device=a.device,steps=a.steps,connected=a.cryosparc,
              instance_info=instance_info or a.instance_info,batch_size=a.batch_size,encoder_weights=a.encoder_weights,
              relion_root=a.relion_root)
    if a.web_url:
        parsed=urlsplit(a.web_url)
        if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            p.error('Use the CryoSPARC web URL without credentials, query or fragment')
        hub.web_url=a.web_url
    lock = (a.root/'.server.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        p.error('A picker server already owns this sample folder')
    if a.encoder:
        try:
            hub.check_encoder(a.encoder)
        except ValueError as exc:
            p.error(str(exc))
    if a.import_dir and a.name not in hub.names():
        meta = read_json(a.import_dir/'manifest.json')
        diameter = a.diameter or meta.get('diameter_A')
        if not diameter:
            p.error('Set --diameter in Å')
        hub.install(dict(name=a.name,fields=a.fields,diameter_A=diameter,
                         training=a.training,seed=a.seed,encoder=a.encoder or 'cnn'),local=a.import_dir)
    elif a.import_dir:
        if a.encoder and read_json(a.root/a.name/'sample.json').get('encoder','cnn')!=a.encoder:
            p.error('This sample uses another encoder. Choose a new --name.')
        try:
            hub.open(a.name)
        except EncoderUnavailable as exc:
            p.error(str(exc))
    else:
        reopen_last(hub)
    filaments = None
    if a.filaments:
        from filament_session import FilamentSession
        folder = a.filaments.expanduser().resolve()
        filament_lock = (folder/'.filament.lock').open('a')
        try:
            fcntl.flock(filament_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('A picker server already owns this filament session')
        filaments = FilamentSession(folder,device=hub.interactive_device())
    if a.socket:
        if a.socket.parent.stat().st_mode & 0o077 or a.socket.parent.stat().st_uid!=os.getuid():
            p.error('The Unix socket needs a private directory owned by this user')
        srv = ThreadingUnixStreamServer(str(a.socket),SampleHandler)
        srv.server_port = a.port
    else:
        srv = ThreadingHTTPServer(('127.0.0.1',a.port),SampleHandler)
    try:
        with srv,ThreadPoolExecutor(max_workers=1) as pool,ThreadPoolExecutor(max_workers=1) as trainer:
            srv.hub,srv.pool,srv.trainer = hub,pool,trainer
            srv.teaching = room_class(device=hub.device,hub=hub)
            if filaments is not None:
                srv.teaching.filament_url='/filaments'
            srv.filaments = filaments
            url = f'http://127.0.0.1:{srv.server_port}/'
            print('Live picker',url,flush=True)
            if a.open:
                import webbrowser
                webbrowser.open(url+("filaments" if filaments else ""))
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                hub.paused.set()
    finally:
        hub.jobs.shutdown()
        if hub.neural_engine:
            hub.neural_engine.close()
        if a.socket:
            a.socket.unlink(missing_ok=True)


if __name__=='__main__':
    main()
