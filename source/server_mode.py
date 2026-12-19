# SPDX-License-Identifier: AGPL-3.0-only
"""Multi-user gateway with a private HTTPS upstream or an opt-in lab IP listener."""
from collections import deque
import fcntl
import http.client
from http.server import BaseHTTPRequestHandler
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
from socketserver import ThreadingUnixStreamServer
import stat
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit

import server_auth
from lab_http import LabListener, settings as lab_settings
from server_ui import login_page, signed_page
from server_workers import Busy, Workers, private


COOKIE = '__Host-live-picker'
PAGES = {'/','/teach','/review','/filaments'}
SIGN_IN = {'/login', '/relion-login', '/relion-register'}
MAX_BODY = 16*1024**2
IMAGE = re.compile(rb'"(/(?:api/gallery/[0-9a-f]{32}|filaments/image/\d+|real/\d+-(?:raw|low|denoised))\.jpg)"')


def page_html(body, session, mount=b''):
    """A second login in the same browser must not redirect old tabs' edits."""
    tag = session.page.encode()
    prefix = mount+b'/s/'+tag
    body = body.replace(b'/api/', prefix+b'/api/')
    body = body.replace(b'live-picker.pause.',b'live-picker.pause.'+tag+b'.')
    body = body.replace(b'live-picker.species.',b'live-picker.species.'+tag+b'.')
    guard = b"""<script>
    (()=>{
      const api=window.fetch.bind(window);
      function leave(){location.replace('/');}
      window.fetch=async(...args)=>{
        const reply=await api(...args);
        if(reply.status===401)leave();
        return reply;
      };
      const verify=()=>api('"""+prefix+b"""/session',{cache:'no-store'})
        .then(r=>{if(r.status===401)leave();}).catch(()=>{});
      addEventListener('pageshow',e=>{if(e.persisted)verify();});
      document.addEventListener('visibilitychange',()=>{if(!document.hidden)verify();});
      setInterval(verify,30000);
    })();
    </script>"""
    body = body.replace(b'</head>',guard+b'</head>',1)
    body = signed_page(body,session.worker.auth['email']).replace(b'__PICKER_PAGE__',tag)
    if mount:
        body = body.replace(b'action="/logout"',b'action="'+mount+b'/logout"')
    return body


class GatewayLifecycle:
    request_queue_size = 64
    daemon_threads = True

    def handle_error(self, request, client_address):
        # Request lines, SDK errors and tracebacks may contain private data.
        print("A picker request failed.",file=sys.stderr,flush=True)

    def server_close(self):
        super().server_close()
        if hasattr(self,'finished'):
            self.finished.set()
            self.reaper.join()
            self.workers.close()
            if self.lab is None:
                Path(self.server_address).unlink(missing_ok=True)
            self.lock_file.close()
            del self.finished


class Gateway(GatewayLifecycle, ThreadingUnixStreamServer):
    pass


class LabGateway(GatewayLifecycle, LabListener):
    pass


class Handler(BaseHTTPRequestHandler):
    server_version = 'LivePicker'
    sys_version = ''
    timeout = 30

    def log_message(self,*args):
        pass

    def headers_for(self, status, mime, size=None, *, cookie=None, location=None, attachment=None):
        self.send_response(status)
        self.send_header('Content-Type',mime)
        if size is not None:
            self.send_header('Content-Length',str(size))
        self.send_header('Cache-Control','private, no-store')
        self.send_header('Referrer-Policy','same-origin')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "script-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        if cookie is not None:
            flags = '; Path=/picker/' if self.server.lab else '; Path=/; Secure'
            value = self.server.cookie_name+'='+cookie+flags+'; HttpOnly; SameSite=Strict'
            self.send_header('Set-Cookie',value if cookie else value+'; Max-Age=0')
        if location:
            self.send_header('Location',self.server.mount+location)
        if attachment:
            self.send_header('Content-Disposition',attachment)
        self.end_headers()

    def reply(self,status,body=b'',mime='text/plain; charset=utf-8',**kwargs):
        self.headers_for(status,mime,len(body),**kwargs)
        self.wfile.write(body)

    def login_screen(self,status=200,message='',*,mode='login'):
        gate = self.server
        choices = dict(relion='relion_root' in gate.workers.config,
                       relion_accounts=gate.relion_accounts,mode=mode)
        html = (gate.lab.page(gate.label,message,self.client_address[0],**choices) if gate.lab
                else login_page(gate.label,message,**choices))
        self.reply(status,html,'text/html; charset=utf-8')

    def sign_in(self, form, old, mode):
        gate = self.server
        local = mode != 'login'
        register = mode == 'relion-register'
        if local and (not gate.relion_accounts or (register and gate.relion_accounts != 'register')):
            return self.reply(404)
        peer = None
        if gate.lab:
            peer = self.client_address[0]
            try:
                form = gate.lab.open(form,peer,mode=mode)
            except ValueError:
                return self.login_screen(400,'The sign-in form expired or was invalid. Please sign in again.',mode=mode)
        if set(form)!={'email','password'} or any(len(v)!=1 for v in form.values()):
            raise ValueError()
        identity = form['email'][0].strip()
        key = local, identity.casefold()
        # Bound work even when an administrator forgets proxy rate limits.
        now = time.monotonic()
        with gate.limit_lock:
            attempts = gate.attempts
            while attempts and now-attempts[0][0]>60:
                attempts.popleft()
            if len(attempts)>=60 or sum(a==key for _,a in attempts)>=6:
                return self.login_screen(429,'Too many sign-in attempts. Try again in a minute.',mode=mode)
            attempts.append((now,key))
        if not gate.signins.acquire(blocking=False):
            return self.login_screen(503,'Sign-in is busy. Try again shortly.',mode=mode)
        try:
            if local:
                check = gate.accounts.create if register else gate.accounts.authenticate
                try:
                    auth = check(identity,form.pop('password')[0])
                except ValueError as exc:
                    return self.login_screen(400,str(exc),mode=mode)
                except PermissionError:
                    message = ('That username is unavailable. Choose another or sign in.' if register else
                               'Check your RELION username and password.')
                    return self.login_screen(401,message,mode=mode)
            else:
                try:
                    auth = server_auth.authenticate(gate.cs_url,identity,form.pop('password')[0])
                except RuntimeError:
                    return self.login_screen(401,'Sign-in failed. Check your CryoSPARC credentials or contact your administrator.')
            try:
                cookie = gate.workers.attach(auth,old,peer=peer)
            except Busy:
                prefix = 'Account created. ' if register else ''
                return self.login_screen(503,prefix+'All picker workers are in use. Try signing in again shortly.',
                                         mode='relion-login' if local else 'login')
        finally:
            gate.signins.release()
        self.reply(303,cookie=cookie,location='/')

    def proxy(self, session, target, body, mime):
        with session.worker.request(self.command,target,body,mime) as response:
            content_type = response.getheader('Content-Type','application/octet-stream')
            if response.status==302:
                return self.reply(302,location='/')
            if response.status>=500:
                raise RuntimeError()
            if content_type.startswith('text/html'):
                if response.status!=200 or target.partition('?')[0] not in PAGES:
                    return self.reply(404)
                data = page_html(response.read(),session,self.server.mount.encode())
                return self.reply(200,data,content_type)
            if content_type.startswith('application/json'):
                data = response.read()
                if b'.jpg"' in data:
                    data = IMAGE.sub(lambda m:b'"'+self.server.mount.encode()+b'/s/'+session.page.encode()+m[1]+b'"',data)
                return self.reply(response.status,data,content_type)
            self.headers_for(response.status,content_type,response.getheader('Content-Length'),
                             attachment=response.getheader('Content-Disposition'))
            shutil.copyfileobj(response,self.wfile,length=256*1024)

    def dispatch(self):
        gate = self.server
        post = self.command=='POST'
        origins = self.headers.get_all('Origin',[])
        if (self.headers.get_all('Host')!=[gate.host]
                or ((post or origins) and origins!=[gate.site])
                or 'Transfer-Encoding' in self.headers or 'Content-Encoding' in self.headers
                or not self.path.startswith('/') or '\\' in self.path or '#' in self.path):
            return self.reply(403)
        path = self.path.partition('?')[0]
        if not post and path in ('/source.zip','/license'):
            from source_access import _SOURCE, _LICENSE
            if path=='/license':
                return self.reply(200,_LICENSE)
            return self.reply(200,_SOURCE,'application/zip',attachment='attachment; filename="live-picker-source.zip"')
        # Restrict the HTTP cookie to our path. Browsers share cookies across
        # ports, including with CryoSPARC on the same workstation.
        if gate.lab:
            if not post and path in PAGES|{'/login'}:
                return self.reply(302,location=self.path)
            if not path.startswith(gate.mount+'/'):
                return self.reply(404)
            self.path = self.path[len(gate.mount):]
            path = self.path.partition('?')[0]
        cookie = ''
        cookies = self.headers.get_all('Cookie',[])
        if len(cookies)>1:
            raise ValueError()
        for pair in (cookies or [''])[0].split(';'):
            key,_,value = pair.strip().partition('=')
            if key==gate.cookie_name and re.fullmatch(r'[A-Za-z0-9_-]{43}',value):
                if cookie:
                    raise ValueError()
                cookie=value
        if gate.lab and cookie:
            cookie = gate.workers.peer_cookie(cookie,self.client_address[0])
        body = mime = None
        if post:
            lengths = self.headers.get_all('Content-Length',[])
            if (len(lengths)!=1 or not re.fullmatch(r'[1-9][0-9]{0,8}',lengths[0])
                    or len(self.headers.get_all('Content-Type',[]))!=1):
                raise ValueError()
            length = int(lengths[0])
            login = path in SIGN_IN or path=='/logout'
            if length>(8192 if login else MAX_BODY):
                return self.reply(413)
            mime = self.headers.get_content_type()
            if login and mime!='application/x-www-form-urlencoded':
                return self.reply(415)
            if not login and mime not in ('application/json','application/octet-stream'):
                return self.reply(415)
            if not login and length>8192:
                with gate.workers.lease(cookie,touch=False) as session:
                    if not path.startswith('/s/'+session.page+'/api/'):
                        raise PermissionError()
            body = self.rfile.read(length)
            if len(body)!=length:
                raise ValueError()
            if login:
                form = parse_qs(body.decode(),max_num_fields=2,strict_parsing=True,
                                errors='strict',keep_blank_values=True)
                del body
                if path in SIGN_IN:
                    return self.sign_in(form,cookie,path[1:])
                if set(form)!={'page'} or not re.fullmatch('[a-f0-9]{32}',form['page'][0]):
                    raise ValueError()
                gate.workers.logout(cookie,form['page'][0])
                return self.reply(303,cookie='',location='/')
        if not post and path in PAGES|{'/login'}:
            try:
                with gate.workers.lease(cookie) as session:
                    if path=='/login':
                        return self.reply(302,location='/')
                    return self.proxy(session,self.path,None,None)
            except PermissionError:
                return self.login_screen()
        match = re.fullmatch(r'/s/([0-9a-f]{32})(/(?:api/[\w./-]+|filaments/image/\d+\.jpg|real/[\w.-]+|session))',path)
        if not match or '..' in path:
            return self.reply(404)
        nonce, route = match.groups()
        # Do not extend the login just because an unattended tab polls status.
        touch = post or route not in ('/session','/api/hub')
        with gate.workers.lease(cookie,touch=touch) as session:
            if not secrets.compare_digest(session.page,nonce):
                raise PermissionError()
            if route=='/session':
                return self.reply(204)
            target = route+self.path[len(path):]
            self.proxy(session,target,body,mime)

    def do_GET(self):
        try:
            self.dispatch()
        except PermissionError:
            self.reply(401,b'{"error":"Session ended. Sign in again."}','application/json')
        except server_auth.ValidationUnavailable:
            if urlsplit(self.path).path in PAGES:
                self.reply(503,b'CryoSPARC is temporarily unavailable. Reload to retry sign-in verification.','text/plain')
            else:
                self.reply(503,b'{"error":"CryoSPARC is temporarily unavailable. Please retry."}','application/json')
        except Busy:
            self.login_screen(503,'All picker workers are in use. Try again when one becomes available.')
        except (ValueError,UnicodeError):
            self.reply(400,b'Invalid request.')
        except (BrokenPipeError,ConnectionResetError):
            pass
        except (OSError,RuntimeError,http.client.HTTPException):
            if self.path in SIGN_IN:
                self.login_screen(503,'The picker could not start. Contact your administrator.',
                                  mode='login' if self.path=='/login' else 'relion-login')
            else:
                self.reply(502,b'{"error":"Picker unavailable. Please reload."}','application/json')
    do_POST = do_GET


def make_server(socket_path, *, site, cs_url, root, device='cpu', web_url=None, max_workers=3,
                idle_minutes=60, lab_http=False, allow=None, relion_root=None,relion_accounts=None):
    site = site.rstrip('/')
    url = urlsplit(site)
    lab = None
    if lab_http:
        if socket_path is not None:
            raise ValueError("Omit --socket for a direct lab HTTP listener.")
        address, networks = lab_settings(site,allow)
        from lab_login import LabLogin
        lab = LabLogin()
    elif (url.scheme!='https' or not url.hostname or url.path or url.query or url.fragment
            or not site.isprintable() or '\\' in site or any(c.isspace() for c in site)
            or url.username is not None or url.password is not None or url.port==0):
        raise ValueError("Provide the public HTTPS origin with no path.")
    elif not socket_path or allow is not None:
        raise ValueError("HTTPS requires a private --socket. Configure allowed networks at the proxy.")
    if not 1<=max_workers<=64 or not 1<=idle_minutes<=720:
        raise ValueError("Use 1–64 workers and a 1–720 minute browser idle limit.")
    try:
        cs_url = server_auth._endpoint(cs_url)
    except ValueError:
        raise ValueError("Use HTTPS for CryoSPARC or HTTP on loopback only.") from None
    web_url = web_url or cs_url
    link = urlsplit(web_url)
    if (link.scheme not in ('http','https') or not link.hostname or link.port==0
            or link.username is not None or link.password is not None or link.query or link.fragment
            or not web_url.isprintable() or '\\' in web_url or any(c.isspace() for c in web_url)):
        raise ValueError("Invalid CryoSPARC web URL.")
    if not lab:
        path = Path(socket_path).expanduser().absolute()
        private(path.parent)
    root = private(Path(root).expanduser().absolute())
    if relion_accounts is not None and (not relion_root or relion_accounts not in ('login','register')):
        raise ValueError('RELION accounts require a shared --relion-root and a login or register policy.')
    if relion_root is not None:
        relion_root=Path(relion_root).expanduser().resolve()
        if (not relion_root.is_dir() or not relion_root.name or relion_root==Path.home().resolve()
                or root.resolve().is_relative_to(relion_root) or relion_root.is_relative_to(root.resolve())):
            raise ValueError("Use a dedicated RELION projects folder separate from the picker data directory.")
    if (root/'.active').exists() or (root/'.server.lock').exists():
        raise ValueError("Use a new server directory, separate from personal samples.")
    lock = (root/'.gateway.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if relion_accounts:
            from relion_accounts import RelionAccounts
            accounts = RelionAccounts(root/'relion-accounts')
        if lab:
            server = LabGateway(address,networks,Handler)
        else:
            if path.exists() and stat.S_ISSOCK(path.lstat().st_mode):
                with socket.socket(socket.AF_UNIX) as probe:
                    try:
                        probe.connect(str(path))
                    except ConnectionRefusedError:
                        path.unlink()
            server = Gateway(str(path),Handler)
            path.chmod(0o600)
    except Exception:
        lock.close()
        raise
    server.lab = lab
    server.mount = '/picker' if lab else ''
    server.cookie_name = 'live-picker-lab-'+str(address[1]) if lab else COOKIE
    server.lock_file = lock
    server.host, server.site, server.cs_url = url.netloc, site, cs_url
    server.label = web_url
    server.workers = Workers(root,cs_url,web_url,device,max_workers,idle_minutes)
    server.relion_accounts = relion_accounts
    server.accounts = accounts if relion_accounts else None
    if relion_root:
        server.workers.config['relion_root']=str(relion_root)
    server.signins = threading.BoundedSemaphore(3)
    server.limit_lock = threading.Lock()
    server.attempts = deque()
    server.finished = threading.Event()
    def reap():
        while not server.finished.wait(10):
            server.workers.reap()
    server.reaper = threading.Thread(target=reap,daemon=True)
    server.reaper.start()
    if lab:
        server.server_activate()
    return server


def serve(opts, root):
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    with make_server(opts.socket,site=opts.site,cs_url=opts.cs_url,root=root,device=opts.device,
                     web_url=opts.web_url,max_workers=opts.max_workers,idle_minutes=opts.idle_minutes,
                     lab_http=opts.lab_http,allow=opts.allow,relion_root=getattr(opts,'relion_root',None),
                     relion_accounts=getattr(opts,'relion_accounts',None)) as gate:
        if gate.lab:
            print("Lab HTTP is enabled. Only use trusted networks. Session traffic is unencrypted.\n"
                  "Allowed clients: "+', '.join(map(str,gate.networks)),file=sys.stderr,flush=True)
        print(f"Live Picker server ready at {gate.site}/",flush=True)
        try:
            gate.serve_forever()
        except KeyboardInterrupt:
            pass
