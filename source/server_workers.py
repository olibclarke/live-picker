# SPDX-License-Identifier: AGPL-3.0-only
"""One private, socket-backed picker per authenticated identity."""
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time


class Busy(Exception):
    """The service is at its configured worker limit."""


def private(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.is_dir() or path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise ValueError("Use a private directory owned by the server account (mode 700).")
    return path


class Backend(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__('127.0.0.1', 8769, timeout=timeout)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


class Worker:
    def __init__(self, config, auth, directory):
        self.auth = auth
        self.requests = 0
        self.checked = time.monotonic()
        self.check_lock = threading.Lock()
        private(directory)
        home = private(directory/'home')
        samples = private(directory/'samples')
        self.runtime = tempfile.TemporaryDirectory(prefix='lp-worker-')
        self.socket = Path(self.runtime.name)/'picker.sock'
        # The worker cannot inherit a default CS account, the administrator's
        # token cache or a Python user site. Only model paths are shared.
        env = {k:v for k,v in os.environ.items() if k in {
            'PATH','LANG','LC_ALL','LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES','CUDA_DEVICE_ORDER','CUDA_HOME',
            'LIVE_PICKER_CS_WORKER','LIVE_PICKER_INCREMENTAL','LIVE_PICKER_MIXED_INFERENCE',
            'LIVE_PICKER_FUSED_CROPS','LIVE_PICKER_ASYNC_BATCH','LIVE_PICKER_TWO_STAGE',
            'OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','SSL_CERT_FILE','SSL_CERT_DIR'}}
        env.update(HOME=str(home), XDG_CONFIG_HOME=str(home/'.config'),
                   YOLO_CONFIG_DIR=str(home/'yolo'), MPLCONFIGDIR=str(home/'mpl'),
                   YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true',
                   LIVE_PICKER_SERVER_WORKER='1', LIVE_PICKER_GPU_QUEUE=str(config['queue']))
        for key, name in [('LIVE_PICKER_YOLO_WEIGHTS','yolo11n.pt'),
                          ('LIVE_PICKER_FILAMENT_WEIGHTS','yolo11n-seg-backbone.npz')]:
            env[key] = str(Path(os.environ.get(key, Path.home()/'.local/share/live-picker/weights'/name)).expanduser().resolve())
        local = auth.get('relion_only') is True
        args = ['sample_app.py','--socket',str(self.socket),'--root',str(samples),
                '--device',config['device']]
        if not local:
            args.extend(['--cryosparc','--web-url',config['web_url']])
        if config.get('relion_root'):
            args.extend(['--relion-root',config['relion_root']])
        payload = dict(args=args,paths=[p for p in sys.path if p and os.path.isabs(p)])
        if not local:
            payload.update(url=config['cs_url'],auth=auth)
        self.process = subprocess.Popen([sys.executable,'-I','-B',str(Path(__file__).resolve()),'--worker'],
                                       cwd=home, env=env, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, close_fds=True)
        try:
            # Keep stdin open as a liveness pipe. No credential in argv, files or environment.
            self.process.stdin.write(json.dumps(payload,allow_nan=False).encode()+b'\n')
            self.process.stdin.flush()
            deadline = time.monotonic()+120
            while time.monotonic()<deadline and self.alive():
                if self.socket.exists():
                    try:
                        with self.request('GET','/api/hub',timeout=5) as response:
                            status = json.load(response) if response.status==200 else {}
                            if (status.get('connected') is (not local)
                                    and (not local or status.get('relion'))):
                                return
                    except (OSError,http.client.HTTPException):
                        pass
                time.sleep(.1)
            raise RuntimeError("The private picker could not start.")
        except BaseException:
            self.close()
            raise

    def alive(self):
        return self.process.poll() is None

    @contextmanager
    def request(self, method, path, body=None, mime=None, timeout=3600):
        conn = Backend(self.socket, timeout)
        headers = {'Host':'127.0.0.1:8769','Connection':'close'}
        if method == 'POST':
            headers.update({'Origin':'http://127.0.0.1:8769', 'Content-Type':mime})
        try:
            conn.request(method,path,body,headers)
            with conn.getresponse() as response:
                yield response
        finally:
            conn.close()

    def busy(self):
        if not self.alive():
            return False
        try:
            with self.request('GET','/api/hub',timeout=2) as result:
                return result.status!=200 or bool(json.load(result)['busy'])
        except (OSError, http.client.HTTPException, ValueError, KeyError):
            return True

    def close(self):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.runtime.cleanup()


@dataclass
class Session:
    worker: Worker
    page: str = field(default_factory=lambda:secrets.token_hex(16))
    touched: float = field(default_factory=time.monotonic)
    peer: str | None = None


class Workers:
    """Browser cookies are short-lived capabilities, never paths or account IDs."""

    def __init__(self, root, cs_url, web_url, device, max_workers, idle_minutes):
        self.root = private(root)
        self.users = private(root/'users')
        # Keep liveness locks local even with a network home or TMPDIR.
        self.runtime = tempfile.TemporaryDirectory(prefix='lp-queue-',dir='/tmp')
        self.config = dict(cs_url=cs_url,web_url=web_url,device=device,queue=private(Path(self.runtime.name)))
        self.limit = max_workers
        self.idle = idle_minutes*60
        self.lock = threading.RLock()
        self.active = {}
        self.sessions = {}
        self.starting = set()
        self.stopping = False

    def valid(self, session):
        return (time.monotonic()-session.touched<self.idle
                and time.time()<session.worker.auth['expires'] and session.worker.alive())

    def expire(self):
        for cookie, session in list(self.sessions.items()):
            if not self.valid(session):
                del self.sessions[cookie]

    def attach(self, auth, old_cookie, *, peer=None):
        if auth.get('relion_only') is True and (not self.config.get('relion_root')
                or auth['url'] != 'relion-local' or 'token' in auth):
            raise PermissionError()
        key = sha256((auth['url']+'\0'+auth['user_id']).encode()).hexdigest()
        with self.lock:
            self.expire()
            if self.stopping or key in self.starting:
                raise Busy()
            worker = self.active.get(key)
            if not worker:
                if len(self.active)+len(self.starting)>=self.limit:
                    raise Busy()
                self.starting.add(key)
            else:
                if not worker.alive() or time.time()>=worker.auth['expires']:
                    raise Busy()
                return self.issue(worker, old_cookie, peer)
        try:
            worker = Worker(self.config,auth,self.users/key)
            with self.lock:
                if self.stopping:
                    worker.close()
                    raise Busy()
                self.active[key] = worker
                return self.issue(worker, old_cookie, peer)
        finally:
            with self.lock:
                self.starting.discard(key)

    def issue(self, worker, old_cookie, peer=None):
        self.sessions.pop(old_cookie,None)
        # Limit abandoned browser tabs per account.
        existing = [k for k,s in self.sessions.items() if s.worker is worker]
        if len(existing)>=8:
            del self.sessions[existing[0]]
        cookie = secrets.token_urlsafe(32)
        self.sessions[cookie] = Session(worker, peer=peer)
        return cookie

    def peer_cookie(self, cookie, peer):
        """Only return a cookie usable by this TCP peer, including on logout."""
        with self.lock:
            session = self.sessions.get(cookie)
            return cookie if session and session.peer == peer else ''

    @contextmanager
    def lease(self, cookie, *, touch=True):
        import server_auth
        with self.lock:
            session = self.sessions.get(cookie)
            if not session or not self.valid(session):
                self.sessions.pop(cookie,None)
                raise PermissionError()
            worker = session.worker
            worker.requests += 1
        try:
            with worker.check_lock:
                if not worker.auth.get('relion_only') and time.monotonic()-worker.checked>=60:
                    try:
                        server_auth.validate(self.config['cs_url'],worker.auth)
                    except server_auth.ValidationUnavailable:
                        # Do not advance checked or touch the session. Every retry
                        # must revalidate before requests can reach the worker.
                        raise
                    except RuntimeError:
                        with self.lock:
                            # Never attach another browser to a revoked worker.
                            # The reaper closes it when in-flight work finishes.
                            worker.auth['expires'] = 0
                            self.sessions = {k:s for k,s in self.sessions.items() if s.worker is not worker}
                        raise PermissionError() from None
                    worker.checked = time.monotonic()
            with self.lock:
                if self.sessions.get(cookie) is not session or not self.valid(session):
                    raise PermissionError()
                if touch:
                    session.touched = time.monotonic()
            yield session
        finally:
            with self.lock:
                worker.requests -= 1

    def logout(self, cookie, page):
        with self.lock:
            session = self.sessions.get(cookie)
            if not session or not secrets.compare_digest(session.page,page):
                raise PermissionError()
            del self.sessions[cookie]

    def reap(self):
        # A closed tab or expired browser cookie must not interrupt a batch.
        def unused(worker):
            return not worker.requests and not any(s.worker is worker for s in self.sessions.values())
        with self.lock:
            self.expire()
            candidates = [(k,w) for k,w in self.active.items() if unused(w)]
        for key, worker in candidates:
            if worker.busy():
                continue
            with self.lock:
                if self.active.get(key) is not worker or not unused(worker):
                    continue
                del self.active[key]
                self.starting.add(key)
            try:
                worker.close()
            finally:
                with self.lock:
                    self.starting.discard(key)

    def close(self):
        with self.lock:
            self.stopping = True
            self.sessions.clear()
            workers = list(self.active.values())
            self.active.clear()
        for worker in workers:
            worker.close()
        self.runtime.cleanup()


def _child():
    os.umask(0o077)
    payload = json.loads(sys.stdin.buffer.readline(65536))
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    for path in payload['paths']:
        if path not in sys.path:
            sys.path.append(path)
    if '--cryosparc' in payload['args']:
        import server_auth
        login = server_auth.worker_login(payload['url'],payload.pop('auth'))
    else:
        if '--relion-root' not in payload['args'] or 'auth' in payload or 'url' in payload:
            raise ValueError('Invalid RELION worker configuration')
        login = None
    import sample_app
    sys.argv = payload['args']

    def watch_parent():
        if not sys.stdin.buffer.read(1):
            os.kill(os.getpid(),signal.SIGTERM)
    threading.Thread(target=watch_parent,daemon=True).start()
    sample_app.main(instance_info=login)


if __name__=='__main__' and sys.argv[1:]==['--worker']:
    _child()
