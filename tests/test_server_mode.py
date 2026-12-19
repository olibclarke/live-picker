# SPDX-License-Identifier: AGPL-3.0-only
"""Run real HTTP over a private Unix socket with synthetic users and workers."""
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch
from urllib.parse import urlencode

import server_auth
import server_mode as gateway
import server_workers
from server_proxy import caddy, nginx


SITE = 'https://picker.example.org'
CS = 'https://cryosparc.example.org'
FORM = 'application/x-www-form-urlencoded'


def authenticate(url, email, password):
    assert url == CS
    if password != 'synthetic & pass+':
        raise RuntimeError('private diagnostic')
    return dict(url=url, email=email, user_id=email.split('@')[0].casefold(),
                token='private-worker-token', expires=time.time()+3600)


class StubWorker:
    def __init__(self, config, auth, directory):
        self.auth, self.directory = auth, server_workers.private(directory)
        self.requests, self.checked, self.check_lock = 0, time.monotonic(), threading.Lock()
        self.running = self.closed = False
        self.received = []

    def alive(self):
        return not self.closed

    def busy(self):
        return self.running

    def close(self):
        self.closed = True

    @contextmanager
    def request(self, method, target, body, mime):
        self.received.append((method, target, body, mime))
        if target in gateway.PAGES:
            content = b'<head></head><body><header></header>"/api/hub" "live-picker.pause." "live-picker.species."</body>'
            content_type = 'text/html'
        else:
            content = json.dumps(dict(owner=self.auth['user_id'], images=[
                '/real/3-raw.jpg', '/filaments/image/5.jpg', '/api/gallery/'+'c'*32+'.jpg'])).encode()
            content_type = 'application/json'
        with io.BytesIO(content) as reply:
            reply.status = 200
            reply.getheader = {'Content-Type':content_type}.get
            yield reply


class WorkerLaunchTests(unittest.TestCase):
    def test_caddy_auto_https_requires_a_dns_name_and_a_restricted_network(self):
        args = dict(site=SITE, socket_path='/srv/gateway.sock', certificate=None,
                    key=None, allow=['127.0.0.1/32','::1/128'])
        conf = caddy(**args)
        self.assertIn('reverse_proxy unix//srv/gateway.sock', conf)
        self.assertIn('not remote_ip 127.0.0.1/32 ::1/128', conf)
        self.assertNotIn('tls ', conf)
        for change in ({'site':'https://127.0.0.1'}, {'site':'https://picker.local'},
                       {'allow':[]}, {'key':'/etc/key'}, {'allow':['::/0']}):
            with self.assertRaises(ValueError):
                caddy(**{**args,**change})
        conf = caddy(**{**args,'certificate':'/etc/chain.pem','key':'/etc/key.pem'})
        self.assertIn('tls /etc/chain.pem /etc/key.pem',conf)

    def test_proxy_limits_access_and_redirects_only_plain_browser_visits(self):
        args = dict(site=SITE+':9443',socket_path='/srv/gateway.sock',
                    certificate='/etc/fullchain.pem',key='/etc/privkey.pem',allow=['127.0.0.1/32'])
        conf = nginx(**args)
        self.assertIn('listen 9443 ssl;', conf)
        self.assertIn('allow 127.0.0.1/32;\n    deny all;', conf)
        self.assertIn('return 303 '+SITE+':9443/;', conf)
        self.assertIn('^(GET|HEAD)$',conf)
        self.assertIn('proxy_set_header Origin $http_origin;',conf)
        self.assertIn('proxy_pass http://unix:/srv/gateway.sock;',conf)
        for change in ({'site':SITE+';bad'},{'allow':[]},{'allow':['::/0']},
                       {'key':'/etc/key;bad'},{'site':'http://picker.example.org'},{'socket_path':'file.sock'}):
            with self.assertRaises(ValueError):
                nginx(**{**args,**change})

    def test_https_proxy_private_network_and_firewall_modes(self):
        from ipaddress import IPv4Address
        from lab_http import PRIVATE_IPV4
        args = dict(site=SITE, socket_path='/srv/gateway.sock', certificate='/etc/cert',key='/etc/key')
        split_all = [str(IPv4Address(i << 31))+'/1' for i in (0,1)]
        for generator in (nginx,caddy):
            with self.subTest(generator=generator.__name__):
                private=generator(**args,allow=['private','private','::1/128'])
                for cidr in (*PRIVATE_IPV4,'::1/128'):
                    self.assertEqual(private.count(cidr),1)
                self.assertIn('VPN',private)
                self.assertIn('no-store',private)
                self.assertNotIn('X-Forwarded-For',private)
                for invalid in (['bogus'],['private',*split_all],['::/1','8000::/1'],[]):
                    with self.assertRaises(ValueError):
                        generator(**args,allow=invalid)
                with self.assertRaises(ValueError):
                    generator(**args,allow=['private'],use_firewall=True)
                managed=generator(**args,allow=None,use_firewall=True)
                self.assertIn('firewall',managed)
                self.assertIn('gateway.sock',managed)
                self.assertNotIn('deny all',managed)
                self.assertNotIn('remote_ip',managed)
                if generator==nginx:
                    self.assertIn('listen 443 ssl;',managed)
                    self.assertIn('limit_req zone=',managed)
                    self.assertIn('proxy_intercept_errors off;',private)
                    self.assertIn('$remote_addr',private)
                else:
                    self.assertIn('{http.request.remote.host}',private)

    def test_insecure_presentation_or_credential_urls_fail_before_binding(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        for option in (dict(site='http://picker.example.org'), dict(site=SITE+'/login'),
                       dict(cs_url='http://cryosparc.example.org'),
                       dict(web_url='https://user:password@cryosparc.example.org'),
                       dict(web_url=CS+'?token=private')):
            with self.subTest(option=option), self.assertRaises(ValueError):
                gateway.make_server(root/'picker.sock', root=root/'data',
                                    **dict(dict(site=SITE, cs_url=CS), **option))
        self.assertFalse((root/'picker.sock').exists())

    def test_private_home_and_credentials_over_stdin_only(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        runtime = self.enterContext(TemporaryDirectory())
        (Path(runtime)/'picker.sock').touch()
        auth = authenticate(CS, 'one@example.org', 'synthetic & pass+')
        config = dict(device='cpu', queue=root/'queue', cs_url=CS, web_url=CS)
        self.enterContext(patch.dict(os.environ, CRYOSPARC_EMAIL='admin@example.org',
                                   CRYOSPARC_PASSWORD='private-admin-value', PYTHONPATH='/untrusted'))
        launch = self.enterContext(patch.object(server_workers.subprocess, 'Popen'))
        launch.return_value.stdin = io.BytesIO()
        launch.return_value.poll.return_value = None
        startup = io.BytesIO(b'{"connected":true}')
        startup.status = 200
        self.enterContext(patch.object(server_workers.Worker, 'request', return_value=startup))
        temp = self.enterContext(patch.object(server_workers.tempfile, 'TemporaryDirectory'))
        temp.return_value.name = runtime
        worker = server_workers.Worker(config, auth, root/'user')
        self.addCleanup(worker.close)
        args, options = launch.call_args
        env = options['env']
        self.assertIn('-I', args[0])
        self.assertEqual(Path(env['HOME']), root/'user'/'home')
        self.assertEqual(Path(env['LIVE_PICKER_GPU_QUEUE']), config['queue'])
        self.assertFalse({'CRYOSPARC_EMAIL', 'CRYOSPARC_PASSWORD', 'PYTHONPATH'} & env.keys())
        for secret in (auth['token'], auth['email']):
            self.assertNotIn(secret, repr((args, options)))
        payload = json.loads(launch.return_value.stdin.getvalue())
        self.assertEqual(payload['auth'], auth)
        self.assertIn(str(root/'user'/'samples'), payload['args'])


class ServerTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.auth = self.enterContext(patch.object(server_auth, 'authenticate', side_effect=authenticate))
        self.validate = self.enterContext(patch.object(server_auth, 'validate', return_value=True))
        self.enterContext(patch.object(server_workers, 'Worker', StubWorker))
        self.gate = self.enterContext(gateway.make_server(root/'picker.sock', site=SITE, cs_url=CS,
                                      root=root/'data', max_workers=2, idle_minutes=2))
        self.workers = self.gate.workers
        thread = threading.Thread(target=self.gate.serve_forever, args=(.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.gate.shutdown)

    def request(self, path, expected, cookie='', data=None, **headers):
        fields = {'Host':self.gate.host}
        if cookie:
            fields['Cookie'] = gateway.COOKIE+'='+cookie
        if data is not None:
            fields['Origin'] = SITE
            if isinstance(data, dict):
                fields['Content-Type'] = FORM
                data = urlencode(data)
            else:
                fields['Content-Type'] = 'application/json'
        fields.update(headers)
        conn = server_workers.Backend(self.gate.server_address, 5)
        try:
            try:
                conn.request('GET' if data is None else 'POST', path, data,
                             {k:v for k,v in fields.items() if v is not None})
            except BrokenPipeError:
                # The gateway may reject headers before the client has sent
                # the body. Still read and verify the exact response below.
                if expected not in (401,403,413,415):
                    raise
            with conn.getresponse() as reply:
                body = reply.read()
                self.assertEqual(reply.status, expected, (path, body[:100]))
                self.assertIn('no-store', reply.headers['Cache-Control'])
                self.assertNotIn(b'private-worker-token', body)
                return reply.headers, body
        finally:
            conn.close()

    def login(self, name, old='', status=303):
        fields = dict(email=name+'@example.org', password='synthetic & pass+')
        headers, _ = self.request('/login', status, old, fields)
        if status!=303:
            self.assertNotIn('Set-Cookie', headers)
            return
        self.assertEqual(headers['Location'], '/')
        cookie, *options = headers['Set-Cookie'].split('; ')
        self.assertEqual(set(options), {'Path=/', 'Secure', 'HttpOnly', 'SameSite=Strict'})
        self.assertRegex(cookie, r'^__Host-live-picker=[\w-]{43}$')
        cookie = cookie.split('=')[1]
        _, page = self.request('/', 200, cookie)
        self.assertIn(name.casefold().encode()+b'@example.org', page.lower())
        tag = re.search(rb'name="page" value="([a-f0-9]{32})"', page)[1].decode()
        self.assertIn(f'/s/{tag}/api/hub'.encode(), page)
        self.assertIn(f'live-picker.pause.{tag}.'.encode(), page)
        self.assertIn(f'live-picker.species.{tag}.'.encode(), page)
        return cookie, tag

    def test_origin_body_and_sign_in(self):
        headers, page = self.request('/', 200)
        self.assertIn(b'action="/login"', page)
        self.assertEqual(headers['Referrer-Policy'], 'same-origin')
        self.assertEqual(headers['X-Frame-Options'], 'DENY')
        fields = dict(email='u@example.org', password='secret-test-value')
        for headers in ({'Host':'other.example.org'}, {'Origin':None}, {'Origin':'https://other.example.org'}):
            self.request('/login', 403, data=fields, **headers)
        self.request('/login', 415, data=b'{}')
        self.request('/login', 413, data=dict(fields, password='x'*8300))
        self.assertFalse(self.auth.called)
        for _ in range(6):
            headers, page = self.request('/login', 401, data=fields)
            self.assertNotIn('Set-Cookie', headers)
            self.assertNotIn(b'secret-test-value', page)
            self.assertNotIn(b'private diagnostic', page)
        self.request('/login', 429, data=fields)
        self.assertEqual(self.auth.call_count, 6)
        self.assertFalse(self.workers.active)

    def test_switch_accounts_stale_tabs_and_identical_sample_names(self):
        a, first = self.login('one')
        left = self.workers.sessions[a].worker
        b, second = self.login('two', old=a)
        right = self.workers.sessions[b].worker
        self.assertNotEqual(left.directory, right.directory)
        self.assertNotIn('two', right.directory.name)
        self.assertNotEqual(first, second)
        before = len(right.received)
        self.request('/api/hub', 404, b)
        self.request('/s/'+first+'/api/hub', 401, a)
        self.request('/s/'+first+'/api/hub', 401, b, b'{}')
        self.request('/s/'+second+'/api/hub', 403, b, b'{}', Origin='https://other.example.org')
        self.request('/logout', 401, b, dict(page=first))
        self.assertEqual(len(right.received), before)
        a2, third = self.login('ONE')
        self.assertIs(self.workers.sessions[a2].worker, left)
        for cookie, tag, worker in [(a2,third,left), (b,second,right)]:
            prefix = '/s/'+tag
            _, body = self.request(prefix+'/api/teach/edit?view=1', 200, cookie, b'{"sample":"same"}')
            self.assertEqual(worker.received[-1], ('POST','/api/teach/edit?view=1',b'{"sample":"same"}','application/json'))
            row = json.loads(body)
            self.assertEqual(row['owner'], worker.auth['user_id'])
            for image in row['images']:
                self.assertTrue(image.startswith(prefix+'/'))
                self.request(image, 200, cookie)
                self.assertEqual(worker.received[-1][1], image[len(prefix):])

    def test_timeout_blocks_access_until_validated_without_losing_sessions(self):
        a, tag = self.login('one')
        b, _ = self.login('one')
        worker = self.workers.sessions[a].worker
        worker.running = True
        worker.checked -= 61
        previous = worker.checked
        self.validate.side_effect = server_auth.ValidationUnavailable()
        received = len(worker.received)
        self.request('/s/'+tag+'/api/hub',503,a)
        self.assertEqual(len(worker.received),received)
        self.assertEqual(worker.checked,previous)
        self.assertTrue({a,b} <= self.workers.sessions.keys())
        self.validate.side_effect = None
        self.request('/s/'+tag+'/api/hub',200,a)
        self.assertGreater(worker.checked,previous)
        self.assertFalse(self.workers.config['queue'].is_relative_to(self.workers.root))
        worker.running = False

    def test_idle_expiry_revocation_and_worker_lifetime(self):
        a, tag = self.login('one')
        other, _ = self.login('one')
        b, page = self.login('two')
        self.login('three', status=503)
        session = self.workers.sessions[a]
        session.touched -= 30
        last = session.touched
        self.request('/s/'+tag+'/session', 204, a)
        self.request('/s/'+tag+'/api/hub', 200, a)
        self.assertEqual(session.touched, last)
        session.touched -= self.workers.idle
        self.request('/s/'+tag+'/api/hub', 401, a)
        self.assertNotIn(a, self.workers.sessions)
        self.assertIn(other, self.workers.sessions)
        session.worker.checked -= 61
        self.validate.side_effect = RuntimeError('revoked')
        self.request('/s/'+self.workers.sessions[other].page+'/session', 401, other)
        self.assertNotIn(other, self.workers.sessions)
        self.assertEqual(session.worker.requests, 0)
        self.login('one', status=503)
        self.workers.reap()
        self.assertTrue(session.worker.closed)
        self.login('three')
        self.workers.sessions[b].worker.auth['expires'] = time.time()-1
        self.request('/s/'+page+'/session', 401, b)

    def test_logout_keeps_active_requests_and_background_jobs(self):
        cookie, tag = self.login('one')
        with self.workers.lease(cookie) as session:
            headers, _ = self.request('/logout', 303, cookie, dict(page=tag))
            self.assertIn('Max-Age=0', headers['Set-Cookie'])
            self.request('/s/'+tag+'/session', 401, cookie)
            self.workers.reap()
            self.assertTrue(session.worker.alive())
            session.worker.running = True
        self.workers.reap()
        self.assertTrue(session.worker.alive())
        session.worker.running = False
        self.workers.reap()
        self.assertFalse(session.worker.alive())
