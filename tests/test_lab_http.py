# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the opt-in lab gateway over real loopback TCP with synthetic accounts."""
from contextlib import closing
from http.client import HTTPConnection, RemoteDisconnected
from ipaddress import IPv4Address
import io
import json
import os
from pathlib import Path
import re
import socket
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock, patch
from urllib.parse import urlencode

import lab_http
from lab_login import LabLogin
import portable_picker
import server_auth
import server_mode
import server_workers
from test_server_mode import CS, FORM, StubWorker, authenticate


LOCAL = '127.0.0.1'
OTHER = str(IPv4Address(LOCAL) + 1)


class LabLauncherTests(unittest.TestCase):
    def test_guardrails_run_before_installation(self):
        self.addCleanup(os.umask,os.umask(0o077))
        common = ['live_picker.py','--server','--setup','--cs-url',CS,'--site','http://127.0.0.1:18886']
        good = ['--lab-http','--allow',LOCAL]
        for args in ([], ['--lab-http'], ['--allow',LOCAL], good+['--socket','test.sock'],
                     ['--lab-http','--use-firewall'], good+['--use-firewall'], ['--use-firewall'],
                     good+['--open'], good+['--allow','::/0'], good+['--instance-info','personal.json']):
            with (self.subTest(options=args), patch.object(sys, 'argv',common+args),
                  patch('sys.stderr',io.StringIO()), patch.object(portable_picker,'setup_environment') as setup,
                  self.assertRaises(SystemExit) as caught):
                portable_picker.main()
            self.assertEqual(caught.exception.code,2)
            setup.assert_not_called()
        with (patch.object(sys, 'argv',common+good),
              patch.object(portable_picker,'setup_environment',side_effect=SystemExit) as setup,
              self.assertRaises(SystemExit)):
            portable_picker.main()
        self.assertTrue(setup.call_args.kwargs['lab_http'])

    def test_private_addresses_and_site_networks_in_proxy_cli(self):
        self.addCleanup(os.umask,os.umask(0o077))
        base = ['live_picker.py','--caddy-config','--site','https://picker.example.org',
                '--socket','/srv/picker/gateway.sock']
        with (patch.object(sys,'argv',base+['--allow','private','--allow',LOCAL]),
              patch('sys.stdout',io.StringIO()) as out):
            portable_picker.main()
            self.assertIn('remote_ip '+' '.join(lab_http.PRIVATE_IPV4)+' '+LOCAL+'/32',out.getvalue())
        with (patch.object(sys,'argv',base+['--use-firewall']),
              patch('sys.stdout',io.StringIO()) as out,patch('sys.stderr',io.StringIO()) as err):
            portable_picker.main()
            self.assertNotIn('remote_ip',out.getvalue())
            self.assertIn('firewall',err.getvalue())
        with (patch.object(sys,'argv',base+['--use-firewall','--allow','private']),
              patch('sys.stderr',io.StringIO()),self.assertRaises(SystemExit)):
            portable_picker.main()


class LabHTTPTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))/'state'
        self.auth = self.enterContext(patch.object(server_auth, 'authenticate', side_effect=authenticate))
        self.enterContext(patch.object(server_workers, 'Worker', StubWorker))
        with socket.socket() as probe:
            probe.bind((LOCAL, 0))
            self.address = probe.getsockname()
        self.site = 'http://%s:%d' % self.address

    def start(self, allow):
        gate = self.enterContext(server_mode.make_server(
            None, site=self.site, cs_url=CS, root=self.root, lab_http=True, allow=allow))
        self.assertEqual(gate.server_address, self.address)
        thread = Thread(target=gate.serve_forever, args=(.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(gate.shutdown)
        return gate

    def request(self, path, expected, cookie='', data=None, **headers):
        fields = {}
        if cookie:
            fields['Cookie'] = cookie
        if data is not None:
            fields['Origin'] = self.site
            if isinstance(data, dict):
                fields['Content-Type'] = FORM
                data = urlencode(data)
            else:
                fields['Content-Type'] = 'application/json'
        fields.update(headers)
        with closing(HTTPConnection(*self.address, timeout=5)) as conn:
            conn.request('GET' if data is None else 'POST', path, data,
                         {k:v for k,v in fields.items() if v is not None})
            with conn.getresponse() as response:
                body = response.read()
                self.assertEqual(response.status, expected, (path, body[:100]))
                self.assertNotIn(b'private-worker-token', body)
                return response.headers, body

    def login(self, name, old=''):
        # The Box round trip has separate tests. Here the gateway receives the
        # decrypted payload and must still authenticate it with CryoSPARC.
        email = name+'@example.org'
        with patch.object(LabLogin, 'open', return_value=dict(email=[email], password=['synthetic & pass+'])):
            headers, _ = self.request('/picker/login', 303, old, dict(key='fixture', box='fixture'))
        self.auth.assert_called_with(CS, email, 'synthetic & pass+')
        self.assertEqual(headers['Location'], '/picker/')
        cookie, *options = headers['Set-Cookie'].split('; ')
        self.assertTrue(cookie.startswith('live-picker-lab-'+str(self.address[1])+'='))
        self.assertEqual(set(options), {'Path=/picker/', 'HttpOnly', 'SameSite=Strict'})
        headers, page = self.request('/picker/', 200, cookie)
        self.assertIn('no-store', headers['Cache-Control'])
        self.assertIn(email.encode(), page)
        self.assertIn(b'action="/picker/logout"', page)
        tag = re.search(rb'name="page" value="([a-f0-9]{32})"', page)[1].decode()
        self.assertIn(f'/picker/s/{tag}/api/hub'.encode(), page)
        self.assertIn(f'/picker/s/{tag}/session'.encode(), page)
        return cookie, tag

    def test_requires_explicit_lab_mode_address_and_restricted_network(self):
        with self.assertRaises(ValueError):
            server_mode.make_server(None, site=self.site, cs_url=CS, root=self.root)
        args = dict(site=self.site, cs_url=CS, root=self.root, lab_http=True, allow=[LOCAL+'/32'])
        zero = str(IPv4Address(0))
        for change in (dict(allow=[]), dict(allow=[zero+'/0']),
                       dict(allow=[zero+'/1', str(IPv4Address(1 << 31))+'/1']),
                       dict(allow=['invalid']), dict(site='http://localhost:9443'),
                       dict(site=f'http://{zero}:9443'), dict(site=self.site+'/login'),
                       dict(site='https://127.0.0.1:9443'), dict(cs_url='http://cryosparc.example.org')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                server_mode.make_server(None, **{**args, **change})

    def test_ipv6_and_ipv4_allowlists_are_not_interchangeable(self):
        site = 'http://[::1]:9443'
        self.assertEqual(lab_http.settings(site, ['::1/128'])[0], ('::1',9443))
        with self.assertRaises(ValueError):
            lab_http.settings(site, [LOCAL+'/32'])
        with self.assertRaises(ValueError):
            lab_http.settings(self.site, ['::1/128'])
        with self.assertRaises(ValueError):
            lab_http.settings(site,['private'])

    def test_private_covers_changing_vpn_exits_and_only_rfc1918(self):
        gate=self.start(['private'])
        allowed = [(10,0,0,1),(10,255,255,254),(172,16,0,1),(172,20,2,17),
                   (172,20,8,93),(172,31,255,255),(192,168,128,12)]
        denied = [(0,0,0,0),(100,64,0,1),(127,0,0,1),(169,254,5,6),(172,15,255,255),
                  (172,32,0,1),(192,169,0,1),(203,0,113,5)]
        for octets in allowed+denied:
            with self.subTest(octets=octets):
                peer=str(IPv4Address(bytes(octets)))
                client=Mock()
                self.assertEqual(gate.verify_request(client,(peer,1234)),octets in allowed)
                if octets in denied:
                    reply=client.sendall.call_args.args[0]
                    self.assertIn(b'403 Forbidden',reply)
                    self.assertIn(peer.encode(),reply)
                    self.assertIn(b'VPN',reply)
                    self.assertIn(b'no-store',reply)
                    self.assertNotIn(b'Sign in',reply)
                else:
                    client.sendall.assert_not_called()
        self.assertFalse(self.auth.called)

    def test_network_filter_uses_real_peer_not_forwarding_headers(self):
        gate = self.start([OTHER+'/32'])
        spoofed = {'X-Forwarded-For': OTHER, 'X-Real-IP': OTHER, 'Forwarded': 'for='+OTHER}
        try:
            self.request('/picker/', 403, **spoofed)
        except (RemoteDisconnected, ConnectionResetError, BrokenPipeError):
            pass  # A denial before parsing HTTP closes the socket.
        self.assertFalse(self.auth.called)
        self.assertFalse(gate.workers.sessions)

    def test_host_origin_and_no_plain_login_fallback(self):
        self.start([LOCAL+'/32'])
        for target in ('/', '/teach?sample=first%20sample&field=2', '/filaments'):
            headers, _ = self.request(target, 302)
            self.assertEqual(headers['Location'], '/picker'+target)
        _, page = self.request('/picker/', 200)
        self.assertIn(b'action="/picker/login"', page)
        self.request('/picker/', 403, Host='foreign.example.org')
        with patch.object(LabLogin, 'open') as unlock:
            for origin in (None, 'http://other.example.org', 'null'):
                self.request('/picker/login', 403, data=dict(key='test', box='test'), Origin=origin)
            unlock.assert_not_called()
        for data in (dict(email='one@example.org', password='synthetic & pass+'),
                     dict(key='malformed', box='malformed')):
            headers, body = self.request('/picker/login', 400, data=data)
            self.assertNotIn('Set-Cookie', headers)
            self.assertNotIn(b'synthetic & pass+', body)
        self.auth.assert_not_called()

    def test_account_switch_images_and_signout(self):
        self.start([LOCAL+'/32'])
        a, first = self.login('one')
        b, second = self.login('two', old=a)
        self.assertNotEqual(a, b)
        self.assertNotEqual(first, second)
        stale = '/picker/s/'+first+'/api/hub'
        self.request(stale, 401, a)
        self.request(stale, 401, b, b'{}')
        self.request('/picker/logout', 401, b, dict(page=first))
        prefix = '/picker/s/'+second
        self.request(prefix+'/api/hub', 401, server_mode.COOKIE+'='+b.split('=')[1])
        self.request('/s/'+second+'/api/hub', 404, b)
        self.request(prefix+'/api/hub', 403, b, b'{}', Origin='http://other.example.org')
        _, response = self.request(prefix+'/api/hub', 200, b, b'{}')
        row = json.loads(response)
        self.assertEqual(row['owner'], 'two')
        for image in row['images']:
            self.assertTrue(image.startswith(prefix+'/'))
            self.request(image, 200, b)
        headers, _ = self.request('/picker/logout', 303, b, dict(page=second))
        self.assertIn('Path=/picker/', headers['Set-Cookie'])
        self.assertIn('Max-Age=0', headers['Set-Cookie'])
        self.request(prefix+'/api/hub', 401, b)

    def test_changed_peer_cannot_use_session_or_force_logout(self):
        gate = self.start([LOCAL+'/32', OTHER+'/32'])
        cookie, page = self.login('one')
        route = '/picker/s/'+page+'/api/hub'
        # Simulate a second allowed client without configuring loopback aliases.
        handle = gate.RequestHandlerClass.handle
        def other_client(handler):
            handler.client_address = (OTHER, handler.client_address[1])
            return handle(handler)
        with patch.object(gate.RequestHandlerClass, 'handle', other_client):
            self.request(route, 401, cookie, **{'X-Forwarded-For': LOCAL})
            self.request('/picker/logout', 401, cookie, dict(page=page))
        self.request(route, 200, cookie)
