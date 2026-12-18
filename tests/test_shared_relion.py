# SPDX-License-Identifier: AGPL-3.0-only
"""Shared RELION sign-in, account separation and a real offline worker."""
from contextlib import closing, contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.parse import urlencode

import server_mode
import server_workers
from test_server_mode import SITE, CS, FORM, StubWorker, authenticate


class SharedRelionTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.projects = root/'projects'
        self.projects.mkdir()
        self.opts = dict(socket_path=root/'gateway.sock', site=SITE, cs_url=CS,
                         root=root/'data', relion_root=self.projects)
        self.cs = self.enterContext(patch('server_auth.authenticate', side_effect=authenticate))
        self.validate = self.enterContext(patch('server_auth.validate', side_effect=AssertionError()))
        self.fields = dict(email='Alice', password='Local example 123!')

    @contextmanager
    def start(self, policy):
        with server_mode.make_server(**self.opts,relion_accounts=policy) as server:
            thread = Thread(target=server.serve_forever,args=(.02,),daemon=True)
            thread.start()
            try:
                yield server
            finally:
                server.shutdown()
                thread.join(5)

    def request(self, path, status, form=None, cookie='', origin=SITE):
        headers = {'Host': SITE.split('//')[1]}
        if cookie:
            headers['Cookie'] = server_mode.COOKIE+'='+cookie
        body = None
        if form is not None:
            headers.update({'Content-Type':FORM,'Origin':origin})
            body = urlencode(form)
        with closing(server_workers.Backend(self.opts['socket_path'], 60)) as conn:
            try:
                conn.request('POST' if form else 'GET', path, body, headers)
            except BrokenPipeError:
                # A forbidden origin can be rejected before the body is sent.
                # Still require the exact 403 response below.
                if status != 403 or origin == SITE:
                    raise
            with conn.getresponse() as reply:
                data = reply.read()
                self.assertEqual(reply.status,status, data[:100])
                self.assertNotIn(self.fields['password'].encode(), data)
                if status!=303:
                    self.assertIsNone(reply.getheader('Set-Cookie'))
                    return data
                return reply.getheader('Set-Cookie').split(';')[0].split('=')[1]

    def test_registration_is_opt_in_and_independent(self):
        with self.assertRaises(ValueError):
            server_mode.make_server(**dict(self.opts,relion_root=None),relion_accounts='register')
        with patch.object(server_workers,'Worker',StubWorker):
            with self.start(None):
                self.assertNotIn(b'id="use-relion"',self.request('/',200))
                self.request('/relion-login',404,self.fields)
                self.request('/relion-register',404,self.fields)
            with self.start('register') as gate:
                self.request('/relion-register',403,self.fields,origin='https://other.example.org')
                self.request('/relion-register',400,dict(self.fields,email='user@example.org'))
                self.request('/relion-register',400,dict(self.fields,password='short'))
                cookie = self.request('/relion-register',303,self.fields)
                local = gate.workers.sessions[cookie]
                self.assertTrue(local.worker.auth['relion_only'])
                self.assertNotIn('token',local.worker.auth)
                folder = local.worker.directory
                self.request('/relion-register',401,self.fields)
                self.request('/relion-login',401,dict(self.fields,password='incorrect password'))
                local.worker.checked -= 61
                self.request('/s/'+local.page+'/session',204,cookie=cookie)
                self.cs.assert_not_called()
                self.validate.assert_not_called()
                second = self.request('/login',303,dict(email='alice@example.org',password='synthetic & pass+'),cookie)
                self.assertNotEqual(folder,gate.workers.sessions[second].worker.directory)
                self.request('/s/'+local.page+'/session',401,cookie=second)
                self.request('/s/'+local.page+'/session',401,cookie=cookie)
            with self.start('login') as gate:
                self.request('/relion-register',404,self.fields)
                restored = self.request('/relion-login',303,self.fields)
                self.assertEqual(folder,gate.workers.sessions[restored].worker.directory)
                self.cs.assert_called_once()

    def test_real_local_worker_has_no_cryosparc_connection(self):
        with self.start('register') as gate:
            cookie = self.request('/relion-register',303,self.fields)
            session = gate.workers.sessions[cookie]
            worker = session.worker
            self.assertNotIn('--cryosparc',worker.process.args)
            hub = json.loads(self.request('/s/'+session.page+'/api/hub',200,cookie=cookie))
            self.assertFalse(hub['connected'])
            self.assertFalse(hub['can_pretrain'])
            self.assertEqual(hub['relion'],self.projects.name)
            self.assertFalse(hub.get('web_url'))
            with worker.request('POST','/api/hub',b'{"action":"projects"}','application/json') as reply:
                self.assertEqual(reply.status,400)
            self.assertIn(session.page.encode(),self.request('/',200,cookie=cookie))
            self.request('/logout',303,dict(page=session.page),cookie)
            gate.workers.reap()
            self.assertFalse(worker.alive())
            self.cs.assert_not_called()
            self.validate.assert_not_called()
