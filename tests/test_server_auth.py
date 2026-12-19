# SPDX-License-Identifier: AGPL-3.0-only
"""Check server sign-in and account binding with synthetic SDK responses."""
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cs_bridge
import server_auth


class UncachedClient:
    def __init__(self, *a, **kw):
        raise AssertionError("A shared worker must never consult a saved personal login")

    def find_project(self, project):
        return self.api.users.me().id, project


class ServerAuthTests(unittest.TestCase):
    def setUp(self):
        home = self.enterContext(TemporaryDirectory())
        self.home = Path(home)
        self.enterContext(patch.dict('os.environ', HOME=home))
        self.now = self.enterContext(patch.object(server_auth.time, 'time', return_value=10000.0))
        self.url = 'https://cryosparc.example.org'
        self.password = 'not-a-real-password'
        self.profiles = {'one': 'person1@example.test', 'two': 'person2@example.test'}
        self.tokens = {uid: 'mock-bearer-'+uid for uid in self.profiles}
        self.api = Mock()
        self.api.config.get_version.return_value = 'v5.1.3'
        self.api.login.side_effect = self._login
        self.factory = Mock(side_effect=self._factory)
        self.http = Mock(side_effect=lambda **kw: Mock())
        sdk = SimpleNamespace(__version__='5.1.0', tools=SimpleNamespace(CryoSPARC=UncachedClient))
        self.enterContext(patch.dict(sys.modules, {
            'cryosparc': sdk,
            'cryosparc.tools': sdk.tools,
            'cryosparc.api': SimpleNamespace(APIClient=self.factory),
            'cryosparc.constants': SimpleNamespace(API_SUFFIX='/api/cmd'),
            'httpx': SimpleNamespace(Client=self.http),
        }))

    def _login(self, *, grant_type, username, password, expires_in):
        if grant_type != 'password' or password != sha256(self.password.encode()).hexdigest():
            raise ValueError(f'Upstream details of {username} {password}')
        uid = next(uid for uid, email in self.profiles.items() if email == username.lower())
        return SimpleNamespace(token_type='bearer', access_token=self.tokens[uid])

    def _factory(self, *, http_client, auth, headers):
        if auth is None:
            return self.api
        uid = next(uid for uid, token in self.tokens.items() if auth == token)
        def me():
            if self.tokens.get(uid) != auth:
                raise ValueError('Revoked token '+auth)
            return SimpleNamespace(id=uid, emails=[SimpleNamespace(address=self.profiles[uid])])
        return SimpleNamespace(users=SimpleNamespace(me=me), config=self.api.config, health=lambda: "OK")

    def sign_in(self, uid='one'):
        return server_auth.authenticate(self.url, self.profiles[uid].upper(), self.password, ttl=120)

    def test_memory_only_session_is_bound_to_user_and_instance(self):
        a, b = self.sign_in(), self.sign_in('two')
        self.assertEqual(a, dict(user_id='one', email=self.profiles['one'], token=self.tokens['one'],
                                 url=self.url, expires=10120))
        self.assertEqual(self.api.login.call_args.kwargs['expires_in'], 120)
        self.assertTrue(server_auth.validate(self.url, a))
        with patch('builtins.print'):
            for auth in [a, b, a]:
                login = server_auth.worker_login(self.url, json.loads(json.dumps(auth)))
                self.assertNotIn(auth['token'], repr(login))
                opts = SimpleNamespace(project='P2', instance_info=login)
                self.assertEqual(cs_bridge.connect(opts), (auth['user_id'], 'P2'))
        self.assertEqual(self.api.login.call_count, 2)
        for call in self.http.call_args_list:
            self.assertEqual(call.kwargs['base_url'], self.url+'/api/cmd')
            self.assertFalse(call.kwargs['trust_env'])
            self.assertFalse(call.kwargs['follow_redirects'])
        self.assertEqual(list(self.home.iterdir()), [])

    def test_invalid_or_substituted_session_is_rejected(self):
        auth = self.sign_in()
        for changed in [dict(url=self.url+'/other'), dict(user_id='two'), dict(email=self.profiles['two']),
                        dict(token=self.tokens['two']), dict(token=''), dict(expires=float('nan')),
                        dict(expires=9999)]:
            with self.subTest(keys=list(changed)), self.assertRaises(RuntimeError):
                server_auth.validate(self.url, {**auth, **changed})
        self.api.config.get_version.return_value = 'v5.0.1'
        with self.assertRaises(RuntimeError):
            server_auth.worker_login(self.url, auth)

    def test_expiry_or_revocation_prevents_subsequent_job_connections(self):
        login = server_auth.worker_login(self.url, self.sign_in())
        self.now.return_value = 10120.0
        before = self.factory.call_count
        with self.assertRaisesRegex(RuntimeError, "Sign in again"):
            cs_bridge.client(login)
        self.assertEqual(before, self.factory.call_count)
        self.now.return_value = 10050.0
        del self.tokens['one']
        with self.assertRaisesRegex(RuntimeError, "Sign in again"):
            cs_bridge.client(login)
        self.assertEqual(self.api.login.call_count, 1)

    def test_worker_never_falls_back_to_a_settings_file_or_cached_account(self):
        with (patch.dict(os.environ, LIVE_PICKER_SERVER_WORKER='1'),
              patch.object(cs_bridge, 'read_json') as read,
              patch.object(cs_bridge.Login, 'open') as cached):
            for login in (None, self.home/'instance_info.json', cs_bridge.Login(self.url, self.profiles['one'])):
                with self.assertRaisesRegex(RuntimeError, "Sign in again"):
                    cs_bridge.client(login)
            read.assert_not_called()
            cached.assert_not_called()
            verified = server_auth.worker_login(self.url, self.sign_in())
            client, _ = cs_bridge.client(verified)
            self.assertEqual(client.find_project('P1'), ('one', 'P1'))

    def test_unsupported_versions_and_missing_or_unexpected_identity(self):
        self.api.config.get_version.return_value = 'v5.10.0'
        with self.assertRaises(RuntimeError):
            self.sign_in()
        self.api.config.get_version.return_value = 'v5.1.0'
        for uid, email in [('0'*24, self.profiles['one']), ('one', self.profiles['two'])]:
            self.factory.side_effect = [self.api, SimpleNamespace(config=self.api.config, users=SimpleNamespace(
                me=lambda: SimpleNamespace(id=uid, emails=[SimpleNamespace(address=email)])))]
            with self.subTest(uid=uid), self.assertRaises(RuntimeError):
                self.sign_in()

    def test_no_fallback_for_empty_or_insecure_requests(self):
        for url in ['http://cryosparc.example.org', 'http://localhost@cryosparc.example.org',
                    'https://username:password@cryosparc.example.org', 'file:///x', 'https://']:
            with self.assertRaises(RuntimeError):
                server_auth.authenticate(url, self.profiles['one'], self.password)
        for email, password in [('', self.password), (self.profiles['one'], '')]:
            with self.assertRaises(RuntimeError):
                server_auth.authenticate(self.url, email, password)
        self.factory.assert_not_called()
        self.assertEqual(server_auth.authenticate('http://127.0.0.1:39000', self.profiles['one'],
                                                  self.password)['user_id'], 'one')

    def test_transport_outage_is_distinct_from_revocation(self):
        auth = self.sign_in()
        self.factory.side_effect = TimeoutError('private')
        with self.assertRaises(server_auth.ValidationUnavailable) as caught:
            server_auth.validate(self.url,auth)
        self.assertIsNone(caught.exception.__context__)
        self.assertNotIn('private',str(caught.exception))
        self.factory.side_effect = ValueError('invalid')
        with self.assertRaises(RuntimeError) as caught:
            server_auth.validate(self.url,auth)
        self.assertNotIsInstance(caught.exception,server_auth.ValidationUnavailable)

    def test_sensitive_failure_details_are_discarded(self):
        auth = self.sign_in()
        error = ' '.join([self.profiles['one'], self.password, sha256(self.password.encode()).hexdigest(),
                          self.tokens['one']])
        self.factory.side_effect = RuntimeError(error)
        output = io.StringIO()
        with patch('sys.stdout', output), patch('sys.stderr', output):
            for call in [self.sign_in, lambda: server_auth.validate(self.url, auth)]:
                with self.assertRaises(RuntimeError) as exc:
                    call()
                self.assertIsNone(exc.exception.__context__)
                for secret in error.split():
                    self.assertNotIn(secret, str(exc.exception))
        self.assertEqual(output.getvalue(), '')


class WorkerProjectTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, LIVE_PICKER_SERVER_WORKER='1'))
        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.base/'P1'
        self.job = self.root/'J1'
        self.job.mkdir(parents=True)
        self.project = SimpleNamespace(dir=self.root, download_file=Mock())
        self.outside = self.base/'outside.mrc'
        self.outside.write_bytes(b'outside')

    def test_traversal_outside_absolute_override_and_links_denied(self):
        (self.job/'link').symlink_to(self.outside)
        (self.job/'dir').symlink_to(self.base)
        os.mkfifo(self.job/'pipe')
        for name in ('../outside.mrc', str(self.outside), '>'+str(self.outside),
                     'J1/../../outside.mrc', 'J1/link', 'J1/dir/outside.mrc', 'J1/pipe',
                     '%2e%2e/outside.mrc', '..\\outside.mrc', 'J1/../J1/image.mrc', 'J1', '',
                     'https://other.example/image.mrc', 'file:///outside.mrc'):
            with (self.subTest(name=name), self.assertRaises(ValueError),
                  cs_bridge.local_file(self.project, name, None)):
                self.fail('Unexpected project access')
        with (self.assertRaises(ValueError),
              cs_bridge.local_file(self.project, 'outside.mrc', self.base)):
            self.fail('Unexpected project mount override')
        self.project.download_file.assert_not_called()

    def test_file_pinned_across_symlink_substitution_and_mmap(self):
        import numpy as np
        file = self.job/'image.npy'
        data = np.arange(10)
        for name in ('J1/image.npy', '>J1/image.npy', str(file)):
            np.save(file, data)
            with cs_bridge.local_file(self.project, name, None) as mounted:
                file.unlink()
                file.symlink_to(self.outside)
                np.testing.assert_array_equal(np.load(mounted, mmap_mode='r', allow_pickle=False), data)
            file.unlink()
        self.project.download_file.assert_not_called()

    def test_unmounted_file_uses_only_relative_project_download(self):
        def download(name, target):
            self.assertEqual(name, 'J1/file.mrc')
            target.write_bytes(b'project')
        self.project.download_file.side_effect = download
        self.project.dir = self.base/'missing'
        with cs_bridge.local_file(self.project, str(self.project.dir/'J1/file.mrc'), None) as path:
            self.assertEqual(path.read_bytes(), b'project')
        self.assertFalse(path.exists())
        self.project.download_file.assert_called_once()

    def test_personal_mount_override_and_external_images_still_work(self):
        with patch.dict(os.environ, LIVE_PICKER_SERVER_WORKER='0'):
            for name, mount in [(str(self.outside), None), ('outside.mrc', self.base)]:
                with cs_bridge.local_file(self.project, name, mount) as path:
                    self.assertEqual(path, self.outside)


if __name__ == '__main__':
    unittest.main()
