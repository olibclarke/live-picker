# SPDX-License-Identifier: AGPL-3.0-only
"""Local account isolation, storage and concurrent registration."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from relion_accounts import RelionAccounts


class RelionAccountTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))/'local accounts'
        self.store = RelionAccounts(self.root)
        self.secret = '  example password α  '

    def test_identity_survives_restart_without_a_token(self):
        with patch('relion_accounts.time.time', return_value=400):
            profile = self.store.create('User.A-1_2', self.secret)
        self.assertRegex(profile['user_id'], r'^[a-f0-9]{32}$')
        self.assertEqual(profile, dict(user_id=profile['user_id'], url='relion-local',
                                      email='user.a-1_2', relion_only=True, expires=43600))
        reopened = RelionAccounts(self.root)
        with patch('relion_accounts.time.time', return_value=900):
            self.assertEqual(reopened.authenticate('USER.A-1_2', self.secret),
                             dict(profile, expires=44100))
        for username, password in [('user.a-1_2', self.secret.strip()), ('absent', self.secret)]:
            with self.assertRaises(PermissionError) as exc:
                reopened.authenticate(username, password)
            self.assertEqual(str(exc.exception), '')

    def test_passwords_are_salted_and_preserved_at_both_limits(self):
        longest = 'λ'*256
        users = [self.store.create(name, longest) for name in ('123', 'a'*40)]
        self.assertNotEqual(users[0]['user_id'], users[1]['user_id'])
        with self.assertRaises(PermissionError):
            self.store.authenticate('123', longest[:-1]+'a')
        with closing(sqlite3.connect(self.store.path)) as db:
            rows = db.execute('SELECT salt, verifier FROM accounts_v1').fetchall()
        for i, length in enumerate((16, 32)):
            self.assertEqual(len({row[i] for row in rows}), 2)
            self.assertTrue(all(len(row[i]) == length for row in rows))
        self.assertNotIn(longest.encode(), self.store.path.read_bytes())
        self.store.create('short', 'a'*12)

    def test_invalid_credentials(self):
        invalid = [(name, self.secret) for name in
                   ('a', 'a'*41, 'a@example.org', ' USER', '.ab', 'x/y', 'Kelvin', None)]
        invalid += [('abc', password) for password in ('p'*11, 'p'*257, None, 'invalid\ud800text')]
        for fields in invalid:
            with self.assertRaises(ValueError):
                self.store.create(*fields)
            with self.assertRaises(PermissionError):
                self.store.authenticate(*fields)

    def test_concurrent_creation_cannot_replace_a_password(self):
        barrier = Barrier(2)
        def register(fields):
            store = RelionAccounts(self.root)
            barrier.wait(timeout=10)
            try:
                return store.create(*fields)['user_id']
            except PermissionError:
                return None
        attempts = [('Alice', self.secret), ('ALICE', self.secret+'x')]
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(register, attempts))
        self.assertEqual(results.count(None), 1)
        for fields, uid in zip(attempts, results):
            if uid:
                self.assertEqual(self.store.authenticate(*fields)['user_id'], uid)
            else:
                with self.assertRaises(PermissionError):
                    self.store.authenticate(*fields)

    def test_unsafe_paths_fail_closed(self):
        self.assertEqual(self.root.stat().st_mode & 0o777, 0o700)
        path = self.store.path
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        alias = self.root.parent/'alias'
        alias.symlink_to(self.root)
        with self.assertRaises(RuntimeError):
            RelionAccounts(alias)
        path.chmod(0o644)
        with self.assertRaises(RuntimeError):
            self.store.authenticate('alice', self.secret)
        other = path.rename(self.root/'original')
        other.chmod(0o600)
        with self.assertRaises(RuntimeError):
            self.store.authenticate('alice', self.secret)
        self.assertFalse(path.exists())
        path.symlink_to(other)
        with self.assertRaises(RuntimeError):
            RelionAccounts(self.root)
