# SPDX-License-Identifier: AGPL-3.0-only
"""Local RELION identities. Only the gateway reads the password database."""
from contextlib import closing, contextmanager
import hashlib
import os
from pathlib import Path
import re
import secrets
import sqlite3
import stat
import time


def _credentials(username, password):
    if not isinstance(username, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{2,39}', username):
        raise ValueError('Use 3–40 letters (A–Z), numbers, dots, hyphens or underscores. '
                         'Start with a letter or number.')
    if not isinstance(password, str) or not 12 <= len(password) <= 256:
        raise ValueError('Use a password with 12–256 characters.')
    try:
        return username.lower(), password.encode('utf-8')
    except UnicodeEncodeError:
        raise ValueError('Enter a valid Unicode password.') from None


def _scrypt_v1(password, salt):
    try:
        return hashlib.scrypt(password, salt=salt, n=2**17, r=8, p=1, dklen=32, maxmem=256*1024**2)
    except (AttributeError, MemoryError, ValueError):
        raise RuntimeError('Local password verification is unavailable.') from None


def _identity(name, uid):
    return dict(url='relion-local', user_id=uid, email=name, expires=time.time()+43200,
                relion_only=True)


class RelionAccounts:
    """Persistent identities scoped to one private server installation."""

    def __init__(self, folder: Path):
        self.path = Path(folder).absolute()/'accounts.sqlite3'
        with self._database(create=True) as db:
            db.execute('''CREATE TABLE IF NOT EXISTS accounts_v1 (
                username TEXT PRIMARY KEY NOT NULL, uid TEXT UNIQUE NOT NULL,
                salt BLOB NOT NULL, verifier BLOB NOT NULL)''')

    @contextmanager
    def _database(self, *, create=False):
        try:
            if create:
                self.path.parent.mkdir(mode=0o700, exist_ok=True)
            folder = self.path.parent.lstat()
            if not stat.S_ISDIR(folder.st_mode) or folder.st_uid != os.getuid() or folder.st_mode & 0o077:
                raise RuntimeError('Use a private, server-owned account directory (mode 700).')
            if create:
                # SQLite otherwise chooses permissions based on the process umask.
                try:
                    os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
                except FileExistsError:
                    pass
            file = self.path.lstat()
            if (not stat.S_ISREG(file.st_mode) or file.st_uid != os.getuid()
                    or file.st_mode & 0o077 or file.st_nlink != 1):
                raise RuntimeError('Use a private, server-owned account database (mode 600).')
            # Independent connections for concurrent requests. Never recreate a lost database.
            with closing(sqlite3.connect(self.path.as_uri()+'?mode=rw', uri=True)) as db, db:
                yield db
        except (OSError, sqlite3.Error):
            raise RuntimeError('The local account database is unavailable.') from None

    def create(self, username, password):
        name, secret = _credentials(username, password)
        uid, salt = secrets.token_hex(16), secrets.token_bytes(16)
        verifier = _scrypt_v1(secret, salt)
        with self._database() as db:
            inserted = db.execute('INSERT OR IGNORE INTO accounts_v1 VALUES (?,?,?,?)',
                                  (name, uid, salt, verifier)).rowcount
        if inserted != 1:
            raise PermissionError()
        return _identity(name, uid)

    def authenticate(self, username, password):
        try:
            name, secret = _credentials(username, password)
        except ValueError:
            raise PermissionError() from None
        with self._database() as db:
            row = db.execute('SELECT uid, salt, verifier FROM accounts_v1 WHERE username=?',
                             (name,)).fetchone()
        # Unknown names cost the same password derivation as known names.
        uid, salt, expected = row if row else (None, bytes(16), bytes(32))
        if not secrets.compare_digest(_scrypt_v1(secret, salt), expected) or uid is None:
            raise PermissionError()
        return _identity(name, uid)
