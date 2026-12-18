# SPDX-License-Identifier: AGPL-3.0-only
"""Select a CryoSPARC tools v5 session without storing a picker password."""
from hashlib import sha256
import os
import re
import subprocess
import sys
from urllib.parse import urlsplit
import warnings

from cs_bridge import Login, client


def server_url(value):
    # Accept the server address or a copied CryoSPARC project/job link.
    if not value or not value.isprintable() or any(c.isspace() for c in value) or "\\" in value:
        raise ValueError("Enter the CryoSPARC URL including http:// or https:// and any port.")
    url = urlsplit(value)
    if (url.scheme not in ("https", "http") or not url.hostname or url.username is not None
            or url.password is not None or url.port == 0 or url.query or (url.fragment and "/browse/" not in url.path)):
        raise ValueError("Use the full CryoSPARC URL without credentials or query parameters.")
    path = url.path.split("/browse/", 1)[0].rstrip("/")
    return f"{url.scheme}://{url.netloc}{path}"


def accounts():
    from cryosparc.auth import InstanceAuthSessions
    # The SDK filters expired sessions. Treat malformed data as an error so the
    # login command cannot silently replace another user's invalid session file.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        try:
            sessions = InstanceAuthSessions.load()
        except Exception:
            raise ValueError("Cannot read the cryosparc-tools sessions. Check its auth.json file.") from None
    return [Login(url, email) for url, users in sessions.root.items() for email in users.root
            if url.isprintable() and email and email.isprintable()]


def sign_in():
    from cryosparc.auth import get_default_auth_config_path
    path = get_default_auth_config_path()
    if path.is_symlink() or (path.exists() and (path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077)):
        raise ValueError(f"Protect your cryosparc-tools session file with chmod 600 before login. File {path}")
    url = server_url(input("CryoSPARC URL (include scheme and port): ").strip())
    email = input("CryoSPARC email: ").strip()
    if not email or not email.isprintable() or any(c.isspace() for c in email):
        raise ValueError("Enter your CryoSPARC email.")
    print(f"Signing in to {url} with cryosparc-tools. Enter your usual CryoSPARC password.", flush=True)
    # Only the official CLI handles the password, directly on the terminal.
    # Abort if getpass cannot turn off echo. Never forward SDK error dumps.
    cmd = [sys.executable, "-I" if sys.flags.isolated else "-P", "-W", "error::getpass.GetPassWarning", "-m", "cryosparc.tools",
           "login", "--url", url, "--email", email]
    if subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE).returncode:
        raise ValueError("Sign-in failed. Check the server URL, VPN and login, and use a private terminal "
                         "that supports hidden input.")
    return Login(url, email)


def select_account(*, renew=False, interactive=False):
    available = accounts()
    if not renew and len(available) == 1:
        return available[0]
    if not interactive or not sys.stdin.isatty():
        if available and not renew:
            raise ValueError("Multiple CryoSPARC sessions. Select an account in an interactive terminal "
                             "or specify --instance-info PATH.")
        raise ValueError("No usable CryoSPARC login. Run with --login in an interactive terminal "
                         "or supply --instance-info PATH.")
    if available and not renew:
        for i, item in enumerate(available, 1):
            print(f"{i}. {item.email} at {server_url(item.url)}")
        choice = input("Choose account number, or 0 to sign in: ").strip()
        if not choice.isdecimal() or not 0 <= int(choice) <= len(available):
            raise ValueError("Choose one of the listed account numbers.")
        if int(choice):
            return available[int(choice)-1]
    return sign_in()


def verify(info):
    import cryosparc
    if isinstance(info, Login):
        server_url(info.url)
    cs, version = client(info)
    minor = re.match(r"v?(5\.\d+)", version)[1]
    if ".".join(cryosparc.__version__.split(".")[:2]) != minor:
        raise ValueError(f"The server runs CryoSPARC {minor}. Restart with --setup --cs-version {minor}.")
    url = server_url(cs.base_url)
    print(f"Connected to CryoSPARC {version} at {url}" +
          (f" as {info.email}" if isinstance(info, Login) else " using the settings file."), flush=True)
    return url


def sample_root(data, info):
    if isinstance(info, Login):
        identity = server_url(info.url) + "\n" + info.email
        return data/"accounts"/sha256(identity.encode()).hexdigest()[:20]/"samples"
    return data/"samples"
