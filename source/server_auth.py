# SPDX-License-Identifier: AGPL-3.0-only
"""CryoSPARC 5.1 authentication for isolated Live Picker workers.

The gateway alone accepts a password. The returned dictionary contains a
bearer secret for a private worker pipe. Never log it or send it to a browser.
"""
from dataclasses import dataclass, field
from hashlib import sha256
import math
import re
import time
from urllib.parse import urlsplit

from cs_bridge import Login


def _endpoint(url):
    """The caller supplies the configured instance, never a form field."""
    if not isinstance(url, str) or not url.isprintable() or '\\' in url or any(c.isspace() for c in url):
        raise ValueError()
    parts = urlsplit(url)
    if (not parts.hostname or parts.username is not None or parts.password is not None
            or parts.query or parts.fragment or parts.port == 0):
        raise ValueError()
    if parts.scheme != 'https' and not (
            parts.scheme == 'http' and parts.hostname in ('localhost', '127.0.0.1', '::1')):
        raise ValueError()
    return url.rstrip('/')


def _v51(version):
    if not re.fullmatch(r'v?5\.1(?:\.\d+)?', version):
        raise ValueError()


def _api(url, token=None, timeout=10):
    # Import tools first to register the SDK's typed models and streams.
    from cryosparc import __version__, tools
    from cryosparc.api import APIClient
    from cryosparc.constants import API_SUFFIX
    import httpx
    _v51(__version__)
    transport = httpx.Client(base_url=url+API_SUFFIX, timeout=timeout, trust_env=False,
                             follow_redirects=False)
    try:
        api = APIClient(http_client=transport, auth=token,
                        headers={'User-Agent': 'cryosparc-tools/'+__version__})
        return api, transport
    except Exception:
        transport.close()
        raise


def _identity(api, email):
    user = api.users.me()
    _v51(api.config.get_version())
    # CryoSPARC's User model defaults to 24 zeroes if _id was missing.
    if (not isinstance(user.id, str) or not user.id or user.id == '0'*24
            or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', user.id)):
        raise ValueError()
    for item in user.emails:
        if item.address.casefold() == email.casefold():
            return user.id, item.address
    raise ValueError()


def authenticate(url, email, password, *, ttl=43200):
    """Exchange credentials once using the same login operation as the v5 CLI."""
    try:
        url = _endpoint(url)
        if (not isinstance(email, str) or not email or len(email) > 320
                or not email.isprintable() or any(c.isspace() for c in email)
                or not isinstance(password, str) or not password
                or type(ttl) is not int or not 1 <= ttl <= 86400):
            raise ValueError()
        api, transport = _api(url)
        try:
            expires = time.time() + ttl
            token = api.login(grant_type='password', username=email,
                              password=sha256(password.encode()).hexdigest(), expires_in=ttl)
        finally:
            transport.close()
        if token.token_type != 'bearer' or not isinstance(token.access_token, str) or not token.access_token:
            raise ValueError()
        api, transport = _api(url, token.access_token)
        try:
            user_id, verified = _identity(api, email)
        finally:
            transport.close()
        if time.time() >= expires:
            raise ValueError()
        return dict(url=url, user_id=user_id, email=verified,
                    token=token.access_token, expires=expires)
    except Exception:
        # SDK error details may contain form fields, server output or headers.
        pass
    raise RuntimeError("CryoSPARC sign-in failed. Check your account and the server connection.")


@dataclass(frozen=True)
class _WorkerLogin(Login):
    user_id: str
    token: str = field(repr=False)
    expires: float
    failure = "CryoSPARC session unavailable. Sign in again."

    def _checked(self, timeout):
        if time.time() >= self.expires:
            raise ValueError()
        api, transport = _api(self.url, self.token, timeout)
        try:
            if _identity(api, self.email)[0] != self.user_id:
                raise ValueError()
            return api, transport
        except Exception:
            transport.close()
            raise

    def open(self, client_type):
        # The 5.1 high-level constructor always reads the CLI cache for
        # passwordless connections. Supply its two fields with the SDK's
        # authenticated APIClient instead, retaining all controller methods.
        class WorkerClient(client_type):
            def __init__(self, url, api):
                self.base_url = url
                self.api = api

        api, _ = self._checked(timeout=300)
        return WorkerClient(self.url, api)


class ValidationUnavailable(RuntimeError):
    """Identity is unknown until the next successful server check."""


def _temporary_failure(exc):
    # The SDK can wrap an underlying HTTP exception. Never log its text.
    try:
        import httpx
        transport_error = httpx.TransportError
    except (ImportError, AttributeError):
        transport_error = ConnectionError
    for _ in range(6):
        if exc is None:
            break
        status = getattr(getattr(exc,'response',None),'status_code',None)
        if status is None:
            status = getattr(exc,'status_code',None)
        if isinstance(status,int):
            return status in (408,429) or 500<=status<600
        if isinstance(exc,(TimeoutError,ConnectionError,transport_error)):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def worker_login(url, auth):
    """Verify the pipe's user and instance before granting workspace access."""
    try:
        url = _endpoint(url)
        if (auth['url'] != url or not isinstance(auth['token'], str) or not auth['token']
                or not math.isfinite(auth['expires'])):
            raise ValueError()
        login = _WorkerLogin(url, auth['email'], auth['user_id'], auth['token'], auth['expires'])
        _, transport = login._checked(timeout=10)
        transport.close()
        return login
    except Exception as exc:
        temporary = _temporary_failure(exc)
    if temporary:
        raise ValidationUnavailable("CryoSPARC could not verify your session. Please retry.")
    raise RuntimeError(_WorkerLogin.failure)


def validate(url, auth):
    """Recheck a gateway session against the configured instance."""
    worker_login(url, auth)
    return True
