# SPDX-License-Identifier: AGPL-3.0-only
"""Regression checks for one-use, peer-bound login forms on trusted lab HTTP."""
from base64 import b64decode, urlsafe_b64encode
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlencode

from nacl.public import Box, PrivateKey, PublicKey

import lab_login
from test_server_ui import Page


class LabLoginTests(unittest.TestCase):
    peer = "127.0.0.1"

    def setUp(self):
        self.login = lab_login.LabLogin()

    def page(self):
        return Page(self.login.page("lab.example.org", "", self.peer))

    def packet(self, values, *, body=None):
        """Simulate the browser with a separate client key pair."""
        public, = [item["value"] for item in self.page().elements("input") if item.get("name") == "key"]
        sender = PrivateKey.generate()
        target = PublicKey(b64decode(public))
        if body is None:
            body = json.dumps(values, ensure_ascii=False).encode().ljust(4096)
        encrypted = Box(sender, target).encrypt(body)
        box = urlsafe_b64encode(bytes(sender.public_key) + encrypted).decode("ascii")
        return parse_qs(urlencode(dict(key=public, box=box)), strict_parsing=True)

    def test_http_form_cannot_submit_plaintext_even_without_javascript(self):
        page = self.page()
        form, = page.elements("form")
        self.assertEqual((form["method"], form["action"]), ("post", "/picker/login"))
        names = {i["name"] for i in page.elements("input") if "name" in i}
        self.assertEqual(names, {"key", "box"})
        self.assertTrue(all(i["type"] == "hidden" for i in page.elements("input") if "name" in i))
        self.assertIn("disabled", page.elements("button")[0])
        self.assertFalse(any("src" in s for s in page.elements("script")))
        self.assertIn(b"Lab HTTP", self.login.page("lab.example.org", "", self.peer))
        with self.assertRaises(ValueError):
            self.login.open(dict(email=["name"], password=["test"]), self.peer)

    def test_relion_http_fields_and_templates_are_nameless(self):
        for mode in ("login", "relion-login", "relion-register"):
            with self.subTest(mode=mode):
                body = self.login.page("host", "Try again", self.peer, relion=True,
                                       relion_accounts="register", mode=mode)
                page = Page(body)
                form, = page.elements("form")
                self.assertEqual(form["action"], "/picker/" + mode)
                inputs = page.elements("input")
                self.assertEqual([i["name"] for i in inputs if "name" in i], ["key", "box"])
                self.assertTrue(all(i["type"] == "hidden" for i in inputs if "name" in i))
                self.assertEqual(sum(i.get("id") == "password" for i in inputs), 3)
                submit, = [i for i in page.elements("button") if i["type"] == "submit"]
                self.assertIn("disabled", submit)
                self.assertTrue(all("name" not in i for i in page.elements("button")))

    def test_encrypted_action_binding(self):
        credentials = ["user", "Example test password"]
        for mode in ("login", "relion-login", "relion-register", "other"):
            for suffix in ([], ["login"], ["relion-login"], ["relion-register"], ["other"],
                           ["relion-register", "relion-login"]):
                with self.subTest(mode=mode, suffix=suffix):
                    form = self.packet(credentials + suffix)
                    if (mode == "login" and not suffix or
                            mode in ("relion-login", "relion-register") and suffix == [mode]):
                        self.assertEqual(self.login.open(form, self.peer, mode=mode),
                                         {"email": [credentials[0]], "password": [credentials[1]]})
                    else:
                        with self.assertRaises(ValueError):
                            self.login.open(form, self.peer, mode=mode)
                    with self.assertRaises(ValueError):
                        self.login.open(form, self.peer, mode=mode)

    def test_untouched_browser_library(self):
        asset = Path(lab_login.__file__).with_name("tweetnacl.js").read_bytes()
        self.assertEqual(sha256(asset).hexdigest(),
                         "6bcd37a3b20dce913f82d4b23e4e2b661058b4b953df8a3f8c45d56ac4f72447")
        self.assertNotIn(b"</script", asset.lower())
        self.assertIn(asset, self.login.page("lab.example.org", "", self.peer))

    def test_peer_binding_and_atomic_one_time_use(self):
        email, password = "example+person@example.org", "Test & + = ? ' 𝝅"
        form = self.packet([email, password])
        with self.assertRaises(ValueError):
            self.login.open(form, "other")
        def send(_):
            try:
                return self.login.open(form, self.peer)
            except ValueError:
                return None
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = [value for value in pool.map(send, range(12)) if value]
        self.assertEqual(results, [dict(email=[email], password=[password])])

    def test_tampering_consumes_key_and_malformed_inputs_fail_closed(self):
        first = self.packet(["one", "test"])
        other = self.packet(["two", "test"])
        for form in [dict(first, box=other["box"]), first, dict(other, box=["!"]),
                     dict(key=["x", "y"], box=["z"]), self.packet(["one", "test"],body=b"{}"),
                     self.packet(["one", 42]), self.packet(dict(email="one", password="test"))]:
            with self.assertRaises(ValueError):
                self.login.open(form, self.peer)

    def test_expiry_and_eviction(self):
        self.login.capacity = 2
        with patch("lab_login.time.monotonic", return_value=10) as now:
            a, b, c = [self.packet(["one", "test"]) for _ in range(3)]
            with self.assertRaises(ValueError):
                self.login.open(a, self.peer)
            self.assertEqual(self.login.open(b, self.peer)["email"], ["one"])
            now.return_value += self.login.lifetime
            with self.assertRaises(ValueError):
                self.login.open(c, self.peer)
