# SPDX-License-Identifier: AGPL-3.0-only
"""Check public sign-in and the signed-in version of each picker page."""
from base64 import b64decode
from html.parser import HTMLParser
from pathlib import Path
import re
import unittest

import server_ui


class Page(HTMLParser):
    def __init__(self, body):
        super().__init__()
        self.tags = []
        self.feed(body.decode())
        self.close()

    def elements(self, tag):
        return [attrs for name, attrs in self.tags if name == tag]

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


class ServerUITests(unittest.TestCase):
    picker_pages = ("sample_hub.html", "review.html", "filament_review.html", "teach_review.html")

    def test_picker_pages_share_the_sign_in_palette(self):
        # The same pages also run as standalone HTML without a stylesheet request.
        def palette(html):
            root = re.search(r":root\s*\{([^}]+)\}", html)[1]
            return dict(re.findall(r"--([\w-]+)\s*:\s*(#[\da-fA-F]{6})\b", root))

        expected = palette(server_ui.login_page("host").decode())
        self.assertEqual(expected["accent"], "#b9d9eb")
        source = Path(server_ui.__file__).parent
        for name in self.picker_pages:
            with self.subTest(page=name):
                html = server_ui.signed_page((source / name).read_bytes(), "alice@example.org").decode()
                colors = palette(html)
                self.assertEqual({key: colors.get(key) for key in expected}, expected)
                used = set(re.findall(r"var\((--[\w-]+)", html))
                defined = set(re.findall(r"(--[\w-]+)\s*:", html))
                defined.update(re.findall(r"""setProperty\(["'](--[\w-]+)["']""", html))
                self.assertFalse(used - defined, used - defined)

    def test_login_embeds_public_maps_without_contacting_an_image_host(self):
        from io import BytesIO
        from PIL import Image
        body = server_ui.login_page("host", relion=True, relion_accounts="register")
        self.assertNotIn(b'url(http', body)
        self.assertFalse(Page(body).elements("img"))
        assets = re.findall(rb'url\(data:image/webp;base64,([^)]+)\)', body)
        self.assertEqual(len(assets), 3)
        self.assertEqual(len(set(assets)), 3)
        for encoded in assets:
            with Image.open(BytesIO(b64decode(encoded, validate=True))) as surface:
                self.assertEqual((surface.format, surface.mode), ("WEBP", "RGBA"))
                surface.load()
        for accession in (b"EMD-74445", b"EMD-73881", b"EMD-73814"):
            self.assertIn(accession, body)

    def test_login(self):
        body = server_ui.login_page("cryosparc.example.org")
        page = Page(body)
        form, = page.elements("form")
        self.assertEqual((form["method"], form["action"]), ("post", "/login"))
        fields = page.elements("input")
        self.assertEqual([(a["name"], a["type"], a["autocomplete"]) for a in fields],
                         [("email", "email", "username"), ("password", "password", "current-password")])
        self.assertTrue(all("required" in a and "value" not in a for a in fields))
        self.assertEqual({a["href"] for a in page.elements("a")}, {"/license", "/source.zip"})
        # no-referrer makes Chromium send Origin: null on a form POST.
        self.assertIn({"name": "referrer", "content": "same-origin"}, page.elements("meta"))
        self.assertNotIn(b'role="alert"', body)
        self.assertIn(b"cryosparc.example.org", body)
        self.assertEqual(page.elements("script"), [{"id": "login-feedback"}])
        # HTTPS still works as a native form with JavaScript disabled.
        self.assertNotIn("disabled", page.elements("button")[0])

    def test_password_return_uses_the_sign_in_button(self):
        for key in (None, "test-key"):
            with self.subTest(lab_http=bool(key)):
                body = server_ui.login_page("host", lab_key=key, relion=True, relion_accounts="register")
                feedback = body.split(b'<script id="login-feedback">')[1].split(b"</script>")[0]
                self.assertIn(b'form.addEventListener("keydown"', feedback)
                self.assertIn(b'event.target.id !== "password"', feedback)
                self.assertIn(b'event.key !== "Enter"', feedback)
                self.assertIn(b'event.isComposing', feedback)
                self.assertIn(b'event.preventDefault()', feedback)
                self.assertIn(b'submit.click()', feedback)
                self.assertNotIn(b'form.submit()', feedback)

    def test_login_progress_is_announced_outside_the_busy_form(self):
        for options in ({}, dict(relion=True, relion_accounts="register", mode="relion-register")):
            with self.subTest(options=options):
                body = server_ui.login_page("host", **options)
                after = Page(body.partition(b"</form>")[2])
                self.assertIn({"id": "login-status", "role": "status"}, after.elements("span"))
                self.assertIn(b'prefers-reduced-motion', body)
                self.assertNotIn(b'aria-busy="true"', body)

    def test_relion_source_does_not_automatically_allow_local_accounts(self):
        for relion, accounts in ((False, True), (True, False), (True, "disabled")):
            with self.subTest(relion=relion, accounts=accounts):
                body = server_ui.login_page("host", relion=relion, relion_accounts=accounts,
                                            mode="relion-register")
                self.assertEqual(b"under New sample" in body, relion)
                self.assertNotIn(b"relion-login", body)
                self.assertNotIn(b"relion-register", body)
                self.assertEqual(Page(body).elements("script"), [{"id": "login-feedback"}])
                self.assertEqual(Page(body).elements("form")[0]["action"], "/login")

    def test_local_login_and_registration(self):
        for accounts in (True, "register", "login"):
            for mode in ("login", "relion-login", "relion-register"):
                with self.subTest(accounts=accounts, mode=mode):
                    body = server_ui.login_page("host", "Check account", relion=True,
                                                relion_accounts=accounts, mode=mode)
                    signup = accounts != "login"
                    active = mode if signup or mode != "relion-register" else "login"
                    self.assertEqual(b'id="toggle-register"' in body, signup)
                    self.assertEqual(b'data-action="/relion-register"' in body, signup)
                    self.assertIn(b'data-action="/relion-login"', body)
                    self.assertIn(b"no CryoSPARC access", body)
                    self.assertIn(b"under New sample", body)
                    # Templates after the form hold inert alternatives only.
                    page = Page(body.partition(b"</form>")[0])
                    form, = page.elements("form")
                    self.assertEqual((form["method"], form["action"]), ("post", "/" + active))
                    user, password = page.elements("input")
                    self.assertEqual((user["name"], password["name"]), ("email", "password"))
                    self.assertEqual(user["type"], "email" if active == "login" else "text")
                    self.assertEqual(password["type"], "password")
                    self.assertTrue(all("required" in f and "value" not in f for f in (user, password)))
                    if active != "login":
                        self.assertEqual((user["minlength"], user["maxlength"]), ("3", "40"))
                        self.assertEqual((password["minlength"], password["maxlength"]), ("12", "256"))
                        self.assertIn("pattern", user)
                    self.assertEqual("new-password" in password["autocomplete"], active == "relion-register")
                    self.assertIn(b'role="alert"', body)

    def test_escape_configuration_errors_and_identity(self):
        attack = '"><script>unsafe()</script>'
        body = server_ui.login_page("host" + attack, "Sign in again " + attack)
        self.assertEqual(Page(body).elements("script"), [{"id": "login-feedback"}])
        self.assertIn(b'role="alert"', body)
        self.assertIn(b"Sign in again", body)
        self.assertNotIn(attack.encode(), body)
        email = attack + "__PICKER_PAGE__@example.org"
        signed = server_ui.signed_page(b"<head></head><body><header></header></body>", email)
        self.assertNotIn(attack.encode(), signed)
        self.assertEqual(signed.count(b"__PICKER_PAGE__"), 1)
        self.assertFalse(Page(signed).elements("script"))
        self.assertEqual(Page(signed).elements("bdi")[0]["title"], email)

    def test_logout_on_all_pages(self):
        source = Path(server_ui.__file__).parent
        email = "alice@example.org"
        for name in self.picker_pages:
            with self.subTest(page=name):
                original = (source / name).read_bytes()
                self.assertNotIn(b'id="lp-account"', original)
                signed = server_ui.signed_page(original, email)
                page = Page(signed)
                self.assertEqual(signed.count(b"__PICKER_PAGE__"), 1)
                self.assertIn(email.encode(), signed.split(b"</header>", 1)[0])
                logout, = [f for f in page.elements("form") if f.get("action") == "/logout"]
                self.assertEqual(logout["method"], "post")
                self.assertTrue(any(button.get("form") == logout["id"] and button.get("type") == "submit"
                                    for button in page.elements("button")))
                self.assertTrue(any(a.get("name") == "page" and a.get("value") == "__PICKER_PAGE__"
                                    and a.get("type") == "hidden" for a in page.elements("input")))
                self.assertGreater(signed.index(b'id="lp-logout"'), signed.rindex(b"</script>"))
