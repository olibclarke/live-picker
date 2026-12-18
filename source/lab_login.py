# SPDX-License-Identifier: AGPL-3.0-only
"""One-use NaCl boxes for sign-in on an explicitly trusted HTTP network.

A passive observer cannot read the submitted password or reuse a spent form.
The HTTP page and cookie remain unauthenticated on the wire. An active attacker
can replace the page or its public key. Use HTTPS on untrusted networks.
"""
from base64 import b64decode, b64encode
from collections import OrderedDict
import json
from pathlib import Path
from threading import Lock
import time

from nacl.exceptions import CryptoError
from nacl.public import Box, PrivateKey, PublicKey

from server_ui import login_page


# Use the local dependency. TweetNaCl uses crypto.getRandomValues(), which
# browsers also provide on HTTP where crypto.subtle can be unavailable.
_SCRIPT = b"<script>" + Path(__file__).with_name("tweetnacl.js").read_bytes() + b"""</script>
<script>
(() => {
  const form = document.querySelector("form");
  const submit = form.querySelector("button[type=submit]");
  const status = document.getElementById("lab-status");
  const key = Uint8Array.from(atob(form.elements.key.value), c => c.charCodeAt(0));
  if (!window.nacl || !window.crypto || !crypto.getRandomValues || !window.TextEncoder) return;

  form.addEventListener("submit", event => {
    event.preventDefault();
    if (submit.disabled) return;
    submit.disabled = true;
    try {
      const fields = form.querySelector(".credentials");
      const password = fields.querySelector("#password");
      const mode = fields.dataset.mode;
      if (form.getAttribute("action") !== "/picker/" + mode) throw Error();
      const values = [fields.querySelector("#email").value, password.value];
      if (mode !== "login") values.push(mode);
      const data = new TextEncoder().encode(JSON.stringify(values));
      // Constant size avoids revealing the password length.
      const padded = new Uint8Array(4096).fill(32);
      padded.set(data);
      const sender = nacl.box.keyPair();
      const nonce = nacl.randomBytes(nacl.box.nonceLength);
      const encrypted = nacl.box(padded, nonce, key, sender.secretKey);
      sender.secretKey.fill(0);
      padded.fill(0);
      data.fill(0);
      password.value = "";
      form.elements.box.value = btoa(String.fromCharCode(...sender.publicKey, ...nonce, ...encrypted))
        .replaceAll("+", "-").replaceAll("/", "_");
      form.submit();
    } catch {
      status.textContent = "Unable to protect the sign-in form. Reload and try again.";
      status.hidden = false;
    }
  });
  status.hidden = true;
  submit.disabled = false;
})();
</script>"""


class LabLogin:
    """Hold short-lived private keys only in server memory."""
    lifetime = 300
    capacity = 512

    def __init__(self):
        self._pending = OrderedDict()
        self._lock = Lock()

    def page(self, label, message, peer_ip, *, relion=False, relion_accounts=False, mode="login"):
        key = PrivateKey.generate()
        public = b64encode(bytes(key.public_key)).decode("ascii")
        with self._lock:
            now = time.monotonic()
            while self._pending and (len(self._pending) >= self.capacity or
                                     next(iter(self._pending.values()))[0] <= now):
                self._pending.popitem(last=False)
            self._pending[peer_ip, public] = (now + self.lifetime, key)
        html = login_page(label, message, lab_key=public, relion=relion,
                          relion_accounts=relion_accounts, mode=mode)
        return html.replace(b"</body>", _SCRIPT + b"</body>", 1)

    def open(self, form, peer_ip, *, mode="login"):
        """Consume one challenge atomically before processing a submitted box."""
        if (set(form) != {"key", "box"} or any(not isinstance(v, list) or len(v) != 1 or
                                               not isinstance(v[0], str) for v in form.values())):
            raise ValueError()
        with self._lock:
            record = self._pending.pop((peer_ip, form["key"][0]), None)
        if record is None or record[0] <= time.monotonic():
            raise ValueError()
        try:
            packet = b64decode(form["box"][0], altchars=b"-_", validate=True)
            sender = PublicKey(packet[:PublicKey.SIZE])
            # PyNaCl accepts the concatenation of nonce and authenticated ciphertext.
            plaintext = Box(record[1], sender).decrypt(packet[PublicKey.SIZE:])
            if len(plaintext) == 4096:
                values = json.loads(plaintext.decode("utf-8"))
                # Preserve the two-element CryoSPARC format and bind local
                # credentials to precisely one action inside the encrypted box.
                if (mode in ("login", "relion-login", "relion-register")
                        and isinstance(values, list) and len(values) >= 2
                        and values[2:] == ([] if mode == "login" else [mode])
                        and all(isinstance(value, str) and value for value in values[:2])):
                    return {"email": [values[0]], "password": [values[1]]}
        except (ValueError, CryptoError, RecursionError):
            pass
        # Avoid returning cryptographic or parser diagnostics to the browser.
        raise ValueError()
