# SPDX-License-Identifier: AGPL-3.0-only
"""Account controls for the shared picker. Personal mode uses the original pages."""
from base64 import b64encode
from html import escape
from pathlib import Path
from string import Template


_LOGIN = Template(Path(__file__).with_name("server_login.html").read_text(encoding="utf-8"))
# Embed each surface once. The sign-in page needs no asset routes or external requests.
_SURFACES = {
    name: b64encode(Path(__file__).with_name(f"login_{name}.webp").read_bytes()).decode("ascii")
    for name in ("ryr1", "stomatin", "vault")
}


_FIELDS = Template("""<div class="credentials" data-mode="$mode" data-action="$action">
  <div>
    <h1 id="login-title">$title</h1>
    $host$hint
  </div>
  <label>$label
    <input id="email" type="$kind"$email_name $username_limits autocomplete="$username_auto"
           autocapitalize="none" spellcheck="false" required>
    $username_help
  </label>
  <label>Password
    <input id="password" type="password"$password_name $password_limits autocomplete="$password_auto" required>
  </label>
</div>""")


def _credentials(mode, action, host, lab, relion):
    local = mode != "login"
    register = mode == "relion-register"
    if local:
        title = "Create a picker account" if register else "Sign in for RELION"
        hint = "This account opens RELION projects only. It has no CryoSPARC access."
        if register:
            hint += " Use a unique password of 12–256 characters."
    else:
        title = "Sign in with CryoSPARC"
        hint = "Sign in once, then switch between CryoSPARC and RELION under New sample." if relion else ""
    section = "section-relion " if local else ""
    rules = ("Use 3–40 letters (A–Z or a–z), digits, dots, hyphens or underscores. "
             "Start with a letter or digit.")
    limits = r'minlength="3" maxlength="40" pattern="[A-Za-z0-9][A-Za-z0-9._\-]{2,39}"'
    return _FIELDS.substitute(
        mode=mode, action=action, title=title, host="" if local else f'<bdi class="host">{escape(host)}</bdi>',
        hint=f'<p class="hint">{hint}</p>' if hint else "", label="Username" if local else "Email",
        kind="text" if local else "email", email_name="" if lab else ' name="email"',
        username_limits=f'{limits} title="{rules}"' if local else "", username_auto=section + "username",
        username_help=f'<span class="note">{rules}</span>' if register else "",
        password_name="" if lab else ' name="password"',
        password_limits='minlength="12" maxlength="256"' if local else "",
        password_auto=section + ("new-password" if register else "current-password"))


# Inactive controls live in inert templates. Only the current provider has
# successful fields, and switching accounts clears both credentials.
_PROVIDERS = """<div class="providers" role="group" aria-label="Account type" hidden>
  <button type="button" id="use-cryosparc">CryoSPARC</button>
  <button type="button" id="use-relion">RELION only</button>
</div>"""

_SWITCHER = """<script>
(() => {
  const form = document.querySelector("form");
  const cs = document.getElementById("use-cryosparc");
  const local = document.getElementById("use-relion");
  const toggle = document.getElementById("toggle-register");
  const choices = new Map(Array.from(document.querySelectorAll("template"),
    t => [t.content.firstElementChild.dataset.mode, t.content.firstElementChild]));
  let fields = form.querySelector(".credentials");
  choices.set(fields.dataset.mode, fields);
  function choose(mode) {
    const next = choices.get(mode);
    if (!next) return;
    if (next !== fields) {
      fields.querySelectorAll("input").forEach(input => input.value = "");
      fields.replaceWith(next);
      fields = next;
      form.setAttribute("action", fields.dataset.action);
      form.querySelector('[role="alert"]')?.remove();
    }
    const register = mode === "relion-register";
    cs.setAttribute("aria-pressed", mode === "login");
    local.setAttribute("aria-pressed", mode !== "login");
    form.querySelector("button").textContent = register ? "Create account" : "Sign in";
    if (toggle) {
      toggle.hidden = mode === "login";
      toggle.textContent = register ? "Use an existing account" : "Create account";
    }
  }
  cs.onclick = () => choose("login");
  local.onclick = () => choose("relion-login");
  if (toggle) toggle.onclick = () => choose(fields.dataset.mode === "relion-register" ?
      "relion-login" : "relion-register");
  choose(fields.dataset.mode);
  cs.parentElement.hidden = false;
})();
</script>"""


def login_page(server_label, error="", *, lab_key=None, relion=False, relion_accounts=False, mode="login"):
    """Render the configured server and a public status message, never submitted fields."""
    message = f'<p class="error" role="alert">{escape(error)}</p>' if error else ""
    lab = lab_key is not None
    # Only the two hidden fields are successful controls on HTTP. Disabling or
    # breaking JavaScript cannot make the browser submit cleartext credentials.
    controls = (f'<input type="hidden" name="key" value="{escape(lab_key)}">'
                '<input type="hidden" name="box">'
                '<p class="http-note"><strong>Lab HTTP</strong> · Use only on your trusted lab network or VPN. '
                'Network observers can read session data. Anyone who can change this page can capture your password.</p>'
                '<p class="error" id="lab-status">Enable JavaScript and reload to sign in.</p>') if lab else ""
    signup = relion and (relion_accounts is True or relion_accounts == "register")
    accounts = signup or (relion and relion_accounts == "login")
    modes = ["login"]
    if accounts:
        modes.append("relion-login")
    if signup:
        modes.append("relion-register")
    if mode not in modes:
        mode = "login"
    prefix = "/picker/" if lab else "/"
    fields = {name: _credentials(name, prefix + name, server_label, lab, relion) for name in modes}
    active = fields.pop(mode)
    switcher = "".join(f"<template>{value}</template>" for value in fields.values())
    note = ("Sign out when you finish using this computer." if lab else
            "Your saved samples, models and local runs stay in your private workspace.")
    if not lab and not accounts:
        note = "Use your existing CryoSPARC account. " + note
    return _LOGIN.substitute(message=message, action=prefix + mode, lab_controls=controls,
                             providers=_PROVIDERS if accounts else "", credentials=active,
                             submit="Create account" if mode == "relion-register" else "Sign in",
                             alternate='<button type="button" id="toggle-register" hidden></button>' if signup else "",
                             switcher=switcher + _SWITCHER if accounts else "", note=note,
                             disabled=" disabled" if lab else "", **_SURFACES).encode()


_STYLE = b"""<style>
#lp-account{display:inline-flex;align-items:center;gap:7px;margin-inline-start:auto;
  flex:0 1 auto;min-width:0;max-width:100%;font-size:12px;color:var(--muted)}
#lp-account svg{flex:none;color:var(--accent)}
#lp-account bdi{min-width:0;max-width:clamp(100px,14vw,220px);white-space:nowrap;
  overflow:hidden;text-overflow:ellipsis}
#lp-account #lp-signout{flex:none;min-height:30px;font-size:12px;line-height:1.25;
  background:transparent;color:var(--ink);padding:5px 9px;border:1px solid var(--control-line);border-radius:6px}
#lp-account #lp-signout:hover{color:var(--accent);border-color:currentColor}
@media(max-width:660px){
  #lp-account{flex:1 0 100%;justify-content:flex-end}
  #lp-account bdi{max-width:calc(100% - 110px)}
}
</style>"""

# Keep the sign-out form after the app's scripts. The sample hub enumerates its
# configuration forms on startup and disables those during production runs.
_FORM = b"""<form hidden id="lp-logout" method="post" action="/logout">
<input type="hidden" name="page" value="__PICKER_PAGE__">
</form>"""


def signed_page(body, email):
    """Add the verified identity and sign-out controls to an authenticated HTML page."""
    if any(body.count(tag) != 1 for tag in (b"</head>", b"</header>", b"</body>")):
        raise ValueError("Expected a single picker header, head and body")
    identity = escape(email).replace("__PICKER_PAGE__", "&#95;&#95;PICKER_PAGE__")
    account = f"""<div id="lp-account">
<svg width="16" height="16" viewBox="0 0 20 20" fill="none" stroke="currentColor"
     stroke-width="1.6" stroke-linecap="round" aria-hidden="true">
  <circle cx="10" cy="6" r="3.3"/><path d="M3 17c0-6.6 14-6.6 14 0"/>
</svg>
<bdi title="{identity}">{identity}</bdi>
<button id="lp-signout" form="lp-logout" type="submit">Sign out</button>
</div>""".encode()
    return (body.replace(b"</head>", _STYLE + b"</head>")
            .replace(b"</header>", account + b"</header>")
            .replace(b"</body>", _FORM + b"</body>"))
