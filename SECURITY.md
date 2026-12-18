# Security and privacy

**Personal mode** grants everyone who can reach it the rights of the person who started the picker. Keep it on a private workstation. On shared machines use a [private SSH tunnel](GUIDE.md#remote-host-over-ssh) or [server mode](SERVER.md).

**Shared servers** are intended for a trusted group. Run as a dedicated, unprivileged user. Workers share an OS account, GPU and mounted files. The picker separates user workspaces at the application level. Use separate installations and OS accounts for mutually untrusted groups.

## Protect credentials and data

- Use a dedicated HTTPS hostname, trusted certificate, a fixed CryoSPARC address and [restricted network access](SERVER.md#set-access-once-for-the-lab). Keep request bodies, cookies and passwords out of logs. Disable core dumps and shared caching.
- [Lab HTTP](SERVER.md#lab-http-by-ip) sends session cookies, images and models in clear text. A one-use encrypted form protects credentials against passive observation only. An attacker who can change the page can steal passwords. Use HTTPS whenever possible.
- Protect session tokens, legacy settings files and sample folders. Revoking project access in CryoSPARC leaves previously imported copies in the picker. Define retention and backup practices for those copies.
- Only open trusted RELION projects and models. Personal mode can register jobs in a writable project. In server mode **every signed-in user can read all RELION projects** under the optional shared root. Use a dedicated read-only folder approved for all users.
- [RELION-only registration](SERVER.md#relion-access) lets anyone on an allowed network create an account and use compute and storage. Enable it only for trusted groups. Local passwords must be unique. The gateway stores salted scrypt verifiers in a private SQLite file. Protect that database and its backups.
- Keep checkpoint verification enabled. The public source download includes only the release manifest. Never add private data, credentials, user configuration or equipment addresses to those files.

## Report a vulnerability

Use GitHub private vulnerability reporting when enabled or contact the maintainers privately through their institution. Keep sensitive details and data out of public issues.
