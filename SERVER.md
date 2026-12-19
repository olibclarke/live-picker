# Run a shared picker

Install once on the GPU workstation. Lab members open a URL and sign in with their existing CryoSPARC email and password. Each account has its own samples, models and runs. CryoSPARC project permissions govern published jobs.

Use Python 3.11 or 3.12 with `venv`, CryoSPARC 5.1.x with password login, and a dedicated unprivileged account. The examples use the single-file release. In a source checkout replace `live_picker.py` with `source/portable_picker.py`.

Choose [HTTPS](#https-with-a-proxy) for a trusted hostname or [lab HTTP](#lab-http-by-ip) for an IP-only workstation on a trusted network. For personal access see [SSH](GUIDE.md#remote-host-over-ssh).

## RELION access

Add these options to the picker server command. Choose a dedicated read-only directory containing **only projects that all users may read**. Keep it separate from the picker’s data directory. Shared runs export coordinate STAR files as a ZIP. Use [personal mode](GUIDE.md#relion) to write native jobs.

| Options | Who can use RELION |
| --- | --- |
| `--relion-root /srv/relion/projects` | Sign in with CryoSPARC once, then switch freely under **New sample → Data source** |
| Also add `--relion-accounts register` | Anyone on an allowed network can create a RELION-only account, read these projects and use the GPU |
| Also add `--relion-accounts login` | Allow existing RELION-only accounts to sign in and close new registrations |

Registration is off by default. To disable all independent logins, omit `--relion-accounts`. Local accounts use their own names, password verifiers and workspaces. Back up `relion-accounts/` with the server root. Never distribute it.

## Set access once for the lab

Use the client ranges seen by the server, including VPN exits. A VPN connection can have a public source address. Check with your network administrator if unsure.

| Access | Option for the HTTP listener or HTTPS proxy generator |
| --- | --- |
| Specific networks | `--allow "$LAB_CIDR" --allow "$VPN_CIDR"` with approved CIDR ranges |
| All reachable private IPv4 networks | `--allow private` includes all RFC 1918 clients, including any reachable guest networks. Add `--allow "$LAB_CIDR"` for a public campus range |
| Managed firewall | HTTPS proxy only. Use `--use-firewall` in place of the allowlist only if the firewall already enforces the policy |

If a user sees a 403 before sign-in, check the address on the denial page against the configured ranges. Keep the [security guidance](SECURITY.md) handy.

## HTTPS with a proxy

Use a dedicated hostname and a certificate trusted by client browsers. In this example CryoSPARC runs on the same workstation. Substitute your own hostname, private directory and URLs. A remote CryoSPARC API requires HTTPS. The proxy needs access to the private socket.

```sh
umask 077
mkdir -p /srv/picker/private
site=https://picker.example.org:9443
sock=/srv/picker/private/gateway.sock
CUDA_VISIBLE_DEVICES=0 python3 live_picker.py --setup --server --device cuda \
  --site "$site" --socket "$sock" --cs-url http://127.0.0.1:39000 \
  --web-url https://cryosparc.example.org --root /srv/picker/private/data \
  --max-workers 2 --idle-minutes 60
```

Keep the service running. The public browser origin must match `--site` exactly. Omit the port for standard HTTPS on 443. An institutional proxy should preserve Host and Origin, allow 16 MiB uploads and long requests, limit sign-in attempts and keep the socket private.

### Caddy

In a second terminal set `site` and `sock` as above and set `LAB_CIDR` and `VPN_CIDR` to your approved ranges. Automatic certificates require a registered domain and a reachable validation challenge on port 80 or 443. For an institutional certificate add `--tls-cert` and `--tls-key` with absolute paths.

```sh
python3 live_picker.py --caddy-config --site "$site" --socket "$sock" \
  --allow "$LAB_CIDR" --allow "$VPN_CIDR" > Caddyfile
caddy validate --config Caddyfile
caddy run --config Caddyfile
```

### Nginx

Use the same variables as for Caddy. Supply the full certificate chain. Review the generated configuration, include it in the Nginx HTTP block and run `nginx -t` before reloading.

```sh
python3 live_picker.py --nginx-config --site "$site" --socket "$sock" \
  --tls-cert /etc/ssl/picker-fullchain.pem --tls-key /etc/ssl/picker.key \
  --allow "$LAB_CIDR" --allow "$VPN_CIDR" > picker.conf
```

Both generated proxies expect direct connections from clients. If another proxy sits upstream, enforce access at that boundary.

## Lab HTTP by IP

**HTTP exposes session cookies, images, picks and model transfers.** An active attacker can change the sign-in page and steal credentials. Use only if you trust the entire network path, including the part beyond the VPN gateway.

Set `GPU_IP` to the workstation’s numeric LAN address. This example assumes local CryoSPARC and trusts all reachable private IPv4 networks. Substitute [narrower ranges](#set-access-once-for-the-lab) where appropriate.

```sh
python3 live_picker.py --setup --server --lab-http --device cuda \
  --site "http://${GPU_IP}:18886" --allow private \
  --cs-url http://127.0.0.1:39000 --web-url "http://${GPU_IP}:39000"
```

Share the printed HTTP URL with the port. The server uses the direct client address and ignores forwarded addresses. Changing networks requires a fresh login. Chrome may label the page **Not secure**. HTTPS-only browsers need the HTTPS setup.

## GPU selection

Use `CUDA_VISIBLE_DEVICES` to limit the service to approved GPU UUIDs, excluding any display card. Interactive work uses the first permitted GPU in that order. For parallel full runs, expose multiple cards at startup. Users can select a subset in **GPU selection**. The server queues picker work separately on each GPU. CryoSPARC jobs and other programs can still use those cards.

CryoSPARC samples also require a local worker matching the workstation hostname for GPU use. The picker checks its enabled GPU slots before opening samples, pretraining and starting or resuming full runs. Put the registered `cryosparcw` on PATH or set `LIVE_PICKER_CS_WORKER` to its absolute path for exact PCI matching. Without PCI information, the picker only offers models whose entire hardware group is registered and enabled. GPU numbers can differ between CryoSPARC, CUDA and `nvidia-smi`.

RELION uses the service's visible GPUs for all accounts, including users who signed in with CryoSPARC. Set the service mask before enabling RELION.

## Verify and maintain

- Test from an allowed and an excluded network. Check the address, certificate or **Lab HTTP** notice, and **Download source**. With two accounts, verify that samples stay separate.
- Keep the process running under a service manager. The default data root is `~/.local/share/live-picker/server`. Back it up privately. To update, wait for users to sign out and jobs to finish, then replace the launcher and restart with the same root, API URL and access options. Keep the previous launcher for rollback.
- Sign-out closes browser access while active jobs continue. Default browser inactivity timeout is 60 minutes. A worker token lasts up to 12 hours. Expiry may interrupt API operations. Each active account can retain GPU memory. The default limit is three workers. Other GPU applications require separate scheduling.
- For CryoSPARC, shared mode requires source files inside the project and rejects mounted symlinks.
