# SPDX-License-Identifier: AGPL-3.0-only
"""Generate a lab HTTPS proxy configuration without reading any key material."""
from pathlib import Path
import re
from urllib.parse import urlsplit

from lab_http import client_networks, network_denial


def _settings(site, socket_path, certificate, key, allow, use_firewall):
    if not site or not socket_path:
        raise ValueError("Supply --site and --socket.")
    if use_firewall and allow:
        raise ValueError("Choose --allow or --use-firewall, not both.")
    if bool(certificate) != bool(key):
        raise ValueError("Supply both --tls-cert and --tls-key.")
    url = urlsplit(site)
    host, port = url.hostname or "", url.port
    origin = "https://" + host + (f":{port}" if port and port != 443 else "")
    if (site != origin or len(host)>253 or
            not all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", part) for part in host.split("."))):
        raise ValueError("Use a lowercase HTTPS hostname or IPv4 origin without a path. Omit the default port.")
    for path in (socket_path, certificate, key):
        if path is None:
            continue
        if (not Path(path).is_absolute() or ".." in Path(path).parts
                or not re.fullmatch(r"/[a-zA-Z0-9._/-]+", str(path))):
            raise ValueError("Use absolute socket and certificate paths without spaces or special characters.")
    networks = () if use_firewall else client_networks(allow)
    return host, port, origin, networks


def caddy(site, socket_path, certificate, key, allow, *, use_firewall=False):
    """With no key paths Caddy handles certificate issuance and renewal."""
    host, _, origin, networks = _settings(site, socket_path, certificate, key, allow, use_firewall)
    if not certificate and ('.' not in host or not re.fullmatch('[a-z]{2,63}', host.split('.')[-1])
                            or host.endswith(('.local','.localhost','.internal','.lan','.home.arpa','.test','.invalid'))):
        raise ValueError("Automatic HTTPS requires a registered DNS name eligible for a public certificate.")
    tls = f"    tls {certificate} {key}\n" if certificate else ""
    access = "    # Lab or VPN access must be enforced by the upstream firewall.\n"
    if networks:
        access = f"""    @outside not remote_ip {' '.join(map(str, networks))}
    header @outside Cache-Control "no-store"
    respond @outside "{network_denial('{http.request.remote.host}')}" 403
"""
    return f"""{origin} {{
{tls}{access}    request_body {{
        max_size 16777216
    }}
    reverse_proxy unix/{socket_path} {{
        header_up -Authorization
    }}
}}
"""


def nginx(site, socket_path, certificate, key, allow, *, use_firewall=False):
    if not certificate or not key:
        raise ValueError("Nginx requires --tls-cert and --tls-key.")
    host, port, origin, networks = _settings(site, socket_path, certificate, key, allow, use_firewall)
    rules = "    # Lab or VPN access must be enforced by the upstream firewall."
    if networks:
        rules = "".join(f"    allow {n};\n" for n in networks) + f"""    deny all;
    error_page 403 = @picker_network_denied;
    location @picker_network_denied {{
        default_type text/plain;
        add_header Cache-Control no-store always;
        return 403 "{network_denial('$remote_addr')}";
    }}"""
    listen = "\n".join(f"    listen {addr}{port or 443} ssl;"
                       for family, addr in ((4, ""), (6, "[::]:"))
                       if (use_firewall and family == 4) or any(n.version==family for n in networks))
    return f"""# Include in the Nginx http block. The proxy needs access to the private socket.
limit_req_zone $binary_remote_addr zone=picker_login:1m rate=10r/m;
limit_conn_zone $binary_remote_addr zone=picker_clients:1m;
server {{
{listen}
    server_name {host};
    ssl_certificate {certificate};
    ssl_certificate_key {key};
    ssl_protocols TLSv1.2 TLSv1.3;
    access_log off;
    client_max_body_size 16m;
    client_body_buffer_size 32k;
    limit_conn picker_clients 24;
{rules}
    proxy_intercept_errors off;
    error_page 497 = @https_only;
    location @https_only {{
        if ($request_method !~ ^(GET|HEAD)$) {{ return 400; }}
        return 303 {origin}/;
    }}
    proxy_set_header Host $http_host;
    proxy_set_header Origin $http_origin;
    proxy_set_header Authorization "";
    proxy_connect_timeout 5s;
    proxy_read_timeout 3600s;
    proxy_buffering off;
    location ~ ^/(login|relion-login|relion-register)$ {{
        client_max_body_size 8k;
        limit_req zone=picker_login burst=6 nodelay;
        proxy_pass http://unix:{socket_path};
    }}
    location / {{ proxy_pass http://unix:{socket_path}; }}
}}
"""
