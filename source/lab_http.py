# SPDX-License-Identifier: AGPL-3.0-only
"""Opt-in direct IP listener for trusted lab networks. No proxy headers."""
from http.server import ThreadingHTTPServer
from ipaddress import ip_address, ip_network, collapse_addresses
import socket
import threading
from urllib.parse import urlsplit


# RFC 1918 only. ip_address(...).is_private includes additional special ranges.
PRIVATE_IPV4 = ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')


def client_networks(allow, *, version=None):
    """Expand explicit client ranges consistently for direct HTTP and both proxies."""
    networks = []
    for value in allow or ():
        for cidr in PRIVATE_IPV4 if value == 'private' else (value,):
            net = ip_network(cidr)
            if '%' in str(net) or (version and net.version != version):
                raise ValueError('Use client networks of the same IP version as the listener.')
            if net not in networks:
                networks.append(net)
    if not networks:
        raise ValueError('Provide --allow private or a lab or VPN network with --allow CIDR.')
    for family in (4, 6):
        combined = collapse_addresses(n for n in networks if n.version == family)
        if any(n.prefixlen == 0 for n in combined):
            raise ValueError('Restrict access to your lab or VPN. Allowing all clients is disabled.')
    return tuple(networks)


def network_denial(peer):
    return (f'Live Picker cannot accept connections from {peer}. '
            'Connect to your lab network or VPN and try again. '
            'If already connected, give this address to your picker administrator '
            'so they can check the allowed network ranges.')


def settings(site, allow):
    """Accept a canonical, local bind address and explicit same-family client ranges."""
    try:
        url = urlsplit(site)
        host = ip_address(url.hostname or '')
        port = url.port or 80
        literal = f'[{host}]' if host.version == 6 else str(host)
        address = 'http://' + literal + (f':{port}' if port!=80 else '')
        if (site.rstrip('/')!=address or host.is_unspecified or host.is_multicast
                or '%' in literal or getattr(host, 'ipv4_mapped', None)):
            raise ValueError()
    except (ValueError, AttributeError):
        raise ValueError("Use --site with http:// followed by the workstation IP address and port.") from None
    return (str(host), port), client_networks(allow, version=host.version)


class LabListener(ThreadingHTTPServer):
    """Check the TCP peer before parsing any HTTP, and cap concurrent requests."""
    request_queue_size = 64
    allow_reuse_address = True

    def __init__(self, address, networks, handler):
        self.networks = networks
        self.address_family = socket.AF_INET6 if networks[0].version==6 else socket.AF_INET
        self.slots = threading.BoundedSemaphore(48)
        super().__init__(address, handler, bind_and_activate=False)
        try:
            if self.address_family == socket.AF_INET6:
                self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            self.server_bind()
        except BaseException:
            self.server_close()
            raise

    def verify_request(self, request, client_address):
        peer = ip_address(client_address[0])
        if any(peer in network for network in self.networks):
            return True
        self._reject(request, b'403 Forbidden', network_denial(peer).encode('ascii'))
        return False

    @staticmethod
    def _reject(request, status, body=b''):
        try:
            request.settimeout(1)
            request.sendall(b'HTTP/1.0 '+status+b'\r\nContent-Type: text/plain; charset=utf-8\r\n'
                            b'Cache-Control: no-store\r\nContent-Length: '+str(len(body)).encode()+
                            b'\r\nConnection: close\r\n\r\n'+body)
        except OSError:
            pass

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self._reject(request, b'503 Service Unavailable')
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()
