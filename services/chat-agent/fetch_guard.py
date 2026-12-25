# fetch_guard.py: an HTTP transport that connects to public addresses only.
#
# web_fetch opens URLs that came from search results or from a user's question,
# and this service sits on the same private network as Qdrant, SearXNG and the
# host machine.  Without a check, a URL such as http://qdrant:6333/collections
# or http://169.254.169.254/ (cloud credentials) would be fetched and handed to
# the LLM.  That is server-side request forgery (SSRF).
#
# The check runs on the IP address being connected to, not on the URL's text.
# A text check misses a public hostname whose DNS points at a private address,
# a redirect to one, and a DNS answer that changes between check and use.
# Every connection goes through _GuardedBackend.connect_tcp, which looks the
# name up once, checks the addresses and connects to one it checked, so all
# three are covered.

from __future__ import annotations

import asyncio
import socket
from collections.abc import Callable
from ipaddress import IPv4Address, IPv6Address, ip_address, ip_network

import httpcore
import httpx

IPAddress = IPv4Address | IPv6Address

# Listed in full rather than relying on ipaddress.is_global alone, because what
# that property covers has changed between Python versions.
_BLOCKED = [ip_network(n) for n in (
    "0.0.0.0/8",        # "this network"; reaches localhost on Linux
    "10.0.0.0/8",       # private
    "100.64.0.0/10",    # carrier-grade NAT, also Tailscale
    "127.0.0.0/8",      # loopback
    "169.254.0.0/16",   # link-local, cloud metadata
    "172.16.0.0/12",    # private, Docker networks
    "192.0.0.0/24",     # IETF protocol assignments
    "192.0.2.0/24",     # documentation
    "192.168.0.0/16",   # private
    "198.18.0.0/15",    # benchmarking
    "198.51.100.0/24",  # documentation
    "203.0.113.0/24",   # documentation
    "224.0.0.0/4",      # multicast
    "240.0.0.0/4",      # reserved, broadcast
    "fc00::/7",         # private
    "fe80::/10",        # link-local
    "fec0::/10",        # old site-local
    "ff00::/8",         # multicast
    # IPv6 ranges that carry an IPv4 address inside, so could smuggle a
    # private one past the checks above.
    "::/96",            # IPv4-compatible; also :: and ::1
    "64:ff9b::/96",     # NAT64
    "64:ff9b:1::/48",   # local-use NAT64
    "2001::/32",        # Teredo
    "2002::/16",        # 6to4
)]


def is_public(addr: IPAddress) -> bool:
    """Whether addr is on the public internet."""
    if isinstance(addr, IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped  # ::ffff:127.0.0.1 is 127.0.0.1
    return addr.is_global and not any(addr in net for net in _BLOCKED)


class _GuardedBackend(httpcore.AnyIOBackend):
    """Opens TCP connections, but only to addresses `allow` accepts."""

    def __init__(self, allow: Callable[[IPAddress], bool]) -> None:
        self._allow = allow

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        try:
            async with asyncio.timeout(timeout):
                infos = await asyncio.get_running_loop().getaddrinfo(
                    host, port, type=socket.SOCK_STREAM,
                )
        except TimeoutError as exc:
            raise httpcore.ConnectTimeout(f"DNS lookup of {host} timed out") from exc
        except (OSError, UnicodeError) as exc:
            raise httpcore.ConnectError(f"cannot find {host}: {exc}") from exc

        found = list(dict.fromkeys(info[4][0] for info in infos))
        allowed = [a for a in found if self._allow(ip_address(a))]
        if not allowed:
            raise httpcore.ConnectError(
                f"{', '.join(found)} is not a public internet address"
            )

        # Connect to the address that was checked, never to the name: a second
        # lookup could give a different answer.  TLS still verifies the name,
        # because httpcore takes it from the URL and not from here.
        for i, address in enumerate(allowed):
            try:
                return await super().connect_tcp(
                    address, port, timeout, local_address, socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout):
                if i == len(allowed) - 1:
                    raise


class PublicOnlyTransport(httpx.AsyncHTTPTransport):
    """Use with AsyncClient(trust_env=False).  Otherwise httpx honours
    HTTP_PROXY by routing around this transport, and through a proxy the
    address connected to is the proxy's, which says nothing about the real
    destination."""

    def __init__(self, allow: Callable[[IPAddress], bool] = is_public) -> None:
        ssl_context = httpx.create_ssl_context()
        super().__init__(verify=ssl_context)
        # httpx has no public option for a network backend, so replace the pool
        # it built.  If a new httpx version stops using _pool, the guard would
        # silently vanish: test_web_fetch.py's local-service tests catch that.
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=ssl_context, network_backend=_GuardedBackend(allow),
        )
