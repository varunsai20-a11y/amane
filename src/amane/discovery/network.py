"""Secure HTTP client and SSRF protection for job discovery."""

from __future__ import annotations

import ipaddress
import json
import socket
from typing import Any
import urllib.parse

import httpcore
import httpx

from amane.discovery.base import (
    DiscoveryError,
    DiscoveryHTTPError,
    DiscoveryNetworkError,
    DiscoveryPayloadError,
    DiscoveryRateLimitError,
    DiscoverySecurityError,
    DiscoveryTimeoutError,
)

MAX_RESPONSE_BYTES: int = 5 * 1024 * 1024  # 5 MB
DEFAULT_CONNECT_TIMEOUT_SEC: float = 5.0
DEFAULT_READ_TIMEOUT_SEC: float = 10.0
MAX_REDIRECTS: int = 3
DEFAULT_USER_AGENT: str = "Amane-JobDiscovery/1.0 (+https://github.com/amane)"

BLOCKED_HOSTNAMES: set[str] = {
    "localhost",
    "metadata.google.internal",
    "metadata",
    "instance-data",
}

BLOCKED_METADATA_IPS: set[str] = {
    "169.254.169.254",
    "100.100.100.200",
}


def check_ip_safety(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
    """Verify that an IP address is safe and globally routable.

    Handles IPv4-mapped IPv6 addresses and NAT64 well-known / local prefixes
    to prevent bypass of loopback and metadata restrictions.
    """
    # 1. Handle IPv4-mapped IPv6 (e.g. ::ffff:127.0.0.1)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped

    # 2. Handle NAT64 well-known prefix (64:ff9b::/96) and local prefix (64:ff9b:1::/48)
    if isinstance(ip, ipaddress.IPv6Address):
        if ip in ipaddress.IPv6Network("64:ff9b::/96") or ip in ipaddress.IPv6Network("64:ff9b:1::/48"):
            embedded_v4 = ipaddress.IPv4Address(ip.packed[-4:])
            check_ip_safety(embedded_v4)
            return

    ip_str = str(ip)
    if ip_str in BLOCKED_METADATA_IPS:
        raise DiscoverySecurityError(f"Cloud metadata IP address '{ip}' is strictly blocked.")
    if ip.is_loopback:
        raise DiscoverySecurityError(f"Loopback IP address '{ip}' is strictly blocked.")
    if ip.is_private:
        raise DiscoverySecurityError(f"Private network IP address '{ip}' is strictly blocked.")
    if ip.is_link_local:
        raise DiscoverySecurityError(f"Link-local IP address '{ip}' is strictly blocked.")
    if ip.is_multicast:
        raise DiscoverySecurityError(f"Multicast IP address '{ip}' is strictly blocked.")
    if ip.is_reserved:
        raise DiscoverySecurityError(f"Reserved IP address '{ip}' is strictly blocked.")
    if not ip.is_global:
        raise DiscoverySecurityError(f"Non-global IP address '{ip}' is strictly blocked.")


def validate_target_url(
    url: str,
    allowed_hosts: set[str] | None = None,
    allow_dns_resolution: bool = True,
) -> urllib.parse.ParseResult:
    """Validate URL scheme, embedded credentials, host whitelist, and IP safety."""
    if not isinstance(url, str) or not url.strip():
        raise DiscoverySecurityError("Target URL must be a non-empty string.")

    try:
        parsed = urllib.parse.urlparse(url.strip())
    except Exception as exc:
        raise DiscoverySecurityError(f"Invalid URL structure: {exc}") from exc

    scheme = parsed.scheme.lower()
    if scheme != "https":
        raise DiscoverySecurityError(
            f"Insecure or unsupported URL scheme '{scheme}'. Only HTTPS is permitted."
        )

    if parsed.username or parsed.password:
        raise DiscoverySecurityError("URLs containing embedded user credentials are not permitted.")

    hostname = parsed.hostname
    if not hostname:
        raise DiscoverySecurityError("URL must contain a valid hostname.")

    hostname_lower = hostname.lower()
    if hostname_lower in BLOCKED_HOSTNAMES:
        raise DiscoverySecurityError(
            f"Access to blocked host '{hostname}' is strictly forbidden."
        )

    if allowed_hosts is not None:
        normalized_allowed = {h.lower() for h in allowed_hosts}
        if hostname_lower not in normalized_allowed:
            raise DiscoverySecurityError(
                f"Host '{hostname}' is not in the allowed ATS whitelist: {sorted(normalized_allowed)}"
            )

    # Check if host is an IP literal
    try:
        ip = ipaddress.ip_address(hostname_lower)
        check_ip_safety(ip)
        return parsed
    except ValueError:
        pass

    # If domain name and DNS resolution is permitted, resolve and check all resulting IPs
    if allow_dns_resolution:
        port = parsed.port or 443
        try:
            addr_info = socket.getaddrinfo(hostname_lower, port, proto=socket.IPPROTO_TCP)
        except (socket.gaierror, socket.herror) as exc:
            raise DiscoveryNetworkError(
                f"DNS resolution failed for host '{hostname}': {exc}"
            ) from exc

        if not addr_info:
            raise DiscoveryNetworkError(f"No address records found for host '{hostname}'.")

        for entry in addr_info:
            sockaddr = entry[4]
            ip_str = sockaddr[0]
            try:
                resolved_ip = ipaddress.ip_address(ip_str)
                check_ip_safety(resolved_ip)
            except DiscoverySecurityError:
                raise
            except ValueError as exc:
                raise DiscoverySecurityError(f"Invalid resolved IP '{ip_str}': {exc}") from exc

    return parsed


class PinnedSyncBackend(httpcore.SyncBackend):
    """Custom HTTPCore network backend that binds TCP connections directly to pre-validated IPs.

    Prevents TOCTOU DNS rebinding by eliminating secondary hostname resolution in socket connect,
    while preserving server_hostname so TLS SNI and certificate validation remain intact.
    """

    def __init__(
        self,
        allowed_hosts: set[str] | None = None,
        allow_dns_resolution: bool = True,
    ) -> None:
        super().__init__()
        self.allowed_hosts = {h.lower() for h in allowed_hosts} if allowed_hosts else None
        self.allow_dns_resolution = allow_dns_resolution

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.NetworkStream:
        host_lower = host.lower()
        if host_lower in BLOCKED_HOSTNAMES:
            raise DiscoverySecurityError(f"Access to blocked host '{host}' is strictly forbidden.")

        if self.allowed_hosts is not None and host_lower not in self.allowed_hosts:
            raise DiscoverySecurityError(
                f"Host '{host}' is not in the allowed ATS whitelist: {sorted(self.allowed_hosts)}"
            )

        # Check if host is already an IP literal
        try:
            ip = ipaddress.ip_address(host_lower)
            check_ip_safety(ip)
            target_ip = host_lower
        except ValueError:
            if not self.allow_dns_resolution:
                raise DiscoverySecurityError(f"DNS resolution disabled for host '{host}'.")
            try:
                addr_info = socket.getaddrinfo(host_lower, port, proto=socket.IPPROTO_TCP)
            except (socket.gaierror, socket.herror) as exc:
                raise DiscoveryNetworkError(f"DNS resolution failed for host '{host}': {exc}") from exc

            if not addr_info:
                raise DiscoveryNetworkError(f"No address records found for host '{host}'.")

            safe_ips: list[str] = []
            for entry in addr_info:
                sockaddr = entry[4]
                ip_str = sockaddr[0]
                try:
                    resolved_ip = ipaddress.ip_address(ip_str)
                    check_ip_safety(resolved_ip)
                    safe_ips.append(ip_str)
                except DiscoverySecurityError:
                    raise
                except Exception as exc:
                    raise DiscoverySecurityError(f"Invalid resolved IP '{ip_str}': {exc}") from exc

            if not safe_ips:
                raise DiscoverySecurityError(f"No safe routable IP addresses resolved for host '{host}'.")
            target_ip = safe_ips[0]

        # Connect directly to target_ip (IP literal prevents DNS rebinding)
        if socket_options is None:
            socket_options = []
        source_address = None if local_address is None else (local_address, 0)
        exc_map = {
            socket.timeout: httpcore.ConnectTimeout,
            OSError: httpcore.ConnectError,
        }

        with httpcore._backends.sync.map_exceptions(exc_map):
            sock = socket.create_connection(
                (target_ip, port),
                timeout,
                source_address=source_address,
            )
            for option in socket_options:
                sock.setsockopt(*option)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        return httpcore._backends.sync.SyncStream(sock)


class SafeHttpClient:
    """HTTP client hardened against SSRF, metadata exfiltration, DNS rebinding, and oversized responses."""

    def __init__(
        self,
        connect_timeout_sec: float = DEFAULT_CONNECT_TIMEOUT_SEC,
        read_timeout_sec: float = DEFAULT_READ_TIMEOUT_SEC,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
        max_redirects: int = MAX_REDIRECTS,
        user_agent: str = DEFAULT_USER_AGENT,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.connect_timeout_sec = connect_timeout_sec
        self.read_timeout_sec = read_timeout_sec
        self.max_response_bytes = max_response_bytes
        self.max_redirects = max_redirects
        self.user_agent = user_agent
        self._transport = transport

    def get_raw(
        self,
        url: str,
        allowed_hosts: set[str] | None = None,
        headers: dict[str, str] | None = None,
        allow_dns_resolution: bool = True,
    ) -> bytes:
        """Fetch bytes from a URL with full SSRF, DNS pinning, and redirect validation."""
        current_url = url
        redirect_count = 0

        req_headers = {"User-Agent": self.user_agent, "Accept": "application/json"}
        if headers:
            req_headers.update(headers)

        timeout = httpx.Timeout(
            connect=self.connect_timeout_sec,
            read=self.read_timeout_sec,
            write=self.connect_timeout_sec,
            pool=self.connect_timeout_sec,
        )

        transport = self._transport
        if transport is None:
            backend = PinnedSyncBackend(
                allowed_hosts=allowed_hosts,
                allow_dns_resolution=allow_dns_resolution,
            )
            transport = httpx.HTTPTransport(trust_env=False)
            transport._pool._network_backend = backend

        with httpx.Client(
            transport=transport,
            timeout=timeout,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            while True:
                validate_target_url(
                    current_url,
                    allowed_hosts=allowed_hosts,
                    allow_dns_resolution=allow_dns_resolution,
                )

                try:
                    with client.stream("GET", current_url, headers=req_headers) as response:
                        if response.is_redirect:
                            redirect_count += 1
                            if redirect_count > self.max_redirects:
                                raise DiscoverySecurityError(
                                    f"Redirect limit ({self.max_redirects}) exceeded while fetching '{url}'."
                                )
                            location = response.headers.get("Location")
                            if not location:
                                raise DiscoveryPayloadError(
                                    f"Redirect status {response.status_code} received without Location header."
                                )
                            current_url = urllib.parse.urljoin(current_url, location)
                            continue

                        if response.status_code == 429:
                            try:
                                retry_after = float(response.headers.get("Retry-After", ""))
                            except ValueError:
                                retry_after = None
                            raise DiscoveryRateLimitError(
                                f"Rate limit exceeded (HTTP 429) for '{current_url}'.", retry_after=retry_after
                            )

                        if response.status_code >= 400:
                            preview = next(response.iter_bytes(chunk_size=500), b"")
                            raise DiscoveryHTTPError(
                                f"HTTP {response.status_code} error from '{current_url}'.",
                                status_code=response.status_code,
                                response_body=preview.decode(response.encoding or "utf-8", "replace") or None,
                            )

                        try:
                            content_length = int(response.headers.get("Content-Length", "0"))
                        except ValueError:
                            content_length = 0
                        if content_length > self.max_response_bytes:
                            raise DiscoveryPayloadError(
                                f"Response Content-Length {content_length} bytes exceeds {self.max_response_bytes} limit."
                            )
                        payload = bytearray()
                        for chunk in response.iter_bytes(chunk_size=min(16384, self.max_response_bytes + 1)):
                            if len(payload) + len(chunk) > self.max_response_bytes:
                                raise DiscoveryPayloadError(
                                    f"Response payload size exceeds maximum {self.max_response_bytes} bytes."
                                )
                            payload.extend(chunk)
                        return bytes(payload)
                except DiscoveryError:
                    raise
                except httpx.TimeoutException as exc:
                    raise DiscoveryTimeoutError(f"HTTP request timed out for '{current_url}': {exc}") from exc
                except httpx.NetworkError as exc:
                    raise DiscoveryNetworkError(f"Network transport error for '{current_url}': {exc}") from exc
                except Exception as exc:
                    raise DiscoveryNetworkError(f"Unexpected network failure for '{current_url}': {exc}") from exc

    def get_json(
        self,
        url: str,
        allowed_hosts: set[str] | None = None,
        headers: dict[str, str] | None = None,
        allow_dns_resolution: bool = True,
    ) -> Any:
        """Fetch and parse JSON safely from a remote endpoint."""
        body_bytes = self.get_raw(
            url,
            allowed_hosts=allowed_hosts,
            headers=headers,
            allow_dns_resolution=allow_dns_resolution,
        )
        try:
            return json.loads(body_bytes.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise DiscoveryPayloadError(f"Failed to decode JSON payload: {exc}") from exc
