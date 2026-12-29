"""Explicit private-LAN development and web CORS origin policy; not TLS or user authentication."""

from collections.abc import Iterable
from ipaddress import IPv4Address, IPv4Network, ip_address
from urllib.parse import urlsplit

_PRIVATE = tuple(IPv4Network(value) for value in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def private_ipv4(value: str) -> str:
    try:
        address = ip_address(value)
    except ValueError as exc:
        raise ValueError("Use a numeric RFC1918 private IPv4 address") from exc
    if not isinstance(address, IPv4Address) or not any(address in net for net in _PRIVATE):
        raise ValueError("Use a numeric RFC1918 private IPv4 address")
    return str(address)


def serve_policy(host: str, client_ip: str | None) -> tuple[str, str | None]:
    if host in _LOOPBACK:
        if client_ip is not None:
            raise ValueError("--client-ip requires a private LAN bind address")
        return host, None
    host = private_ipv4(host)
    if client_ip is None:
        raise ValueError("Private LAN requires --client-ip with the phone's Wi-Fi IPv4; wildcard binding is disabled")
    return host, private_ipv4(client_ip)


def _normalize_single_origin(item: str) -> str:
    if item == "*":
        raise ValueError("Wildcard '*' CORS origin is not allowed; list explicit http(s):// origins")
    parts = urlsplit(item)
    has_credentials = parts.username is not None or parts.password is not None
    has_extra_components = parts.path not in ("", "/") or bool(parts.query or parts.fragment)
    if parts.scheme not in ("http", "https") or not parts.netloc or has_credentials or has_extra_components:
        raise ValueError(f"Invalid CORS origin '{item}'; expected scheme://host[:port]")
    return f"{parts.scheme}://{parts.netloc}"


def normalize_root_path(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned and (not cleaned.startswith("/") or cleaned.endswith("/")):
        raise ValueError("ROOT_PATH must be empty or start with '/' without a trailing '/'")
    return cleaned


def parse_cors_origins(origins: str | Iterable[str] | None) -> tuple[str, ...]:
    if origins is None:
        return ()
    raw_items = origins.split(",") if isinstance(origins, str) else list(origins)
    cleaned: list[str] = []
    for raw in raw_items:
        item = raw.strip()
        if not item:
            continue
        normalized = _normalize_single_origin(item)
        if normalized not in cleaned:
            cleaned.append(normalized)
    return tuple(cleaned)
